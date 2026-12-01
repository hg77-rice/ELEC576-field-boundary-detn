"""Shared training, validation, testing, and visualization engine.

All six model scripts call `run_experiment(model, cfg, model_name, input_mode)`
so that every architecture receives the exact same optimizer (AdamW), LR schedule
(CosineAnnealingLR), gradient clipping, loss function, early stopping criterion,
checkpointing, evaluation metrics, computational cost logging, and visual
prediction/failure maps.
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.config import ExperimentConfig
from utils.dataset import InputMode, build_dataloaders
from utils.losses import ExtentBoundaryLoss
from utils.metrics import (
    SegmentationMetricsAccumulator,
    count_parameters,
    measure_inference_latency,
)


def seed_everything(seed: int) -> None:
    """Fix Python, NumPy and PyTorch RNGs and request deterministic GPU kernels.

    CPU runs are then bit-reproducible. On CUDA, a few ops (e.g. bilinear upsampling
    backward) have no deterministic kernel; PyTorch warns and results may differ in the
    last digits across runs/hardware.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: ExtentBoundaryLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip_norm: float,
    overfit_batch: dict | None = None,
) -> Dict[str, float]:
    model.train()
    running = {"loss_total": 0.0, "loss_extent": 0.0, "loss_boundary": 0.0}
    steps = 0

    iterable = [overfit_batch] if overfit_batch is not None else loader
    for batch in iterable:
        x = batch["image"].to(device)
        y = batch["mask"].to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss, comps = criterion(logits, y)
        loss.backward()
        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()

        for k in running:
            running[k] += comps[k]
        steps += 1

    return {k: v / max(steps, 1) for k, v in running.items()}


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: ExtentBoundaryLoss,
    device: torch.device,
    threshold: float = 0.5,
    tolerance_px: int = 2,
) -> Dict[str, float]:
    """Evaluate model on a validation or test DataLoader."""
    model.eval()
    acc = SegmentationMetricsAccumulator(threshold=threshold, tolerance_px=tolerance_px)
    running = {"loss_total": 0.0, "loss_extent": 0.0, "loss_boundary": 0.0}
    steps = 0

    for batch in loader:
        x = batch["image"].to(device)
        y = batch["mask"].to(device)
        logits = model(x)
        _, comps = criterion(logits, y)
        acc.update(logits, y)
        for k in running:
            running[k] += comps[k]
        steps += 1

    metrics = {k: v / max(steps, 1) for k, v in running.items()}
    metrics.update(acc.compute())
    return metrics


def _plot_training_curves(history: List[dict], out_path: Path, model_name: str) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(epochs, [h["train_loss_total"] for h in history], label="Train")
    axes[0].plot(epochs, [h["val_loss_total"] for h in history], label="Val")
    axes[0].set_title(f"{model_name}: Total Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["val_extent_iou"] for h in history], label="Extent IoU")
    axes[1].plot(epochs, [h["val_extent_dice"] for h in history], label="Extent Dice")
    axes[1].set_title("Val Field Extent")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    tol_key = f"val_boundary_f1_tol2px" if "val_boundary_f1_tol2px" in history[0] else next(
        k for k in history[0] if k.startswith("val_boundary_f1_tol")
    )
    axes[2].plot(epochs, [h["val_boundary_f1_exact"] for h in history], label="Boundary F1 (0px)")
    axes[2].plot(epochs, [h[tol_key] for h in history], label=tol_key.replace("val_", ""))
    axes[2].set_title("Val Boundary F1")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0, 1)
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=600)
    plt.close(fig)


@torch.no_grad()
def save_prediction_maps(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    threshold: float = 0.5,
    max_samples: int = 6,
) -> None:
    """Save qualitative RGB, GT, Prediction, and Error maps for test samples."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    saved = 0

    for batch in loader:
        x = batch["image"].to(device)
        y = batch["mask"].cpu().numpy()
        rgb_vis = batch["rgb_vis"].cpu().numpy()
        sample_ids = batch["sample_id"]
        probs = torch.sigmoid(model(x)).cpu().numpy()

        for i in range(x.shape[0]):
            if saved >= max_samples:
                return
            sid = sample_ids[i]
            # Normalize RGB slice to [0, 1] using 2nd-98th percentiles for display
            rgb = np.transpose(rgb_vis[i], (1, 2, 0))
            lo, hi = np.percentile(rgb, [2, 98])
            rgb_disp = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

            gt_ext, gt_bnd = y[i, 0], y[i, 1]
            pr_ext, pr_bnd = probs[i, 0], probs[i, 1]
            pr_bnd_bin = (pr_bnd >= threshold).astype(np.float32)

            # RGB error overlay on boundary: Green=TP, Red=FP, Blue=FN
            err_rgb = np.zeros((*gt_bnd.shape, 3), dtype=np.float32)
            tp = (pr_bnd_bin > 0.5) & (gt_bnd > 0.5)
            fp = (pr_bnd_bin > 0.5) & (gt_bnd <= 0.5)
            fn = (pr_bnd_bin <= 0.5) & (gt_bnd > 0.5)
            err_rgb[tp] = [0.1, 0.85, 0.2]
            err_rgb[fp] = [0.95, 0.2, 0.2]
            err_rgb[fn] = [0.2, 0.45, 0.95]

            fig, axes = plt.subplots(1, 6, figsize=(18, 3.2))
            panels = [
                (rgb_disp, "Sentinel-2 RGB", None),
                (gt_ext, "GT Extent", "viridis"),
                (pr_ext, "Pred Extent Prob", "viridis"),
                (gt_bnd, "GT Boundary", "magma"),
                (pr_bnd, "Pred Boundary Prob", "magma"),
                (err_rgb, "Bnd Error (G:TP R:FP B:FN)", None),
            ]
            for ax, (img, title, cmap) in zip(axes, panels):
                ax.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
                ax.set_title(title, fontsize=9)
                ax.axis("off")

            fig.suptitle(f"Sample: {sid}", fontsize=10)
            fig.tight_layout()
            fig.savefig(out_dir / f"{sid}.png", dpi=600)
            plt.close(fig)
            saved += 1


def run_experiment(
    model: nn.Module,
    cfg: ExperimentConfig,
    model_name: str,
    input_mode: InputMode,
) -> Dict[str, float]:
    """Run standardized dry-run, training, validation, test, and artifact export."""
    seed_everything(cfg.seed)
    device = cfg.resolve_device()
    run_folder = cfg.run_name if cfg.run_name else model_name
    out_dir = Path(cfg.output_root) / run_folder
    out_dir.mkdir(parents=True, exist_ok=True)

    loaders = build_dataloaders(cfg, input_mode=input_mode)
    model = model.to(device)
    criterion = ExtentBoundaryLoss.from_config(cfg).to(device)
    param_stats = count_parameters(model)

    sample_batch = next(iter(loaders["train"]))
    sample_x = sample_batch["image"]
    sample_y = sample_batch["mask"]

    print("=" * 72)
    print(f"Model: {model_name} | input_mode={input_mode} | device={device}")
    print(
        f"Input shape: {tuple(sample_x.shape)} | Target shape: {tuple(sample_y.shape)} | "
        f"Params: {param_stats['total_params']:,} (trainable: {param_stats['trainable_params']:,})"
    )
    print(
        f"Splits -> train: {len(loaders['train'].dataset)}, "
        f"val: {len(loaders['val'].dataset)}, test: {len(loaders['test'].dataset)}"
    )
    print("=" * 72)

    # Phase 4 Dry-Run: verify forward shape, loss finiteness, backward grads, latency
    if cfg.dry_run:
        model.train()
        x = sample_x[: min(2, sample_x.shape[0])].to(device)
        y = sample_y[: min(2, sample_y.shape[0])].to(device)
        logits = model(x)
        assert logits.shape == y.shape, f"Output shape {logits.shape} != target shape {y.shape}"
        loss, comps = criterion(logits, y)
        assert torch.isfinite(loss), f"Non-finite loss: {loss.item()}"
        loss.backward()
        grad_ok = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert grad_ok, "No finite gradients produced during backward pass!"
        latency_ms = measure_inference_latency(model, x, device=device, warmup=2, iters=5)
        result = {
            "model_name": model_name,
            "input_mode": input_mode,
            "dry_run_passed": True,
            "output_shape": list(logits.shape),
            "initial_loss": comps["loss_total"],
            "inference_ms_per_sample": round(latency_ms, 3),
            **param_stats,
        }
        print("[DRY-RUN PASS]", json.dumps(result, indent=2))
        return result

    cfg.save_json(out_dir / "config.json")

    # Optional MLflow tracking (enabled by default; skips gracefully if mlflow is not installed)
    mlflow_mod = None
    mlflow_active = False
    if cfg.use_mlflow:
        try:
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
            import mlflow  # type: ignore

            mlflow.set_tracking_uri(cfg.mlflow_uri)
            mlflow.set_experiment(cfg.mlflow_experiment)
            mlflow.start_run(run_name=run_folder)
            mlflow_mod = mlflow
            mlflow_active = True
            flat_params = {
                "model_name": model_name,
                "input_mode": input_mode,
                "device": str(device),
                "region": cfg.region,
                "data_dir": cfg.data_dir,
                "crop_size": cfg.crop_size,
                "single_month_idx": cfg.single_month_idx,
                "base_channels": cfg.base_channels,
                "dropout": cfg.dropout,
                "epochs": cfg.epochs,
                "batch_size": cfg.batch_size,
                "learning_rate": cfg.learning_rate,
                "weight_decay": cfg.weight_decay,
                "patience": cfg.early_stopping_patience,
                "use_augmentation": cfg.use_augmentation,
                "bce_weight": cfg.bce_weight,
                "dice_weight": cfg.dice_weight,
                "extent_loss_weight": cfg.extent_loss_weight,
                "boundary_loss_weight": cfg.boundary_loss_weight,
                "boundary_pos_weight": cfg.boundary_pos_weight,
                "boundary_tolerance_px": cfg.boundary_tolerance_px,
                "seed": cfg.seed,
                "n_train": len(loaders["train"].dataset),
                "n_val": len(loaders["val"].dataset),
                "n_test": len(loaders["test"].dataset),
                **param_stats,
                **{f"extra_{k}": v for k, v in cfg.extra.items()},
            }
            mlflow.log_params(flat_params)
        except ImportError:
            print("[WARN] `mlflow` not installed; continuing without MLflow logging (install via `pip install mlflow`).")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.epochs, 1), eta_min=cfg.learning_rate * 0.01
    )

    overfit_batch = sample_batch if cfg.overfit_one_batch else None
    best_score = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    best_ckpt = out_dir / "best_model.pt"
    history: List[dict] = []

    train_start = time.perf_counter()
    tol_key = f"boundary_f1_tol{cfg.boundary_tolerance_px}px"

    try:
        for epoch in range(1, cfg.epochs + 1):
            ep_t0 = time.perf_counter()
            train_stats = _train_one_epoch(
                model=model,
                loader=loaders["train"],
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                grad_clip_norm=cfg.grad_clip_norm,
                overfit_batch=overfit_batch,
            )
            scheduler.step()

            eval_loader = [overfit_batch] if overfit_batch is not None else loaders["val"]
            val_stats = evaluate_loader(
                model=model,
                loader=eval_loader,
                criterion=criterion,
                device=device,
                threshold=cfg.threshold,
                tolerance_px=cfg.boundary_tolerance_px,
            )
            ep_sec = time.perf_counter() - ep_t0

            row = {
                "epoch": epoch,
                "epoch_sec": round(ep_sec, 3),
                "lr": float(optimizer.param_groups[0]["lr"]),
                **{f"train_{k}": round(v, 5) for k, v in train_stats.items()},
                **{f"val_{k}": round(v, 5) for k, v in val_stats.items()},
            }
            history.append(row)

            if mlflow_active and mlflow_mod is not None:
                mlflow_mod.log_metrics(
                    {k: float(v) for k, v in row.items() if k != "epoch"},
                    step=epoch,
                )

            score = val_stats["selection_score"]
            improved = score > best_score
            if improved:
                best_score = score
                best_epoch = epoch
                epochs_no_improve = 0
                torch.save(
                    {
                        "model_name": model_name,
                        "input_mode": input_mode,
                        "epoch": epoch,
                        "val_selection_score": score,
                        "model_state_dict": model.state_dict(),
                        "config": cfg.to_dict(),
                    },
                    best_ckpt,
                )
            else:
                epochs_no_improve += 1

            marker = "*" if improved else ""
            print(
                f"Epoch {epoch:03d}/{cfg.epochs:03d} ({ep_sec:.1f}s) | "
                f"tr_loss={train_stats['loss_total']:.4f} | val_loss={val_stats['loss_total']:.4f} | "
                f"ext_IoU={val_stats['extent_iou']:.4f} | ext_Dice={val_stats['extent_dice']:.4f} | "
                f"bnd_F1(0px)={val_stats['boundary_f1_exact']:.4f} | "
                f"bnd_F1({cfg.boundary_tolerance_px}px)={val_stats[tol_key]:.4f} {marker}"
            )

            if not cfg.overfit_one_batch and epochs_no_improve >= cfg.early_stopping_patience:
                print(f"Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
                break

        total_train_sec = time.perf_counter() - train_start

        # Save history & training curves
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        _plot_training_curves(history, out_dir / "training_curves.png", model_name=model_name)

        # Reload best checkpoint and evaluate on held-out geographic test split
        ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

        test_metrics = evaluate_loader(
            model=model,
            loader=loaders["test"],
            criterion=criterion,
            device=device,
            threshold=cfg.threshold,
            tolerance_px=cfg.boundary_tolerance_px,
        )
        latency_ms = measure_inference_latency(
            model, sample_x[: min(4, sample_x.shape[0])], device=device
        )

        summary = {
            "model_name": model_name,
            "run_folder": run_folder,
            "input_mode": input_mode,
            "device": str(device),
            "best_epoch": best_epoch,
            "epochs_ran": len(history),
            "total_train_sec": round(total_train_sec, 2),
            "avg_epoch_sec": round(total_train_sec / max(len(history), 1), 2),
            "inference_ms_per_sample": round(latency_ms, 3),
            **param_stats,
            **{k: round(v, 5) for k, v in test_metrics.items()},
        }
        (out_dir / "test_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        save_prediction_maps(
            model=model,
            loader=loaders["test"],
            device=device,
            out_dir=out_dir / "predictions",
            threshold=cfg.threshold,
            max_samples=cfg.num_vis_samples,
        )

        if mlflow_active and mlflow_mod is not None:
            mlflow_mod.log_metrics(
                {
                    "best_epoch": float(best_epoch),
                    "epochs_ran": float(len(history)),
                    "total_train_sec": float(summary["total_train_sec"]),
                    "avg_epoch_sec": float(summary["avg_epoch_sec"]),
                    "inference_ms_per_sample": float(summary["inference_ms_per_sample"]),
                    **{f"test_{k}": float(v) for k, v in test_metrics.items()},
                }
            )
            for art in ("config.json", "history.json", "test_metrics.json", "training_curves.png"):
                p = out_dir / art
                if p.exists():
                    mlflow_mod.log_artifact(str(p))
            pred_dir = out_dir / "predictions"
            if pred_dir.exists():
                mlflow_mod.log_artifacts(str(pred_dir), artifact_path="predictions")

        print("\n=== Held-Out Test Summary ===")
        print(json.dumps(summary, indent=2))
        return summary
    finally:
        if mlflow_active and mlflow_mod is not None:
            mlflow_mod.end_run()
