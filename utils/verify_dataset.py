"""Dataset, DataLoader, Loss, and Metric verification script (Sequential Debug Phases 2-3).

Checks:
  1. Split directory layout (train/val/test) and metadata files.
  2. Strict geographic / chip-level separation (zero file_id overlap).
  3. Tensor shapes, finiteness (zero NaN/Inf), and binary mask values across all .npz files.
  4. DataLoader batch shapes for `single`, `stacked`, and `sequence` input modes.
  5. Loss finiteness and metric identity checks (perfect pred -> 1.0).
  6. Exports a visual alignment preview (`dataset_preview.png`) showing Mar/Jun/Aug RGB,
     NDVI-proxy (NIR), GT extent, and GT boundary side by side.

Usage:
  python -m utils.verify_dataset --data-dir data/subset_NL
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from utils.config import ExperimentConfig
from utils.dataset import build_dataloaders
from utils.losses import ExtentBoundaryLoss
from utils.metrics import SegmentationMetricsAccumulator


def _norm_vis(arr: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(arr, [2, 98])
    return np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def save_dataset_preview(data_dir: Path, num_samples: int = 4) -> Path:
    train_files = sorted((data_dir / "train").glob("*.npz"))[:num_samples]
    fig, axes = plt.subplots(len(train_files), 6, figsize=(17, 3.0 * len(train_files)))
    if len(train_files) == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Mar RGB (t=0)",
        "Jun RGB (t=3)",
        "Aug RGB (t=5)",
        "Jun NIR (B8)",
        "GT Extent",
        "GT Boundary",
    ]
    for row_idx, npz_path in enumerate(train_files):
        with np.load(npz_path) as d:
            img = d["image"].astype(np.float32)  # (6, 4, H, W) [R, G, B, NIR]
            msk = d["mask"].astype(np.float32)   # (2, H, W)    [extent, boundary]

        panels = [
            (_norm_vis(np.transpose(img[0, :3], (1, 2, 0))), None),
            (_norm_vis(np.transpose(img[3, :3], (1, 2, 0))), None),
            (_norm_vis(np.transpose(img[5, :3], (1, 2, 0))), None),
            (_norm_vis(img[3, 3]), "YlGn"),
            (msk[0], "viridis"),
            (msk[1], "magma"),
        ]
        for col_idx, (arr, cmap) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(arr, cmap=cmap)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(npz_path.stem, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    out_path = data_dir / "dataset_preview.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=600)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify prepared subset dataset, loaders, loss & metrics.")
    parser.add_argument("--data-dir", type=str, default="data/subset_NL")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    print(f"=== Verifying Dataset at {data_dir} ===")

    # 1. Required files
    for fname in ("manifest.csv", "normalization_stats.json", "split_summary.json"):
        p = data_dir / fname
        assert p.exists(), f"Missing required file: {p}"
    stats = json.loads((data_dir / "normalization_stats.json").read_text(encoding="utf-8"))
    summary = json.loads((data_dir / "split_summary.json").read_text(encoding="utf-8"))
    print("[PASS] Metadata files present. Summary:", summary["crops_per_split"])

    # 2. Manifest leakage audit
    with (data_dir / "manifest.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fids_by_split = {s: set() for s in ("train", "val", "test")}
    for r in rows:
        fids_by_split[r["split"]].add(r["file_id"])
    assert not (fids_by_split["train"] & fids_by_split["val"]), "Train/Val chip overlap!"
    assert not (fids_by_split["train"] & fids_by_split["test"]), "Train/Test chip overlap!"
    assert not (fids_by_split["val"] & fids_by_split["test"]), "Val/Test chip overlap!"
    print(
        "[PASS] Zero chip-level leakage across splits "
        f"(chips: train={len(fids_by_split['train'])}, val={len(fids_by_split['val'])}, test={len(fids_by_split['test'])})."
    )

    # 3. Exhaustive .npz tensor checks
    crop_size = int(summary["crop_size"])
    total_checked = 0
    for split in ("train", "val", "test"):
        files = sorted((data_dir / split).glob("*.npz"))
        assert len(files) > 0, f"Empty split directory: {split}"
        for p in files:
            with np.load(p) as d:
                img, msk = d["image"], d["mask"]
            assert img.shape == (6, 4, crop_size, crop_size), f"{p}: bad image shape {img.shape}"
            assert msk.shape == (2, crop_size, crop_size), f"{p}: bad mask shape {msk.shape}"
            assert np.isfinite(img).all(), f"{p}: non-finite values in image"
            assert np.isfinite(msk).all(), f"{p}: non-finite values in mask"
            assert set(np.unique(msk)).issubset({0.0, 1.0}), f"{p}: non-binary mask values"
            total_checked += 1
    print(f"[PASS] All {total_checked} .npz crops verified (shapes, finite values, binary masks).")

    # 4. DataLoader checks for all 3 input modes
    cfg = ExperimentConfig(data_dir=str(data_dir), batch_size=4, crop_size=crop_size)
    expected_shapes = {
        "single": (4, 4, crop_size, crop_size),
        "stacked": (4, 24, crop_size, crop_size),
        "sequence": (4, 6, 4, crop_size, crop_size),
    }
    for mode, exp_shape in expected_shapes.items():
        loaders = build_dataloaders(cfg, input_mode=mode)  # type: ignore[arg-type]
        batch = next(iter(loaders["train"]))
        assert tuple(batch["image"].shape) == exp_shape, (
            f"Mode {mode}: got {tuple(batch['image'].shape)}, expected {exp_shape}"
        )
        assert tuple(batch["mask"].shape) == (4, 2, crop_size, crop_size)
        assert torch.isfinite(batch["image"]).all()
        print(f"[PASS] DataLoader mode='{mode}' -> image={tuple(batch['image'].shape)}, mask={tuple(batch['mask'].shape)}")

    # 5. Loss & metric identity sanity check
    criterion = ExtentBoundaryLoss.from_config(cfg)
    y = batch["mask"]
    perfect_logits = torch.where(y > 0.5, torch.tensor(10.0), torch.tensor(-10.0))
    loss_perf, _ = criterion(perfect_logits, y)
    assert torch.isfinite(loss_perf) and loss_perf.item() < 0.05, f"Unexpected perfect loss: {loss_perf.item()}"

    acc = SegmentationMetricsAccumulator(threshold=0.5, tolerance_px=cfg.boundary_tolerance_px)
    acc.update(perfect_logits, y)
    m = acc.compute()
    assert m["extent_iou"] > 0.999 and m["boundary_f1_exact"] > 0.999 and m[f"boundary_f1_tol{cfg.boundary_tolerance_px}px"] > 0.999
    print(
        f"[PASS] Loss & Metric sanity check -> perfect_loss={loss_perf.item():.5f}, "
        f"extent_IoU={m['extent_iou']:.4f}, boundary_F1_tol{cfg.boundary_tolerance_px}px={m[f'boundary_f1_tol{cfg.boundary_tolerance_px}px']:.4f}"
    )

    # 6. Visual alignment preview
    preview_path = save_dataset_preview(data_dir, num_samples=4)
    print(f"[PASS] Saved visual alignment preview to {preview_path}")
    print("Train-only band mean/std:", stats["mean"], stats["std"])
    print("Train positive rates -> extent:", stats["train_extent_pos_rate"], "boundary:", stats["train_boundary_pos_rate"])


if __name__ == "__main__":
    main()
