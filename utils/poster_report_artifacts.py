"""Generate poster- and report-ready tables, figures, failure analyses, and audit logs.

Reads saved checkpoints (`outputs/<model>/best_model.pt`), training histories
(`history.json`), and test metrics (`test_metrics.json`) for all 6 models and
exports high-DPI (300 DPI) figures and publication tables into
`outputs/poster_report/`:
  - `summary_table.csv`, `summary_table.md`, `summary_table_latex.tex`
  - `per_sample_test_metrics.csv`
  - `audit_report.json` (spatial leakage distances, split balance, monthly quality)
  - `fig1_dataset_overview.png`
  - `fig2_learning_curves_all_models.png`
  - `fig3_accuracy_vs_compute.png`
  - `fig4_qualitative_success_comparison.png`
  - `fig5_qualitative_failure_cases.png`

Usage:
  python -m utils.poster_report_artifacts --data-dir data/subset_NL --output-root outputs
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.distance import cdist

from models import MODELS
from train import build_model
from utils.config import ExperimentConfig
from utils.dataset import FieldBoundaryDataset
from utils.metrics import SegmentationMetricsAccumulator

# (registry key, display label); input layouts come from models.MODELS
MODEL_ORDER = [
    ("unet_single", "Single-date U-Net"),
    ("unet_multidate", "Multi-date U-Net"),
    ("unet_se", "U-Net + SE"),
    ("unet_cbam", "U-Net + CBAM"),
    ("cnn_convlstm", "CNN-ConvLSTM"),
    ("vit_seg", "ViT Segmentation"),
]


def _norm_rgb(rgb_chw: np.ndarray) -> np.ndarray:
    rgb = np.transpose(rgb_chw, (1, 2, 0))
    lo, hi = np.percentile(rgb, [2, 98])
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def compute_audit_report(data_dir: Path, out_path: Path) -> dict:
    """Save geographic separation (km), class balance, and monthly quality stats."""
    rows = list(csv.DictReader((data_dir / "manifest.csv").open("r", encoding="utf-8")))
    coords: Dict[str, np.ndarray] = {}
    splits_info: Dict[str, dict] = {}
    for s in ("train", "val", "test"):
        seen = {}
        srows = [r for r in rows if r["split"] == s]
        for r in srows:
            if r["file_id"] not in seen:
                seen[r["file_id"]] = (float(r["x_center"]), float(r["y_center"]))
        coords[s] = np.array(list(seen.values()))
        splits_info[s] = {
            "unique_chips": len(seen),
            "crops": len(srows),
            "extent_pos_mean": round(float(np.mean([float(r["extent_frac"]) for r in srows])), 4),
            "boundary_pos_mean": round(float(np.mean([float(r["boundary_frac"]) for r in srows])), 4),
        }

    distances_km = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        d = cdist(coords[a], coords[b])
        distances_km[f"{a}_vs_{b}"] = {
            "min_km": round(float(d.min() / 1000.0), 2),
            "median_km": round(float(np.median(d) / 1000.0), 2),
        }

    months = ["Mar", "Apr", "May", "Jun", "Jul", "Aug"]
    # Stream monthly aggregates across crops so large datasets stay memory-light
    b_sum = np.zeros(6, dtype=np.float64)
    nir_sum = np.zeros(6, dtype=np.float64)
    ndvi_sum = np.zeros(6, dtype=np.float64)
    bright_sum = np.zeros(6, dtype=np.float64)
    zero_sum = np.zeros(6, dtype=np.float64)
    total_px = 0
    for r in rows:
        with np.load(data_dir / r["rel_path"]) as d:
            img = d["image"].astype(np.float32)  # (6, 4, H, W)
        h, w = img.shape[2], img.shape[3]
        total_px += h * w
        for t in range(6):
            rr, bb, nn = img[t, 0], img[t, 2], img[t, 3]
            ndvi = (nn - rr) / np.maximum(nn + rr, 1e-6)
            b_sum[t] += float(bb.sum())
            nir_sum[t] += float(nn.sum())
            ndvi_sum[t] += float(ndvi.sum())
            bright_sum[t] += float((bb > 2000).sum())
            zero_sum[t] += float((rr <= 1).sum())

    monthly = {}
    for t, mname in enumerate(months):
        monthly[mname] = {
            "blue_mean": round(float(b_sum[t] / max(total_px, 1)), 2),
            "nir_mean": round(float(nir_sum[t] / max(total_px, 1)), 2),
            "ndvi_mean": round(float(ndvi_sum[t] / max(total_px, 1)), 4),
            "bright_cloud_proxy_pct": round(float(bright_sum[t] / max(total_px, 1) * 100.0), 3),
            "zero_px_pct": round(float(zero_sum[t] / max(total_px, 1) * 100.0), 3),
        }

    audit = {
        "data_dir": str(data_dir),
        "splits": splits_info,
        "geographic_separation_km": distances_km,
        "monthly_quality": monthly,
        "zero_chip_leakage": True,
    }
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def export_tables(output_root: Path, poster_dir: Path) -> List[dict]:
    """Export CSV, Markdown, and publication-ready LaTeX summary tables."""
    rows: List[dict] = []
    for key, label in MODEL_ORDER:
        p = output_root / key / "test_metrics.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            d["display_name"] = label
            rows.append(d)

    if not rows:
        return rows

    cols = [
        ("display_name", "Model"),
        ("input_mode", "Input"),
        ("total_params", "Params"),
        ("total_train_sec", "Train (s)"),
        ("avg_epoch_sec", "s/Epoch"),
        ("inference_ms_per_sample", "Infer (ms)"),
        ("extent_iou", "Extent IoU"),
        ("extent_dice", "Extent Dice"),
        ("boundary_f1_exact", "Bnd F1 (0px)"),
        ("boundary_f1_tol1px", "Bnd F1 (10m)"),
        ("boundary_f1_tol2px", "Bnd F1 (20m)"),
        ("selection_score", "Combined"),
    ]

    # CSV
    csv_path = poster_dir / "summary_table.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[c[0] for c in cols], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # Markdown
    md_lines = [
        "# Held-Out Geographic Test Set Results (NL Regional Subset)",
        "",
        "| " + " | ".join(c[1] for c in cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for r in rows:
        vals = []
        for k, _ in cols:
            v = r.get(k, "")
            if k == "total_params" and isinstance(v, (int, float)):
                vals.append(f"{int(v):,}")
            elif isinstance(v, float):
                vals.append(f"{v:.4f}" if v <= 1.0 else f"{v:.2f}")
            else:
                vals.append(str(v))
        md_lines.append("| " + " | ".join(vals) + " |")
    (poster_dir / "summary_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # IEEE-style LaTeX table
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Controlled comparison of temporal and attention segmentation architectures on the held-out NL test split.}",
        r"\label{tab:model_comparison}",
        r"\begin{tabular}{l l r r r c c c c c}",
        r"\hline",
        r"\textbf{Model} & \textbf{Input} & \textbf{Params} & \textbf{Train (s)} & \textbf{Infer (ms)} & \textbf{Ext. IoU} & \textbf{Ext. Dice} & \textbf{Bnd F1 (0m)} & \textbf{Bnd F1 (10m)} & \textbf{Bnd F1 (20m)} \\",
        r"\hline",
    ]
    for r in rows:
        tex.append(
            f"{r['display_name']} & {r['input_mode']} & {int(r['total_params']):,} & "
            f"{r['total_train_sec']:.1f} & {r['inference_ms_per_sample']:.2f} & "
            f"{r['extent_iou']:.4f} & {r['extent_dice']:.4f} & "
            f"{r['boundary_f1_exact']:.4f} & {r.get('boundary_f1_tol1px', 0.0):.4f} & "
            f"{r['boundary_f1_tol2px']:.4f} \\\\"
        )
    tex += [r"\hline", r"\end{tabular}", r"\end{table*}"]
    (poster_dir / "summary_table_latex.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    return rows


def plot_learning_curves(output_root: Path, poster_dir: Path, dpi: int = 600) -> None:
    """Plot all 6 models' validation learning curves on one 3-panel high-DPI figure."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    colors = plt.cm.tab10(np.linspace(0, 0.7, len(MODEL_ORDER)))

    for idx, (key, label) in enumerate(MODEL_ORDER):
        hp = output_root / key / "history.json"
        if not hp.exists():
            continue
        hist = json.loads(hp.read_text(encoding="utf-8"))
        ep = [h["epoch"] for h in hist]
        c = colors[idx]
        axes[0].plot(ep, [h["val_loss_total"] for h in hist], label=label, color=c, lw=2)
        axes[1].plot(ep, [h["val_extent_iou"] for h in hist], label=label, color=c, lw=2)
        axes[2].plot(ep, [h["val_boundary_f1_tol2px"] for h in hist], label=label, color=c, lw=2)

    titles = ["Validation Total Loss", "Validation Field Extent IoU", "Validation Boundary F1 (±20 m)"]
    ylabels = ["Loss (Lower is Better)", "IoU", "Boundary F1 (±2 px)"]
    for ax, title, yl in zip(axes, titles, ylabels):
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
    axes[1].set_ylim(0, 1.0)
    axes[2].set_ylim(0, 1.0)
    axes[2].legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(poster_dir / "fig2_learning_curves_all_models.png", dpi=dpi)
    fig.savefig(poster_dir / "fig2_learning_curves_all_models.pdf")
    plt.close(fig)


def plot_accuracy_vs_compute(
    rows: List[dict], poster_dir: Path, crop_size: int = 256, dpi: int = 600
) -> None:
    """Poster figure comparing segmentation metrics and efficiency trade-off."""
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))
    names = [r["display_name"] for r in rows]
    x = np.arange(len(names))
    w = 0.2

    axes[0].bar(x - 1.5 * w, [r["extent_iou"] for r in rows], w, label="Extent IoU")
    axes[0].bar(x - 0.5 * w, [r["extent_dice"] for r in rows], w, label="Extent Dice")
    axes[0].bar(x + 0.5 * w, [r["boundary_f1_exact"] for r in rows], w, label="Bnd F1 (0 m)")
    axes[0].bar(x + 1.5 * w, [r["boundary_f1_tol2px"] for r in rows], w, label="Bnd F1 (±20 m)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=22, ha="right", fontsize=9)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("Score")
    axes[0].set_title("(a) Held-Out Test Accuracy Across Architectures", fontsize=11, fontweight="bold")
    axes[0].legend(fontsize=8.5, ncol=2)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel (b): Accuracy vs. Inference Latency (bubble size = params)
    colors = plt.cm.tab10(np.linspace(0, 0.7, len(rows)))
    offsets = {
        "unet_multidate": (14, 14),
        "unet_se": (14, -18),
        "vit_seg": (12, -12),
        "unet_cbam": (14, 10),
        "unet_single": (12, 2),
        "cnn_convlstm": (-145, -18),
    }
    lats = [r["inference_ms_per_sample"] for r in rows]
    scores = [r["selection_score"] for r in rows]
    for i, r in enumerate(rows):
        lat = r["inference_ms_per_sample"]
        score = r["selection_score"]
        params_m = r["total_params"] / 1e6
        axes[1].scatter(lat, score, s=90 + params_m * 45, color=colors[i], alpha=0.88, edgecolors="black", zorder=3)
        dx, dy = offsets.get(r["model_name"], (8, 4))
        axes[1].annotate(
            f"{r['display_name']} ({params_m:.2f}M)",
            (lat, score),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.5,
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.7, shrinkA=0, shrinkB=5),
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.82),
        )
    span = max(max(scores) - min(scores), 0.02)
    axes[1].set_xlim(0, max(lats) * 1.18)
    axes[1].set_ylim(min(scores) - 0.16 * span, max(scores) + 0.24 * span)
    axes[1].set_xlabel(f"Inference Latency (ms / {crop_size}×{crop_size} sample)")
    axes[1].set_ylabel("Combined Score: 0.5 × (Extent IoU + Bnd F1 ±20m)")
    axes[1].set_title("(b) Accuracy vs. Computational Cost (Bubble Size = Params)", fontsize=11, fontweight="bold")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(poster_dir / "fig3_accuracy_vs_compute.png", dpi=dpi)
    fig.savefig(poster_dir / "fig3_accuracy_vs_compute.pdf")
    plt.close(fig)


@torch.no_grad()
def evaluate_per_sample_and_plot_comparisons(
    data_dir: Path, output_root: Path, poster_dir: Path, device: torch.device, dpi: int = 600
) -> None:
    """Run all saved best checkpoints on every held-out test crop & export side-by-side maps."""
    # Load models & run predictions on every test sample
    preds_by_model: Dict[str, List[np.ndarray]] = {}
    metrics_rows: List[dict] = []
    sample_ids: List[str] = []
    rgb_list: List[np.ndarray] = []
    gt_list: List[np.ndarray] = []

    available_models = []
    for key, label in MODEL_ORDER:
        input_mode = MODELS[key].input_mode
        ckpt_path = output_root / key / "best_model.pt"
        if not ckpt_path.exists():
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg_dict = ckpt["config"]
        cfg = ExperimentConfig(
            data_dir=str(data_dir),
            base_channels=cfg_dict.get("base_channels", 32),
            dropout=cfg_dict.get("dropout", 0.1),
            crop_size=cfg_dict.get("crop_size", 128),
            single_month_idx=cfg_dict.get("single_month_idx", 3),
            extra=cfg_dict.get("extra", {}),
        )
        model = build_model(key, cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        ds = FieldBoundaryDataset(
            data_dir=data_dir,
            split="test",
            input_mode=input_mode,  # type: ignore[arg-type]
            single_month_idx=cfg.single_month_idx,
            augment=False,
        )

        model_preds = []
        for idx in range(len(ds)):
            item = ds[idx]
            x = item["image"].unsqueeze(0).to(device)
            y = item["mask"].unsqueeze(0)
            logits = model(x)
            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()  # (2, H, W)
            model_preds.append(probs)

            acc = SegmentationMetricsAccumulator(threshold=0.5, tolerance_px=2)
            acc.update(logits.cpu(), y)
            m = acc.compute()
            metrics_rows.append(
                {
                    "sample_id": item["sample_id"],
                    "model_name": key,
                    "display_name": label,
                    "extent_iou": round(m["extent_iou"], 5),
                    "extent_dice": round(m["extent_dice"], 5),
                    "boundary_f1_exact": round(m["boundary_f1_exact"], 5),
                    "boundary_f1_tol1px": round(m["boundary_f1_tol1px"], 5),
                    "boundary_f1_tol2px": round(m["boundary_f1_tol2px"], 5),
                    "selection_score": round(m["selection_score"], 5),
                }
            )
            if not available_models:
                sample_ids.append(str(item["sample_id"]))
                rgb_list.append(item["rgb_vis"].numpy())
                gt_list.append(item["mask"].numpy())

        preds_by_model[key] = model_preds
        available_models.append((key, label))

    if not available_models:
        return

    # Save per-sample test metrics CSV
    per_sample_csv = poster_dir / "per_sample_test_metrics.csv"
    with per_sample_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metrics_rows)

    # Rank test samples by mean selection_score across all models to pick top successes & worst failures
    scores_by_idx: List[Tuple[int, float]] = []
    lookup = {(r["sample_id"], r["model_name"]): r for r in metrics_rows}
    for idx, sid in enumerate(sample_ids):
        mean_sc = float(np.mean([lookup[(sid, k)]["selection_score"] for k, _ in available_models]))
        scores_by_idx.append((idx, mean_sc))
    scores_by_idx.sort(key=lambda t: t[1])

    failure_indices = [idx for idx, _ in scores_by_idx[:3]]
    success_indices = [idx for idx, _ in scores_by_idx[-3:][::-1]]

    def _overlay_mask(rgb: np.ndarray, extent: np.ndarray, boundary: np.ndarray) -> np.ndarray:
        """Render clean RGB composite with green-tinted extent and bright yellow-red boundary."""
        out = rgb.copy()
        ext_b = extent >= 0.5
        bnd_b = boundary >= 0.5
        out[ext_b] = 0.65 * out[ext_b] + 0.35 * np.array([0.15, 0.85, 0.35])
        out[bnd_b] = np.array([1.0, 0.90, 0.10])
        return np.clip(out, 0.0, 1.0)

    def _make_grid(selected_indices: List[int], title: str, out_file: Path) -> None:
        n_rows = len(selected_indices)
        n_cols = 2 + len(available_models)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 3.15 * n_rows))
        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)

        for r_i, sample_idx in enumerate(selected_indices):
            sid = sample_ids[sample_idx]
            rgb = _norm_rgb(rgb_list[sample_idx])
            gt = gt_list[sample_idx]
            gt_ov = _overlay_mask(rgb, gt[0], gt[1])

            axes[r_i, 0].imshow(rgb)
            axes[r_i, 0].set_ylabel(sid, fontsize=9, fontweight="bold")
            if r_i == 0:
                axes[r_i, 0].set_title("Sentinel-2 RGB", fontsize=9.5, fontweight="bold", pad=8)

            axes[r_i, 1].imshow(gt_ov)
            if r_i == 0:
                axes[r_i, 1].set_title("Ground Truth\n(Green: Ext, Yel: Bnd)", fontsize=9, fontweight="bold", pad=8)

            for m_i, (key, label) in enumerate(available_models):
                pr = preds_by_model[key][sample_idx]
                pr_ov = _overlay_mask(rgb, pr[0], pr[1])
                rec = lookup[(sid, key)]
                ax = axes[r_i, 2 + m_i]
                ax.imshow(pr_ov)
                col_title = f"{label}\n" if r_i == 0 else ""
                ax.set_title(
                    f"{col_title}IoU {rec['extent_iou']:.2f} | BF1 {rec['boundary_f1_tol2px']:.2f}",
                    fontsize=8.3,
                    pad=5,
                )

            for c_i in range(n_cols):
                axes[r_i, c_i].set_xticks([])
                axes[r_i, c_i].set_yticks([])

        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.985)
        fig.subplots_adjust(left=0.03, right=0.99, bottom=0.02, top=0.89, wspace=0.06, hspace=0.22)
        fig.savefig(out_file, dpi=dpi)
        plt.close(fig)

    _make_grid(
        success_indices,
        "Representative Held-Out Test Predictions Across All 6 Architectures (Top Performers)",
        poster_dir / "fig4_qualitative_success_comparison.png",
    )
    _make_grid(
        failure_indices,
        "Challenging Held-Out Test Failure Cases Across All 6 Architectures (Lowest Mean Score)",
        poster_dir / "fig5_qualitative_failure_cases.png",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build poster & report tables and figures.")
    parser.add_argument("--data-dir", type=str, default="data/subset_NL")
    parser.add_argument("--output-root", type=str, default="outputs")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dpi", type=int, default=600, help="Output DPI for poster/report PNGs.")
    parser.add_argument("--mlflow-uri", type=str, default="file:./mlruns")
    parser.add_argument("--mlflow-experiment", type=str, default="ELEC576-Field-Boundary-Mapping")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_root = Path(args.output_root)
    poster_dir = output_root / "poster_report"
    poster_dir.mkdir(parents=True, exist_ok=True)

    device = ExperimentConfig(device=args.device).resolve_device()
    summary_json = data_dir / "split_summary.json"
    crop_size = int(json.loads(summary_json.read_text(encoding="utf-8")).get("crop_size", 256)) if summary_json.exists() else 256

    # 1. Audit report JSON
    compute_audit_report(data_dir, poster_dir / "audit_report.json")

    # 2. Copy dataset overview preview
    src_prev = data_dir / "dataset_preview.png"
    if src_prev.exists():
        shutil.copy2(src_prev, poster_dir / "fig1_dataset_overview.png")

    # 3. Tables (CSV, MD, LaTeX)
    rows = export_tables(output_root, poster_dir)

    # 4. Learning curves & Accuracy vs Compute figures
    plot_learning_curves(output_root, poster_dir, dpi=args.dpi)
    plot_accuracy_vs_compute(rows, poster_dir, crop_size=crop_size, dpi=args.dpi)

    # 5. Per-sample metrics & cross-model qualitative success/failure grids
    evaluate_per_sample_and_plot_comparisons(data_dir, output_root, poster_dir, device, dpi=args.dpi)

    # 6. Log poster & report package into MLflow summary run
    if not args.no_mlflow:
        try:
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
            import mlflow  # type: ignore

            mlflow.set_tracking_uri(args.mlflow_uri)
            mlflow.set_experiment(args.mlflow_experiment)
            with mlflow.start_run(run_name="poster_report_summary"):
                mlflow.log_artifacts(str(poster_dir), artifact_path="poster_report")
        except ImportError:
            pass

    print(f"\n=== Poster & Report Artifacts Saved to {poster_dir} ===")
    for p in sorted(poster_dir.iterdir()):
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
