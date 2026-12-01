"""Aggregate and visualize held-out test results across all trained models.

Scans `outputs/*/test_metrics.json` and writes:
  - `outputs/comparison_table.csv`
  - `outputs/comparison_table.md`
  - `outputs/comparison_chart.png`
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def collect_results(output_root: Path) -> List[dict]:
    rows = []
    for path in sorted(output_root.glob("*/test_metrics.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        rows.append(data)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare held-out test metrics across models.")
    parser.add_argument("--output-root", type=str, default="outputs")
    args = parser.parse_args()

    out_root = Path(args.output_root)
    rows = collect_results(out_root)
    if not rows:
        print(f"No test_metrics.json files found under {out_root}")
        return

    tol_key = "boundary_f1_tol2px" if "boundary_f1_tol2px" in rows[0] else next(
        (k for k in rows[0] if k.startswith("boundary_f1_tol")), "boundary_f1_tol2px"
    )
    cols = [
        "model_name",
        "input_mode",
        "total_params",
        "total_train_sec",
        "avg_epoch_sec",
        "inference_ms_per_sample",
        "extent_iou",
        "extent_dice",
        "boundary_f1_exact",
        "boundary_f1_tol1px",
        tol_key,
        "selection_score",
    ]

    csv_path = out_root / "comparison_table.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # Markdown table
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    md_lines = ["# Cross-Model Comparison (Held-Out Geographic Test Set)", "", header, sep]
    for r in rows:
        vals = [str(r.get(c, "")) for c in cols]
        md_lines.append("| " + " | ".join(vals) + " |")
    md_path = out_root / "comparison_table.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Summary bar chart
    names = [r["model_name"] for r in rows]
    x = np.arange(len(names))
    width = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].bar(x - width, [r["extent_iou"] for r in rows], width, label="Extent IoU")
    axes[0].bar(x, [r["extent_dice"] for r in rows], width, label="Extent Dice")
    axes[0].bar(x + width, [r.get(tol_key, 0.0) for r in rows], width, label=tol_key)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=25, ha="right")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Segmentation & Boundary Accuracy")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x - 0.18, [r["total_params"] / 1e6 for r in rows], 0.35, label="Params (M)")
    ax2 = axes[1].twinx()
    ax2.plot(x, [r["inference_ms_per_sample"] for r in rows], "o-", color="tab:red", label="Latency (ms/img)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=25, ha="right")
    axes[1].set_ylabel("Parameters (Millions)")
    ax2.set_ylabel("Inference Latency (ms / sample)", color="tab:red")
    axes[1].set_title("Computational Cost")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_root / "comparison_chart.png", dpi=600)
    plt.close(fig)

    print("\n".join(md_lines))
    print(f"\nSaved {csv_path}, {md_path}, and {out_root / 'comparison_chart.png'}")


if __name__ == "__main__":
    main()
