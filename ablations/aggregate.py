"""Summarize the H2 ablations across seeds.

  python -m ablations.aggregate --root outputs_ablation

Writes <root>/h2_summary.csv and <root>/h2_summary.md with
  1. mean ± std over seeds per (variant, base_channels) for accuracy and cost;
  2. seed-level differences vs. multidate_c32 (mean ± std of the per-seed gap, and how
     many seeds the variant wins) -- this is the evidence that the gap survives retraining;
  3. paired Wilcoxon tests on per-chip scores averaged over seeds (n = test chips).
Seeds are paired by seed number when computing per-seed gaps.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["extent_iou", "extent_dice", "boundary_f1_exact", "boundary_f1_tol1px", "boundary_f1_tol2px"]
COST = ["total_params", "avg_epoch_sec", "inference_ms_per_sample", "best_epoch"]
NAME_RE = re.compile(r"^(?P<variant>[a-z_]+)_c(?P<base>\d+)_s(?P<seed>\d+)$")


def load_runs(root: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(root.glob("*/test_metrics.json")):
        m = NAME_RE.match(f.parent.name)
        if not m:
            continue
        d = json.loads(f.read_text())
        rows.append({"variant": m["variant"], "base": int(m["base"]), "seed": int(m["seed"]),
                     "run": f.parent.name, **{k: d.get(k, np.nan) for k in METRICS + COST}})
    if not rows:
        raise SystemExit(f"no <variant>_c<base>_s<seed>/test_metrics.json found under {root}")
    return pd.DataFrame(rows)


def fmt(mean, std, digits=4):
    return f"{mean:.{digits}f} ± {std:.{digits}f}" if np.isfinite(std) else f"{mean:.{digits}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs_ablation")
    ap.add_argument("--baseline", default="multidate_c32")
    args = ap.parse_args()
    root = Path(args.root)
    df = load_runs(root)
    df["model"] = df["variant"] + "_c" + df["base"].astype(str)

    # 1. mean ± std over seeds
    g = df.groupby("model")
    summ = g[METRICS + COST].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ["n_seeds"] = g.size()
    summ = summ.sort_values("boundary_f1_exact_mean", ascending=False)
    summ.to_csv(root / "h2_summary.csv")

    lines = ["# H2 ablations: ConvLSTM vs. channel stacking (mean ± std over seeds)", "",
             "| model | seeds | params | Ext. IoU | Bnd F1 (0 m) | Bnd F1 (±10 m) | Bnd F1 (±20 m) | s/epoch | ms/chip |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, r in summ.iterrows():
        lines.append(
            f"| {name} | {int(r.n_seeds)} | {r.total_params_mean / 1e6:.2f}M | "
            f"{fmt(r.extent_iou_mean, r.extent_iou_std)} | {fmt(r.boundary_f1_exact_mean, r.boundary_f1_exact_std)} | "
            f"{fmt(r.boundary_f1_tol1px_mean, r.boundary_f1_tol1px_std)} | {fmt(r.boundary_f1_tol2px_mean, r.boundary_f1_tol2px_std)} | "
            f"{r.avg_epoch_sec_mean:.1f} | {r.inference_ms_per_sample_mean:.2f} |")

    # 2. per-seed gaps vs baseline
    base = df[df.model == args.baseline].set_index("seed")
    if len(base):
        lines += ["", f"## Per-seed difference vs. {args.baseline} (paired by seed)", "",
                  "| model | paired seeds | Δ Ext. IoU | Δ Bnd F1 (0 m) | Δ Bnd F1 (±10 m) | seeds won (Bnd F1 0 m) |",
                  "|---|---|---|---|---|---|"]
        for name in summ.index:
            if name == args.baseline:
                continue
            other = df[df.model == name].set_index("seed")
            common = sorted(set(other.index) & set(base.index))
            if not common:
                continue
            d = other.loc[common, METRICS] - base.loc[common, METRICS]
            won = int((d["boundary_f1_exact"] > 0).sum())
            sd = lambda c: d[c].std() if len(common) > 1 else np.nan  # noqa: E731
            lines.append(f"| {name} | {len(common)} | {fmt(d['extent_iou'].mean(), sd('extent_iou'))} | "
                         f"{fmt(d['boundary_f1_exact'].mean(), sd('boundary_f1_exact'))} | "
                         f"{fmt(d['boundary_f1_tol1px'].mean(), sd('boundary_f1_tol1px'))} | {won}/{len(common)} |")

    # 3. paired Wilcoxon on per-chip scores averaged over seeds
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    chips = {}
    for name in summ.index:
        parts = [pd.read_csv(root / r / "per_chip_test.csv").set_index("sample_id")
                 for r in df[df.model == name].run if (root / r / "per_chip_test.csv").exists()]
        if parts:
            chips[name] = sum(parts) / len(parts)
    pairs = [(a, args.baseline) for a in chips if a != args.baseline]
    if "temporal_mean_c32" in chips:
        pairs += [(a, "temporal_mean_c32") for a in chips if a.startswith("convlstm") or a.startswith("bottleneck")]
    if wilcoxon and args.baseline in chips:
        lines += ["", "## Paired Wilcoxon on per-chip scores (averaged over seeds)", "",
                  "| comparison | n chips | mean Δ Ext. IoU | p | mean Δ Bnd F1 (0 m) | p |", "|---|---|---|---|---|---|"]
        for a, b in pairs:
            if b not in chips:
                continue
            j = chips[a].join(chips[b], lsuffix="_a", rsuffix="_b", how="inner")
            cells = []
            for k in ("extent_iou", "boundary_f1_exact"):
                diff = j[f"{k}_a"] - j[f"{k}_b"]
                p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
                cells += [f"{diff.mean():+.4f}", f"{p:.2e}"]
            lines.append(f"| {a} vs {b} | {len(j)} | " + " | ".join(cells) + " |")
        lines += ["", "Note: per-chip tests show the difference is consistent across test chips; "
                      "the per-seed table shows whether it survives retraining. Report both."]

    (root / "h2_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
