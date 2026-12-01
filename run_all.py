"""Master runner to dry-run or sequentially train/evaluate all 6 proposal models.

Usage examples:
  # Phase 4: Dry-run all 6 models (shape, loss, backward gradients, latency)
  python run_all.py --dry-run

  # Phase 6: Pilot run on all 6 models with shared hyperparameters
  python run_all.py --epochs 15 --batch-size 16

  # Run a subset of models only
  python run_all.py --models unet_single unet_multidate --epochs 30
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from models import MODELS

ALL_MODELS = list(MODELS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multiple field-boundary models sequentially.")
    parser.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    parser.add_argument("--data-dir", type=str, default="data/subset_NL")
    parser.add_argument("--output-root", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--mlflow-uri", type=str, default="file:./mlruns")
    parser.add_argument("--mlflow-experiment", type=str, default="ELEC576-Field-Boundary-Mapping")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overfit-one-batch", action="store_true")
    args = parser.parse_args()

    for m in args.models:
        cmd = [
            sys.executable,
            "train.py",
            "--model", m,
            "--data-dir", args.data_dir,
            "--output-root", args.output_root,
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--lr", str(args.lr),
            "--seed", str(args.seed),
            "--device", args.device,
            "--mlflow-uri", args.mlflow_uri,
            "--mlflow-experiment", args.mlflow_experiment,
        ]
        if args.no_mlflow:
            cmd.append("--no-mlflow")
        if args.dry_run:
            cmd.append("--dry-run")
        if args.overfit_one_batch:
            cmd.append("--overfit-one-batch")

        print(f"\n>>> Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    if not args.dry_run and not args.overfit_one_batch:
        print("\n>>> Aggregating cross-model comparison table...")
        subprocess.run(
            [sys.executable, "-m", "utils.compare_results", "--output-root", args.output_root],
            check=True,
        )
        print("\n>>> Exporting poster & report figures, LaTeX table, and failure analyses...")
        poster_cmd = [
            sys.executable,
            "-m",
            "utils.poster_report_artifacts",
            "--data-dir", args.data_dir,
            "--output-root", args.output_root,
            "--device", args.device,
            "--mlflow-uri", args.mlflow_uri,
            "--mlflow-experiment", args.mlflow_experiment,
        ]
        if args.no_mlflow:
            poster_cmd.append("--no-mlflow")
        subprocess.run(poster_cmd, check=True)


if __name__ == "__main__":
    main()
