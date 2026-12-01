"""Shared configuration and hyperparameters for fair cross-model comparison.

Every model implementation (Single-date U-Net, Multi-date U-Net, U-Net+SE,
U-Net+CBAM, CNN-ConvLSTM, and ViT Segmentation) imports defaults from this
module so preprocessing, splits, loss weights, optimizer, learning-rate schedule,
early stopping, and evaluation metrics stay strictly identical across runs.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Tuple

import torch


@dataclass
class ExperimentConfig:
    """Master configuration shared across all architectures."""

    # Reproducibility
    seed: int = 42

    # Dataset & region
    region: str = "NL"
    data_dir: str = "data/subset_NL"
    output_root: str = "outputs"
    bands: Tuple[str, ...] = ("B4", "B3", "B2", "B8")  # R, G, B, NIR
    num_months: int = 6  # Mar-Aug 2019 (indices 0..5)
    single_month_idx: int = 3  # June 2019 (peak growing season) for single-date baseline
    crop_size: int = 128
    num_classes: int = 2  # Channel 0: field extent, Channel 1: field boundary

    # Shared model capacity defaults (matched across U-Net / Attention / ConvLSTM)
    base_channels: int = 32
    dropout: float = 0.1

    # Shared training hyperparameters
    epochs: int = 30
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 8
    num_workers: int = 0  # Safe default on macOS MPS / CPU; increase on Linux GPU
    use_augmentation: bool = True

    # Shared multi-task loss (weighted BCE + Soft Dice for extent & boundary)
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    extent_loss_weight: float = 1.0
    boundary_loss_weight: float = 1.5
    extent_pos_weight: float = 1.0
    boundary_pos_weight: float = 2.5  # Calibrated to NL boundary class ratio (~30% pos -> 2.33)

    # Shared evaluation parameters
    threshold: float = 0.5
    boundary_tolerance_px: int = 2  # 2 pixels = 20 m tolerance at 10 m/px Sentinel-2
    num_vis_samples: int = 6

    # Runtime & debugging controls
    device: str = "auto"  # "auto" -> cuda > mps > cpu
    overfit_one_batch: bool = False
    dry_run: bool = False
    run_name: str = ""

    # Experiment tracking (MLflow)
    use_mlflow: bool = True
    mlflow_uri: str = "file:./mlruns"
    mlflow_experiment: str = "ELEC576-Field-Boundary-Mapping"

    # Model-specific extras (kept explicit & logged to config.json)
    extra: dict = field(default_factory=dict)

    def resolve_device(self) -> torch.device:
        if self.device != "auto":
            return torch.device(self.device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bands"] = list(self.bands)
        return d

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register identical CLI flags across all model entry-point scripts."""
    defaults = ExperimentConfig()

    parser.add_argument("--data-dir", type=str, default=defaults.data_dir,
                        help="Path to prepared subset directory containing train/val/test.")
    parser.add_argument("--output-root", type=str, default=defaults.output_root,
                        help="Root directory for checkpoints, logs, metrics, and figures.")
    parser.add_argument("--run-name", type=str, default="",
                        help="Optional custom subfolder name inside output-root.")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--crop-size", type=int, default=defaults.crop_size,
                        help="Spatial input size (128 or 256). Must match prepared dataset.")
    parser.add_argument("--single-month-idx", type=int, default=defaults.single_month_idx,
                        help="Month index 0..5 (Mar..Aug) used by single-date models.")
    parser.add_argument("--base-channels", type=int, default=defaults.base_channels,
                        help="Base feature width for matched architectures.")
    parser.add_argument("--dropout", type=float, default=defaults.dropout)

    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--patience", type=int, default=defaults.early_stopping_patience)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--no-aug", action="store_true",
                        help="Disable train-time geometric data augmentation.")

    parser.add_argument("--boundary-pos-weight", type=float, default=defaults.boundary_pos_weight)
    parser.add_argument("--boundary-tolerance-px", type=int, default=defaults.boundary_tolerance_px)
    parser.add_argument("--device", type=str, default=defaults.device,
                        choices=["auto", "cpu", "cuda", "mps"])

    parser.add_argument("--overfit-one-batch", action="store_true",
                        help="Debug mode: repeatedly train on a single batch to verify capacity.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Debug mode: run 1 forward/backward pass and exit without training.")

    parser.add_argument("--mlflow-uri", type=str, default=defaults.mlflow_uri,
                        help="MLflow tracking URI (default: local ./mlruns).")
    parser.add_argument("--mlflow-experiment", type=str, default=defaults.mlflow_experiment,
                        help="MLflow experiment name.")
    parser.add_argument("--no-mlflow", action="store_true",
                        help="Disable MLflow experiment tracking.")
    return parser


def config_from_args(args: argparse.Namespace, extra: dict | None = None) -> ExperimentConfig:
    """Build an ExperimentConfig from parsed CLI arguments."""
    return ExperimentConfig(
        seed=args.seed,
        data_dir=args.data_dir,
        output_root=args.output_root,
        crop_size=args.crop_size,
        single_month_idx=args.single_month_idx,
        base_channels=args.base_channels,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.patience,
        num_workers=args.num_workers,
        use_augmentation=not args.no_aug,
        boundary_pos_weight=args.boundary_pos_weight,
        boundary_tolerance_px=args.boundary_tolerance_px,
        device=args.device,
        overfit_one_batch=args.overfit_one_batch,
        dry_run=args.dry_run,
        run_name=args.run_name,
        use_mlflow=not args.no_mlflow,
        mlflow_uri=args.mlflow_uri,
        mlflow_experiment=args.mlflow_experiment,
        extra=extra or {},
    )
