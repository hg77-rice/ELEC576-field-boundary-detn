"""Unified PyTorch Dataset & DataLoader builders for all model input modes.

Every model loads from the exact same prepared `.npz` files (`data/subset_<REGION>/{train,val,test}/`),
uses the exact same train-only normalization statistics (`normalization_stats.json`),
and applies the exact same synchronized geometric augmentations during training.

Supported `input_mode` options:
  - "single"   -> Tensor shape (4, H, W)     [Single-date U-Net]
  - "stacked"  -> Tensor shape (24, H, W)    [Multi-date U-Net, SE, CBAM, ViT]
  - "sequence" -> Tensor shape (6, 4, H, W)  [CNN-ConvLSTM + Decoder]

Target mask shape for ALL models:
  - mask       -> Tensor shape (2, H, W)     [Channel 0: extent, Channel 1: boundary]
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Literal, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from utils.config import ExperimentConfig


def _seed_worker(worker_id: int) -> None:
    """Seed NumPy in each DataLoader worker from its (generator-derived) torch seed,
    so augmentation is reproducible for any num_workers and PyTorch version."""
    np.random.seed(torch.initial_seed() % 2**32)

InputMode = Literal["single", "stacked", "sequence"]


class FieldBoundaryDataset(Dataset):
    """Consistent dataset returning normalized imagery and [extent, boundary] masks."""

    def __init__(
        self,
        data_dir: str | Path,
        split: Literal["train", "val", "test"],
        input_mode: InputMode,
        single_month_idx: int = 3,
        augment: bool = False,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.split = split
        self.input_mode = input_mode
        self.single_month_idx = single_month_idx
        self.augment = augment and (split == "train")

        split_dir = self.data_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Split directory not found: {split_dir}. Run `python -m utils.prepare_data` first."
            )
        self.files = sorted(split_dir.glob("*.npz"))
        if not self.files:
            raise RuntimeError(f"No .npz samples found in {split_dir}")

        stats_path = self.data_dir / "normalization_stats.json"
        if not stats_path.exists():
            raise FileNotFoundError(f"Missing train-only stats file: {stats_path}")
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        # Shape (1, 4, 1, 1) for broadcasting over (T=6, C=4, H, W)
        self.mean = np.asarray(stats["mean"], dtype=np.float32).reshape(1, 4, 1, 1)
        self.std = np.asarray(stats["std"], dtype=np.float32).reshape(1, 4, 1, 1)
        self.p2 = np.asarray(stats["p2"], dtype=np.float32)
        self.p98 = np.asarray(stats["p98"], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.files)

    def _apply_augmentations(
        self, image: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Synchronized dihedral (D4) flips and 90-degree rotations preserving alignment."""
        # Horizontal flip (along W)
        if np.random.rand() < 0.5:
            image = image[..., ::-1]
            mask = mask[..., ::-1]
        # Vertical flip (along H)
        if np.random.rand() < 0.5:
            image = image[..., ::-1, :]
            mask = mask[..., ::-1, :]
        # Random 90-degree rotation
        k = int(np.random.randint(0, 4))
        if k > 0:
            image = np.rot90(image, k=k, axes=(-2, -1))
            mask = np.rot90(mask, k=k, axes=(-2, -1))
        return np.ascontiguousarray(image), np.ascontiguousarray(mask)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        path = self.files[idx]
        with np.load(path) as data:
            image = data["image"].astype(np.float32)  # (6, 4, H, W)
            mask = data["mask"].astype(np.float32)    # (2, H, W)

        # Standardize using train-only per-band mean/std
        image = (image - self.mean) / np.maximum(self.std, 1e-6)

        if self.augment:
            image, mask = self._apply_augmentations(image, mask)

        # Format tensor according to architecture input mode
        if self.input_mode == "single":
            x = image[self.single_month_idx]  # (4, H, W)
        elif self.input_mode == "stacked":
            t_len, c_len, h, w = image.shape
            x = image.reshape(t_len * c_len, h, w)  # (24, H, W)
        elif self.input_mode == "sequence":
            x = image  # (6, 4, H, W)
        else:
            raise ValueError(f"Unsupported input_mode: {self.input_mode}")

        return {
            "image": torch.from_numpy(x.copy()),
            "mask": torch.from_numpy(mask.copy()),
            "sample_id": path.stem,
            # Keep peak-season RGB slice for standardized qualitative visualization
            "rgb_vis": torch.from_numpy(image[self.single_month_idx, :3].copy()),
        }


def build_dataloaders(
    cfg: ExperimentConfig,
    input_mode: InputMode,
) -> Dict[str, DataLoader]:
    """Create deterministic train, val, and test DataLoaders with shared settings."""
    train_ds = FieldBoundaryDataset(
        data_dir=cfg.data_dir,
        split="train",
        input_mode=input_mode,
        single_month_idx=cfg.single_month_idx,
        augment=cfg.use_augmentation and not cfg.overfit_one_batch,
    )
    val_ds = FieldBoundaryDataset(
        data_dir=cfg.data_dir,
        split="val",
        input_mode=input_mode,
        single_month_idx=cfg.single_month_idx,
        augment=False,
    )
    test_ds = FieldBoundaryDataset(
        data_dir=cfg.data_dir,
        split="test",
        input_mode=input_mode,
        single_month_idx=cfg.single_month_idx,
        augment=False,
    )

    gen = torch.Generator()
    gen.manual_seed(cfg.seed)

    return {
        "train": DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=not cfg.overfit_one_batch,
            num_workers=cfg.num_workers,
            drop_last=False,
            generator=gen,
            worker_init_fn=_seed_worker,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            drop_last=False,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            drop_last=False,
        ),
    }
