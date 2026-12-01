"""Shared multi-task segmentation loss for field extent and boundary mapping.

Directly implements the proposal's loss design:
  "Boundary-pixel class imbalance will be addressed by investigating weighted
   binary cross-entropy combined with Dice loss."

Every architecture outputs raw logits of shape (B, 2, H, W):
  - Channel 0: field extent (interior)
  - Channel 1: field boundary
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.config import ExperimentConfig


class SoftDiceLoss(nn.Module):
    """Differentiable Soft Dice loss computed per channel over a mini-batch."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = (0, 2, 3)  # Aggregate over batch & spatial dimensions per channel
        intersection = (probs * targets).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return 1.0 - dice  # Shape: (C,)


class ExtentBoundaryLoss(nn.Module):
    """Combined weighted BCE + Soft Dice loss for extent (ch 0) and boundary (ch 1)."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        extent_loss_weight: float = 1.0,
        boundary_loss_weight: float = 1.5,
        extent_pos_weight: float = 1.0,
        boundary_pos_weight: float = 4.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.extent_loss_weight = extent_loss_weight
        self.boundary_loss_weight = boundary_loss_weight
        self.register_buffer(
            "pos_weights",
            torch.tensor([extent_pos_weight, boundary_pos_weight], dtype=torch.float32).view(1, 2, 1, 1),
        )
        self.dice = SoftDiceLoss(smooth=1.0)

    @classmethod
    def from_config(cls, cfg: ExperimentConfig) -> "ExtentBoundaryLoss":
        return cls(
            bce_weight=cfg.bce_weight,
            dice_weight=cfg.dice_weight,
            extent_loss_weight=cfg.extent_loss_weight,
            boundary_loss_weight=cfg.boundary_loss_weight,
            extent_pos_weight=cfg.extent_pos_weight,
            boundary_pos_weight=cfg.boundary_pos_weight,
        )

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # Weighted BCE per channel
        bce_map = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weights, reduction="none"
        )
        bce_per_ch = bce_map.mean(dim=(0, 2, 3))  # (2,)
        dice_per_ch = self.dice(logits, targets)  # (2,)

        extent_loss = self.bce_weight * bce_per_ch[0] + self.dice_weight * dice_per_ch[0]
        boundary_loss = self.bce_weight * bce_per_ch[1] + self.dice_weight * dice_per_ch[1]
        total = self.extent_loss_weight * extent_loss + self.boundary_loss_weight * boundary_loss

        components = {
            "loss_total": float(total.detach().item()),
            "loss_extent": float(extent_loss.detach().item()),
            "loss_boundary": float(boundary_loss.detach().item()),
        }
        return total, components
