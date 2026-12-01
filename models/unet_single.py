"""Model 1: Single-date U-Net Baseline (Owner: Tianning Hua).

Proposal Research Question:
  "How effectively can fields be delineated using a single observation?"

Input  : (B, 4, H, W)  -> 1 monthly Sentinel-2 composite (R, G, B, NIR; default June)
Output : (B, 2, H, W)  -> logits for [field extent, field boundary]

Train via the shared entry point:  python train.py --model unet_single
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.blocks import UNetBase


class SingleDateUNet(nn.Module):
    """Spatial-only U-Net operating on a single monthly composite (4 bands)."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 2,
        base_channels: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = UNetBase(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            dropout=dropout,
            attention=None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

