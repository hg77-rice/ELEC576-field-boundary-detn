"""Model 2: Multi-date Stacked U-Net (Owner: Tianning Hua).

Proposal Research Question:
  "Does seasonal information improve segmentation?"

Input  : (B, 24, H, W) -> 6 monthly composites (Mar-Aug) x 4 bands stacked as channels
Output : (B, 2, H, W)  -> logits for [field extent, field boundary]

Train via the shared entry point:  python train.py --model unet_multidate
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.blocks import UNetBase


class MultiDateUNet(nn.Module):
    """Matched U-Net taking all 6 monthly composites stacked into 24 input channels."""

    def __init__(
        self,
        in_channels: int = 24,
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

