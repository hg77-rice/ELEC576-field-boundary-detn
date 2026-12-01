"""Model 3: Multi-date U-Net with SE Attention (Owner: Mehul Goel).

Proposal Research Question:
  "Does feature reweighting improve segmentation?" (Squeeze-and-Excitation, Hu et al. 2018)

Input  : (B, 24, H, W) -> 6 monthly composites x 4 bands stacked as channels
Output : (B, 2, H, W)  -> logits for [field extent, field boundary]

Train via the shared entry point:  python train.py --model unet_se
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.blocks import UNetBase


class MultiDateUNetSE(nn.Module):
    """Matched Multi-date U-Net enhanced with Squeeze-and-Excitation channel attention."""

    def __init__(
        self,
        in_channels: int = 24,
        out_channels: int = 2,
        base_channels: int = 32,
        dropout: float = 0.1,
        reduction: int = 8,
    ) -> None:
        super().__init__()
        self.net = UNetBase(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            dropout=dropout,
            attention="se",
            reduction=reduction,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

