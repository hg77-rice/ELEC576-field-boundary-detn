"""Shared neural network building blocks used across model implementations.

Keeping Conv, Attention (SE, CBAM), U-Net backbone, and ConvLSTM cells in one
module guarantees controlled comparisons: Single-date U-Net, Multi-date U-Net,
U-Net+SE, U-Net+CBAM, and CNN-ConvLSTM share identical convolutional block
structure, normalization, activation, and decoder widths.
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

AttentionType = Optional[Literal["se", "cbam"]]


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention (Hu et al., CVPR 2018)."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excite = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.excite(self.squeeze(x))
        return x * scale


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module: Channel + Spatial (Woo et al., ECCV 2018)."""

    def __init__(
        self, channels: int, reduction: int = 8, spatial_kernel: int = 7
    ) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        # Channel attention branch (shared MLP over avg-pool & max-pool descriptors)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        # Spatial attention branch (conv over channel-wise avg & max maps)
        pad = spatial_kernel // 2
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=pad, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Channel attention
        avg_pool = F.adaptive_avg_pool2d(x, 1)
        max_pool = F.adaptive_max_pool2d(x, 1)
        ch_att = torch.sigmoid(self.mlp(avg_pool) + self.mlp(max_pool))
        x = x * ch_att

        # 2. Spatial attention
        avg_map = x.mean(dim=1, keepdim=True)
        max_map, _ = x.max(dim=1, keepdim=True)
        sp_att = torch.sigmoid(self.spatial_conv(torch.cat([avg_map, max_map], dim=1)))
        return x * sp_att


def make_attention(attention: AttentionType, channels: int, reduction: int = 8) -> nn.Module:
    if attention is None:
        return nn.Identity()
    if attention == "se":
        return SEBlock(channels, reduction=reduction)
    if attention == "cbam":
        return CBAMBlock(channels, reduction=reduction)
    raise ValueError(f"Unknown attention module: {attention}")


class DoubleConv(nn.Module):
    """(Conv3x3 -> BN -> ReLU) x 2 with optional dropout and attention."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dropout: float = 0.0,
        attention: AttentionType = None,
        reduction: int = 8,
    ) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)
        self.att = make_attention(attention, out_ch, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.att(self.block(x))


class DownBlock(nn.Module):
    """Spatial downsampling by 2x followed by DoubleConv."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dropout: float = 0.0,
        attention: AttentionType = None,
        reduction: int = 8,
    ) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch, dropout=dropout, attention=attention, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class UpBlock(nn.Module):
    """Bilinear 2x upsampling + skip concatenation + DoubleConv."""

    def __init__(
        self,
        in_ch: int,
        skip_ch: int,
        out_ch: int,
        dropout: float = 0.0,
        attention: AttentionType = None,
        reduction: int = 8,
    ) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DoubleConv(
            in_ch + skip_ch, out_ch, dropout=dropout, attention=attention, reduction=reduction
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad if odd dimensions ever occur
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class UNetBase(nn.Module):
    """4-level matched U-Net encoder-decoder with optional SE or CBAM attention.

    Spatial progression for 128x128 input:
      enc1: (B, c,   128, 128)
      enc2: (B, 2c,   64,  64)
      enc3: (B, 4c,   32,  32)
      bot : (B, 8c,   16,  16)
      dec3: (B, 4c,   32,  32)
      dec2: (B, 2c,   64,  64)
      dec1: (B, c,   128, 128)
      head: (B, 2,   128, 128)  -> [extent_logit, boundary_logit]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 2,
        base_channels: int = 32,
        dropout: float = 0.1,
        attention: AttentionType = None,
        reduction: int = 8,
    ) -> None:
        super().__init__()
        c = base_channels
        self.enc1 = DoubleConv(in_channels, c, dropout=0.0, attention=attention, reduction=reduction)
        self.enc2 = DownBlock(c, c * 2, dropout=dropout * 0.5, attention=attention, reduction=reduction)
        self.enc3 = DownBlock(c * 2, c * 4, dropout=dropout, attention=attention, reduction=reduction)
        self.bottleneck = DownBlock(c * 4, c * 8, dropout=dropout, attention=attention, reduction=reduction)

        self.dec3 = UpBlock(c * 8, c * 4, c * 4, dropout=dropout, attention=attention, reduction=reduction)
        self.dec2 = UpBlock(c * 4, c * 2, c * 2, dropout=dropout * 0.5, attention=attention, reduction=reduction)
        self.dec1 = UpBlock(c * 2, c, c, dropout=0.0, attention=attention, reduction=reduction)
        self.head = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        b = self.bottleneck(s3)
        d3 = self.dec3(b, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        return self.head(d1)


class ConvLSTMCell(nn.Module):
    """2D Convolutional LSTM cell (Shi et al., NeurIPS 2015)."""

    def __init__(self, in_ch: int, hidden_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.hidden_ch = hidden_ch
        pad = kernel_size // 2
        self.gates = nn.Conv2d(
            in_ch + hidden_ch, 4 * hidden_ch, kernel_size=kernel_size, padding=pad, bias=True
        )

    def init_state(
        self, batch_size: int, height: int, width: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros(batch_size, self.hidden_ch, height, width, device=device, dtype=dtype)
        c = torch.zeros(batch_size, self.hidden_ch, height, width, device=device, dtype=dtype)
        return h, c

    def forward(
        self, x: torch.Tensor, state: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_prev, c_prev = state
        combined = torch.cat([x, h_prev], dim=1)
        i, f, o, g = torch.chunk(self.gates(combined), 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f + 1.0)  # Slight forget-gate bias aids temporal memory
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next
