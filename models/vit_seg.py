"""Model 6: ViT-based Segmentation (Owner: Hillson Ghimire).

Proposal Research Question:
  "Does a different approach to spatial context improve performance?"

Design:
  - Vision Transformer encoder processing 24-channel multi-date imagery via
    learnable 2D patch projection + 2D learnable positional embeddings +
    Transformer encoder layers (Pre-LN Multi-Head Self-Attention + MLP).
  - Reshapes the final-layer (LayerNorm-ed) transformer tokens back into a 2D
    spatial grid at H/8 resolution and decodes to full resolution via a
    progressive upsampling segmentation decoder fused with a lightweight
    full-resolution convolutional stem skip (crucial for crisp 1-2 px field
    boundaries).
  - Compact ViT trained from scratch (no pretrained weights), sized for a fair
    parameter-budget comparison with the U-Net variants.

Input  : (B, 24, H, W) -> 6 monthly composites x 4 bands stacked as channels
Output : (B, 2, H, W)  -> logits for [field extent, field boundary]

Train via the shared entry point:  python train.py --model vit_seg
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import DoubleConv, UpBlock


class TransformerBlock(nn.Module):
    """Pre-Norm Vision Transformer encoder block (MHSA + GELU MLP)."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class ViTSegmentation(nn.Module):
    """Compact ViT encoder + progressive segmentation decoder for 128x128 or 256x256 inputs."""

    def __init__(
        self,
        in_channels: int = 24,
        out_channels: int = 2,
        img_size: int = 128,
        patch_size: int = 8,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        base_channels: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size={img_size} must be divisible by patch_size={patch_size}")

        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.embed_dim = embed_dim

        # Patch embedding: (B, 24, H, W) -> (B, embed_dim, H/p, W/p)
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        num_patches = self.grid_size * self.grid_size
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, mlp_ratio=4.0, dropout=dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

        # Minimal single-conv shallow stem (for crisp 1-2 px edge recovery without a CNN encoder)
        c = base_channels
        self.shallow_stem = nn.Sequential(
            nn.Conv2d(in_channels, c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )

        # Progressive segmentation decoder driven by ViT global token features (H/8 -> H/4 -> H/2 -> H)
        self.proj_tokens = nn.Sequential(
            nn.Conv2d(embed_dim, c * 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(c * 4),
            nn.ReLU(inplace=True),
        )
        self.up_quarter = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            DoubleConv(c * 4, c * 4, dropout=dropout),
        )
        self.up_half = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            DoubleConv(c * 4, c * 2, dropout=dropout * 0.5),
        )
        self.dec_full = UpBlock(c * 2, c, c, dropout=0.0)
        self.head = nn.Conv2d(c, out_channels, kernel_size=1)

    def _interpolate_pos_embed(self, gh: int, gw: int) -> torch.Tensor:
        if gh == self.grid_size and gw == self.grid_size:
            return self.pos_embed
        pe = self.pos_embed.reshape(1, self.grid_size, self.grid_size, self.embed_dim).permute(0, 3, 1, 2)
        pe = F.interpolate(pe, size=(gh, gw), mode="bilinear", align_corners=False)
        return pe.permute(0, 2, 3, 1).reshape(1, gh * gw, self.embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.shallow_stem(x)  # (B, c, H, W)

        # Global self-attention over patch tokens
        feat = self.patch_embed(x)  # (B, D, H/8, W/8)
        b, d, gh, gw = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # (B, N, D)
        tokens = self.pos_drop(tokens + self._interpolate_pos_embed(gh, gw))
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)
        grid = tokens.transpose(1, 2).reshape(b, d, gh, gw)  # (B, D, H/8, W/8)

        # Progressive segmentation decoder
        z = self.proj_tokens(grid)
        d3 = self.up_quarter(z)     # (B, 4c, H/4, W/4)
        d2 = self.up_half(d3)       # (B, 2c, H/2, W/2)
        d1 = self.dec_full(d2, s1)  # (B, c,  H,   W)
        return self.head(d1)

