"""Model 5: CNN-ConvLSTM + Decoder (Owner: Yulia Zhou).

Proposal Research Question:
  "Does explicit temporal modeling improve performance over channel stacking?"

Design (from proposal & slides):
  1. Shared 2D CNN encoder applied independently to each monthly image (t = 0..5).
  2. ConvLSTM (Shi et al., 2015) processes the temporal sequence of spatial
     feature maps across the 6 monthly composites.
  3. Matched U-Net-style decoder reconstructs full-resolution field extent and
     field boundary logits.

Input  : (B, 6, 4, H, W) -> 6 monthly Sentinel-2 composites in chronological order
Output : (B, 2, H, W)    -> logits for [field extent, field boundary]

Train via the shared entry point:  python train.py --model cnn_convlstm
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.blocks import ConvLSTMCell, DoubleConv, DownBlock, UpBlock


class CNNConvLSTMSeg(nn.Module):
    """Shared per-month CNN encoder -> ConvLSTM temporal fusion -> U-Net decoder."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 2,
        base_channels: int = 32,
        dropout: float = 0.1,
        multiscale_lstm: bool = True,
    ) -> None:
        super().__init__()
        c = base_channels
        self.multiscale_lstm = multiscale_lstm

        # Shared 2D CNN encoder applied to every month t in {0..T-1}
        self.enc1 = DoubleConv(in_channels, c, dropout=0.0)
        self.enc2 = DownBlock(c, c * 2, dropout=dropout * 0.5)
        self.enc3 = DownBlock(c * 2, c * 4, dropout=dropout)
        self.bottleneck = DownBlock(c * 4, c * 8, dropout=dropout)

        # Temporal ConvLSTM cells on spatial feature maps
        self.lstm_bot = ConvLSTMCell(c * 8, c * 8, kernel_size=3)
        if multiscale_lstm:
            self.lstm_s3 = ConvLSTMCell(c * 4, c * 4, kernel_size=3)
            self.lstm_s2 = ConvLSTMCell(c * 2, c * 2, kernel_size=3)
            self.lstm_s1 = ConvLSTMCell(c, c, kernel_size=3)

        # Matched U-Net decoder
        self.dec3 = UpBlock(c * 8, c * 4, c * 4, dropout=dropout)
        self.dec2 = UpBlock(c * 4, c * 2, c * 2, dropout=dropout * 0.5)
        self.dec1 = UpBlock(c * 2, c, c, dropout=0.0)
        self.head = nn.Conv2d(c, out_channels, kernel_size=1)

    def _run_convlstm(self, cell: ConvLSTMCell, seq_feat: torch.Tensor) -> torch.Tensor:
        """Run a ConvLSTMCell over (B, T, C, H, W) and return final hidden state (B, C, H, W)."""
        b, t_len, _, h, w = seq_feat.shape
        state = cell.init_state(b, h, w, device=seq_feat.device, dtype=seq_feat.dtype)
        for t in range(t_len):
            state = cell(seq_feat[:, t], state)
        return state[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, 4, H, W)
        b, t_len, c_in, h, w = x.shape
        x_flat = x.reshape(b * t_len, c_in, h, w)

        # Shared spatial encoding per month
        s1 = self.enc1(x_flat).reshape(b, t_len, -1, h, w)
        s2 = self.enc2(s1.reshape(b * t_len, -1, h, w)).reshape(b, t_len, -1, h // 2, w // 2)
        s3 = self.enc3(s2.reshape(b * t_len, -1, h // 2, w // 2)).reshape(
            b, t_len, -1, h // 4, w // 4
        )
        bot = self.bottleneck(s3.reshape(b * t_len, -1, h // 4, w // 4)).reshape(
            b, t_len, -1, h // 8, w // 8
        )

        # Explicit temporal recurrence via ConvLSTM
        bot_t = self._run_convlstm(self.lstm_bot, bot)
        if self.multiscale_lstm:
            s3_t = self._run_convlstm(self.lstm_s3, s3)
            s2_t = self._run_convlstm(self.lstm_s2, s2)
            s1_t = self._run_convlstm(self.lstm_s1, s1)
        else:
            # Temporal mean pooling on skip connections when testing bottleneck-only ConvLSTM
            s3_t = s3.mean(dim=1)
            s2_t = s2.mean(dim=1)
            s1_t = s1.mean(dim=1)

        # Decode temporally fused representations
        d3 = self.dec3(bot_t, s3_t)
        d2 = self.dec2(d3, s2_t)
        d1 = self.dec1(d2, s1_t)
        return self.head(d1)

