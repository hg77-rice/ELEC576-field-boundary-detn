"""H2 ablations for the CNN-ConvLSTM model (Yulia Zhou).

Runs one (variant, base_channels, seed) training job through the team's shared engine
(utils.engine.run_experiment), so data, loss, optimizer, early stopping and metrics are
identical to the main runs. Nothing in models/ or utils/ is modified.

Variants
  multidate        stacked 24-channel U-Net (Tianning's model; baseline for H2)
  convlstm         shared per-month encoder + ConvLSTM at all 4 scales (main model)
  bottleneck_only  ConvLSTM only at the bottleneck, months averaged on skip connections
  temporal_mean    same per-month encoder/decoder, months averaged at ALL scales, no ConvLSTM
                   -> convlstm vs temporal_mean isolates the effect of recurrence itself
Use --base-channels 16 with convlstm to get a parameter-matched model (~2M params).

Differences from the original entry points:
  * the seed is set BEFORE the model is built, so --seed also controls weight init
    (train.py builds the model before run_experiment() seeds the RNGs);
  * after training, per-chip test metrics are written to per_chip_test.csv for paired tests.

Run from the Project/ root:
  python -m ablations.run_ablation --variant temporal_mean --seed 0 \
      --data-dir data/subset_NL_256 --crop-size 256 --epochs 50 --patience 10 --device cuda
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
import torch.nn as nn

from models.cnn_convlstm import CNNConvLSTMSeg
from utils.config import add_common_args, config_from_args
from utils.dataset import build_dataloaders
from utils.engine import run_experiment, seed_everything
from utils.metrics import SegmentationMetricsAccumulator
from train import build_model

VARIANTS = {
    # name: input_mode
    "multidate": "stacked",
    "convlstm": "sequence",
    "bottleneck_only": "sequence",
    "temporal_mean": "sequence",
}


class TemporalMeanSeg(CNNConvLSTMSeg):
    """CNN-ConvLSTM architecture with every ConvLSTM replaced by a mean over months."""

    def __init__(self, **kw) -> None:
        super().__init__(multiscale_lstm=False, **kw)
        del self.lstm_bot  # no recurrent parameters at all

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t_len, c_in, h, w = x.shape
        s1 = self.enc1(x.reshape(b * t_len, c_in, h, w))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        bot = self.bottleneck(s3)
        mean_t = lambda f: f.reshape(b, t_len, *f.shape[1:]).mean(dim=1)  # noqa: E731
        d3 = self.dec3(mean_t(bot), mean_t(s3))
        d2 = self.dec2(d3, mean_t(s2))
        d1 = self.dec1(d2, mean_t(s1))
        return self.head(d1)


def build(variant: str, cfg) -> nn.Module:
    if variant == "multidate":
        return build_model("unet_multidate", cfg)
    kw = dict(in_channels=len(cfg.bands), out_channels=cfg.num_classes,
              base_channels=cfg.base_channels, dropout=cfg.dropout)
    if variant == "convlstm":
        return CNNConvLSTMSeg(multiscale_lstm=True, **kw)
    if variant == "bottleneck_only":
        return CNNConvLSTMSeg(multiscale_lstm=False, **kw)
    if variant == "temporal_mean":
        return TemporalMeanSeg(**kw)
    raise ValueError(variant)


@torch.no_grad()
def write_per_chip(model: nn.Module, cfg, input_mode: str, out_dir: Path) -> None:
    """Per-chip test metrics of the best checkpoint (same metric code as the engine)."""
    device = cfg.resolve_device()
    ckpt = torch.load(out_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    loader = build_dataloaders(cfg, input_mode=input_mode)["test"]
    keys = ["extent_iou", "extent_dice", "boundary_f1_exact", "boundary_f1_tol1px",
            f"boundary_f1_tol{cfg.boundary_tolerance_px}px"]
    keys = list(dict.fromkeys(keys))
    rows = []
    for batch in loader:
        logits = model(batch["image"].to(device))
        y = batch["mask"].to(device)
        for i, sid in enumerate(batch["sample_id"]):
            acc = SegmentationMetricsAccumulator(threshold=cfg.threshold,
                                                 tolerance_px=cfg.boundary_tolerance_px)
            acc.update(logits[i:i + 1], y[i:i + 1])
            m = acc.compute()
            rows.append({"sample_id": sid, **{k: round(m[k], 6) for k in keys}})
    with (out_dir / "per_chip_test.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", *keys])
        w.writeheader()
        w.writerows(rows)
    print(f"[per-chip] wrote {len(rows)} rows -> {out_dir / 'per_chip_test.csv'}")


def main() -> None:
    p = argparse.ArgumentParser(description="H2 ablations (ConvLSTM vs channel stacking).")
    add_common_args(p)
    p.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    p.set_defaults(output_root="outputs_ablation")
    args = p.parse_args()
    if not args.run_name:
        args.run_name = f"{args.variant}_c{args.base_channels}_s{args.seed}"

    cfg = config_from_args(args, extra={"variant": args.variant,
                                        "multiscale_lstm": args.variant == "convlstm"})
    input_mode = VARIANTS[args.variant]

    seed_everything(cfg.seed)  # seed weight init too
    model = build(args.variant, cfg)
    run_experiment(model=model, cfg=cfg, model_name=args.variant, input_mode=input_mode)

    if not (cfg.dry_run or cfg.overfit_one_batch):
        write_per_chip(model, cfg, input_mode, Path(cfg.output_root) / cfg.run_name)


if __name__ == "__main__":
    main()
