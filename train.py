"""Single training/evaluation entry point for all six field-boundary models.

Usage (from the Project/ root):
  python train.py --model unet_single --dry-run
  python train.py --model unet_se --epochs 30 --batch-size 16 --reduction 8
  python train.py --model cnn_convlstm --bottleneck-only
  python train.py --model vit_seg --patch-size 8 --embed-dim 192 --depth 6 --num-heads 6

Model-specific flags are ignored by models that don't use them. Each model's
`cfg.extra` holds exactly the keys it used before this entry point existed, so
config.json files and checkpoints from earlier runs stay compatible.
"""

from __future__ import annotations

import argparse

import torch.nn as nn

from models import MODELS
from utils.config import ExperimentConfig, add_common_args, config_from_args
from utils.engine import run_experiment, seed_everything


def build_model(name: str, cfg: ExperimentConfig) -> nn.Module:
    """Instantiate model `name` from an ExperimentConfig (also used to reload checkpoints).

    Seeds all RNGs with `cfg.seed` first, so weight initialization is reproducible
    for every caller (train.py, run_all.py, ablations, notebooks).
    """
    seed_everything(cfg.seed)
    spec = MODELS[name]
    n_bands = len(cfg.bands)
    in_channels = n_bands if spec.input_mode in ("single", "sequence") else cfg.num_months * n_bands
    kw = dict(
        in_channels=in_channels,
        out_channels=cfg.num_classes,
        base_channels=cfg.base_channels,
        dropout=cfg.dropout,
    )
    if name in ("unet_se", "unet_cbam"):
        kw["reduction"] = int(cfg.extra.get("reduction", 8))
    elif name == "cnn_convlstm":
        kw["multiscale_lstm"] = bool(cfg.extra.get("multiscale_lstm", True))
    elif name == "vit_seg":
        kw.update(
            img_size=cfg.crop_size,
            patch_size=int(cfg.extra.get("patch_size", 8)),
            embed_dim=int(cfg.extra.get("embed_dim", 192)),
            depth=int(cfg.extra.get("depth", 6)),
            num_heads=int(cfg.extra.get("num_heads", 6)),
        )
    return spec.cls(**kw)


def model_extras(name: str, args: argparse.Namespace) -> dict:
    """Model-specific config entries, matching what each model logged previously."""
    if name in ("unet_se", "unet_cbam"):
        return {"reduction": args.reduction}
    if name == "cnn_convlstm":
        return {"multiscale_lstm": not args.bottleneck_only}
    if name == "vit_seg":
        return {
            "patch_size": args.patch_size,
            "embed_dim": args.embed_dim,
            "depth": args.depth,
            "num_heads": args.num_heads,
        }
    return {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/evaluate a field-boundary segmentation model.")
    parser.add_argument("--model", required=True, choices=list(MODELS))
    add_common_args(parser)

    g = parser.add_argument_group("model-specific")
    g.add_argument("--reduction", type=int, default=8,
                   help="[unet_se, unet_cbam] Channel reduction ratio inside SE/CBAM blocks.")
    g.add_argument("--bottleneck-only", action="store_true",
                   help="[cnn_convlstm] Apply ConvLSTM only at bottleneck (mean-pool skip maps).")
    g.add_argument("--patch-size", type=int, default=8, help="[vit_seg]")
    g.add_argument("--embed-dim", type=int, default=192, help="[vit_seg]")
    g.add_argument("--depth", type=int, default=6, help="[vit_seg]")
    g.add_argument("--num-heads", type=int, default=6, help="[vit_seg]")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = config_from_args(args, extra=model_extras(args.model, args))
    model = build_model(args.model, cfg)
    run_experiment(
        model=model, cfg=cfg, model_name=args.model, input_mode=MODELS[args.model].input_mode
    )


if __name__ == "__main__":
    main()
