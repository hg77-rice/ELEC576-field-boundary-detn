"""Does the trained ConvLSTM actually use the chronological order of the months?

Evaluates a trained sequence model on the test split three ways, with no retraining:
  original  months in order Mar..Aug (what it was trained on)
  reversed  Aug..Mar
  shuffled  a random (non-identity) month permutation, averaged over --n-shuffles draws
If accuracy barely changes, the recurrence is not exploiting temporal order and behaves
like an order-free pooling. (temporal_mean runs are order-invariant by construction and
make a useful sanity check: their three rows should be identical.)

  python -m ablations.eval_month_order --run-dir outputs_ablation/convlstm_c32_s0 \
      --data-dir data/subset_NL_256 --crop-size 256 --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ablations.run_ablation import build
from utils.config import ExperimentConfig
from utils.dataset import build_dataloaders
from utils.metrics import SegmentationMetricsAccumulator

KEYS = ["extent_iou", "boundary_f1_exact", "boundary_f1_tol1px", "boundary_f1_tol2px"]


@torch.no_grad()
def evaluate(model, loader, device, cfg, order_fn) -> dict:
    acc = SegmentationMetricsAccumulator(threshold=cfg.threshold, tolerance_px=cfg.boundary_tolerance_px)
    for batch in loader:
        x = batch["image"].to(device)  # (B, T, C, H, W)
        acc.update(model(order_fn(x)), batch["mask"].to(device))
    m = acc.compute()
    return {k: round(m[k], 5) for k in KEYS if k in m}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", default=None, help="override data dir stored in config.json")
    ap.add_argument("--crop-size", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-shuffles", type=int, default=3)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    run = Path(args.run_dir)
    raw = json.loads((run / "config.json").read_text())
    raw["bands"] = tuple(raw["bands"])
    cfg = ExperimentConfig(**raw)
    cfg.device, cfg.num_workers, cfg.use_mlflow = args.device, args.num_workers, False
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if args.crop_size:
        cfg.crop_size = args.crop_size
    variant = cfg.extra.get("variant", "convlstm")
    if variant == "multidate":
        raise SystemExit("month order only applies to sequence models")

    device = cfg.resolve_device()
    model = build(variant, cfg)
    ckpt = torch.load(run / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    loader = build_dataloaders(cfg, input_mode="sequence")["test"]

    res = {"original": evaluate(model, loader, device, cfg, lambda x: x),
           "reversed": evaluate(model, loader, device, cfg, lambda x: x.flip(1))}
    shuf = []
    for k in range(args.n_shuffles):
        g = torch.Generator().manual_seed(1000 + k)
        perm = torch.randperm(cfg.num_months, generator=g)
        while torch.equal(perm, torch.arange(cfg.num_months)):
            perm = torch.randperm(cfg.num_months, generator=g)
        shuf.append(evaluate(model, loader, device, cfg, lambda x, p=perm.to(device): x[:, p]))
    res["shuffled_mean"] = {k: round(sum(s[k] for s in shuf) / len(shuf), 5) for k in shuf[0]}

    out = run / "month_order_test.json"
    out.write_text(json.dumps({"variant": variant, **res}, indent=2))
    for name, m in res.items():
        print(f"{name:14s} " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))
    print("->", out)


if __name__ == "__main__":
    main()
