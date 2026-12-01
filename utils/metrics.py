"""Shared segmentation, boundary-tolerance, and computational cost metrics.

Metrics directly aligned with the proposal & slides:
  - Field interior (extent): IoU, Dice, Precision, Recall
  - Field boundary: IoU, Dice, Exact Boundary F1 (0 px), Tolerance Boundary F1
    (within +/- `tolerance_px` pixels, default 2 px = 20 m at 10 m/px Sentinel-2)
  - Computational cost: parameter count (total & trainable), training time,
    and inference latency (ms/sample)
"""

from __future__ import annotations

import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import binary_dilation


def _make_disk_structure(radius: int) -> np.ndarray:
    """Create a 2D Euclidean disk structuring element of given pixel radius."""
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (x * x + y * y) <= (radius * radius)


class SegmentationMetricsAccumulator:
    """Accumulates pixel-level confusion counts & tolerance-based boundary F1 (1px and tolerance_px)."""

    def __init__(self, threshold: float = 0.5, tolerance_px: int = 2) -> None:
        self.threshold = threshold
        self.tolerance_px = tolerance_px
        self.tolerances = sorted({1, tolerance_px}) if tolerance_px > 0 else []
        self.disks = {r: _make_disk_structure(r) for r in self.tolerances}
        self.reset()

    def reset(self) -> None:
        # Exact pixel-level counts for extent (ch 0) and boundary (ch 1)
        self.tp = np.zeros(2, dtype=np.float64)
        self.fp = np.zeros(2, dtype=np.float64)
        self.fn = np.zeros(2, dtype=np.float64)
        # Tolerance-based boundary precision/recall counts (ch 1) per radius
        self.tol_pred_matched = {r: 0.0 for r in self.tolerances}
        self.tol_pred_total = {r: 0.0 for r in self.tolerances}
        self.tol_gt_matched = {r: 0.0 for r in self.tolerances}
        self.tol_gt_total = {r: 0.0 for r in self.tolerances}

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        preds = probs >= self.threshold
        gts = (targets.detach().cpu().numpy() >= 0.5)

        for ch in (0, 1):
            p = preds[:, ch]
            g = gts[:, ch]
            self.tp[ch] += float(np.logical_and(p, g).sum())
            self.fp[ch] += float(np.logical_and(p, ~g).sum())
            self.fn[ch] += float(np.logical_and(~p, g).sum())

        # Tolerance-based Boundary F1 (computed per image in batch)
        for b in range(preds.shape[0]):
            pred_b = preds[b, 1]
            gt_b = gts[b, 1]
            pred_sum = float(pred_b.sum())
            gt_sum = float(gt_b.sum())
            for r, disk in self.disks.items():
                gt_dil = binary_dilation(gt_b, structure=disk)
                pred_dil = binary_dilation(pred_b, structure=disk)
                self.tol_pred_matched[r] += float(np.logical_and(pred_b, gt_dil).sum())
                self.tol_pred_total[r] += pred_sum
                self.tol_gt_matched[r] += float(np.logical_and(gt_b, pred_dil).sum())
                self.tol_gt_total[r] += gt_sum

    def compute(self) -> Dict[str, float]:
        eps = 1e-8
        results: Dict[str, float] = {}
        for ch, name in ((0, "extent"), (1, "boundary")):
            tp, fp, fn = self.tp[ch], self.fp[ch], self.fn[ch]
            iou = tp / (tp + fp + fn + eps)
            dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
            prec = tp / (tp + fp + eps)
            rec = tp / (tp + fn + eps)
            results[f"{name}_iou"] = float(iou)
            results[f"{name}_dice"] = float(dice)
            results[f"{name}_precision"] = float(prec)
            results[f"{name}_recall"] = float(rec)

        results["boundary_f1_exact"] = results["boundary_dice"]

        # Boundary F1 across spatial tolerances (e.g., 1px=10m and 2px=20m)
        for r in self.tolerances:
            tol_p = self.tol_pred_matched[r] / (self.tol_pred_total[r] + eps)
            tol_r = self.tol_gt_matched[r] / (self.tol_gt_total[r] + eps)
            tol_f1 = (2.0 * tol_p * tol_r) / (tol_p + tol_r + eps)
            results[f"boundary_precision_tol{r}px"] = float(tol_p)
            results[f"boundary_recall_tol{r}px"] = float(tol_r)
            results[f"boundary_f1_tol{r}px"] = float(tol_f1)

        primary_tol_key = (
            f"boundary_f1_tol{self.tolerance_px}px"
            if self.tolerance_px > 0
            else "boundary_f1_exact"
        )
        results["selection_score"] = 0.5 * (
            results["extent_iou"] + results[primary_tol_key]
        )
        return results


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


@torch.no_grad()
def measure_inference_latency(
    model: nn.Module,
    sample_input: torch.Tensor,
    device: torch.device,
    warmup: int = 5,
    iters: int = 20,
) -> float:
    """Measure average inference latency in milliseconds per sample."""
    model.eval()
    x = sample_input.to(device)
    batch_size = x.shape[0]

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    for _ in range(warmup):
        _ = model(x)
    _sync()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(x)
    _sync()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return float(elapsed_ms / (iters * batch_size))
