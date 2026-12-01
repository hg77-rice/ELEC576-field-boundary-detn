"""Model architectures for ELEC-576 Agricultural Field Boundary Mapping.

Pure PyTorch: this package depends only on `torch` (no training, data or CLI code).
Training/evaluation lives in the top-level `train.py` (`python train.py --model <name>`).

`MODELS` maps each model name to its class and the input layout it expects:
  single   : (B, 4, H, W)      one monthly composite
  stacked  : (B, 24, H, W)     6 months x 4 bands stacked as channels
  sequence : (B, 6, 4, H, W)   6 months kept as a time axis
"""

from __future__ import annotations

from typing import Dict, NamedTuple, Type

import torch.nn as nn

from models.cnn_convlstm import CNNConvLSTMSeg
from models.unet_cbam import MultiDateUNetCBAM
from models.unet_multidate import MultiDateUNet
from models.unet_se import MultiDateUNetSE
from models.unet_single import SingleDateUNet
from models.vit_seg import ViTSegmentation


class ModelSpec(NamedTuple):
    cls: Type[nn.Module]
    input_mode: str  # "single" | "stacked" | "sequence"


MODELS: Dict[str, ModelSpec] = {
    "unet_single": ModelSpec(SingleDateUNet, "single"),
    "unet_multidate": ModelSpec(MultiDateUNet, "stacked"),
    "unet_se": ModelSpec(MultiDateUNetSE, "stacked"),
    "unet_cbam": ModelSpec(MultiDateUNetCBAM, "stacked"),
    "cnn_convlstm": ModelSpec(CNNConvLSTMSeg, "sequence"),
    "vit_seg": ModelSpec(ViTSegmentation, "stacked"),
}

__all__ = [
    "MODELS",
    "ModelSpec",
    "SingleDateUNet",
    "MultiDateUNet",
    "MultiDateUNetSE",
    "MultiDateUNetCBAM",
    "CNNConvLSTMSeg",
    "ViTSegmentation",
]
