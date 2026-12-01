# Agricultural Field Boundary Mapping

Six segmentation models for field **extent** and **boundary** mapping from multi-temporal
Sentinel-2 imagery ([AI4Boundaries](https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/DRLL/AI4BOUNDARIES/), JRC),
all trained with one shared data pipeline, loss and evaluation.

| Model | Input | Key idea |
|---|---|---|
| `unet_single` | 1 month (4 bands) | single-date baseline |
| `unet_multidate` | 6 months stacked (24 ch) | seasonal information |
| `unet_se` / `unet_cbam` | 6 months stacked | + SE / CBAM attention |
| `cnn_convlstm` | 6 months as a sequence | shared encoder + ConvLSTM over time |
| `vit_seg` | 6 months stacked | ViT encoder + conv decoder |

## Install

```bash
pip install -r requirements.txt
```

## 1. Prepare data

Downloads the region's chips, splits them geographically (train/val/test), crops, and writes
`.npz` files plus train-only normalization stats (default output: `data/subset_<REGION>/`).

```bash
# Full Netherlands subset, 256x256 crops (--max-* 0 = all chips)
python -m utils.prepare_data --region NL --crop-size 256 \
    --max-train 0 --max-val 0 --max-test 0 --cleanup-raw --out-dir data/subset_NL_256
python -m utils.verify_dataset --data-dir data/subset_NL_256   # split/leakage checks

# Small pilot subset
python -m utils.prepare_data --region NL --max-train 24 --max-val 6 --max-test 6 --crop-size 128

# No download: synthetic data to smoke-test the pipeline
python -m utils.prepare_data --synthetic --crop-size 128 --out-dir data/subset_synth
```

Regions: `AT ES FR LU NL SE SI`. The split index lives in `data/metadata/`.

## 2. Train and evaluate

```bash
python train.py --model unet_se --data-dir data/subset_NL_256 --crop-size 256 --epochs 50
python train.py --model cnn_convlstm --dry-run          # one forward/backward pass, no training
python run_all.py --data-dir data/subset_NL_256 --epochs 50   # all 6 models + comparison table
```

Each run writes `best_model.pt`, `history.json`, `test_metrics.json` and figures to
`outputs/<model>/`, and logs to MLflow (`./mlruns`; disable with `--no-mlflow`).
`python train.py --help` lists all options.

## 3. On a SLURM cluster

`slurm_sample/` has generic job scripts. Set `--account`/`--partition` in the `#SBATCH` lines
and point `PY` at your environment's Python.

```bash
bash slurm_sample/submit_all.sh                 # prep -> 6 parallel GPU jobs -> summary
MODEL=vit_seg sbatch slurm_sample/train_model.sbatch
PY=~/envs/fb/bin/python sbatch slurm_sample/prep_data.sbatch
```

## Use the models in your own code

`models/` depends only on PyTorch.

```python
from models import MODELS, MultiDateUNetCBAM

net = MultiDateUNetCBAM(in_channels=24)        # (B, 24, H, W) -> (B, 2, H, W) logits
cls, input_mode = MODELS["cnn_convlstm"]       # input_mode: single | stacked | sequence
```

Reusable blocks (`SEBlock`, `CBAMBlock`, `UNetBase`, `ConvLSTMCell`) are in `models/blocks.py`.

## Layout

```
models/        architectures (pure PyTorch) + MODELS registry
utils/         data prep, dataset, losses, metrics, training engine, result aggregation
train.py       single training/evaluation entry point
run_all.py     train all models sequentially, then aggregate
ablations/     ConvLSTM vs. channel-stacking study (see ablations/README_H2.md)
slurm_sample/  generic SLURM job scripts
```
