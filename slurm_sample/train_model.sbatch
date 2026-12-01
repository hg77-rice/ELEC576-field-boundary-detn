#!/bin/bash
# Train + evaluate one model on one GPU.
# Usage (from repo root):  MODEL=unet_se sbatch slurm_sample/train_model.sbatch
#   MODEL: unet_single | unet_multidate | unet_se | unet_cbam | cnn_convlstm | vit_seg
#   Overrides: DATA_DIR OUTPUT_ROOT CROP EPOCHS PATIENCE BATCH_SIZE LR SEED PY
#SBATCH --job-name=train_model
##SBATCH --account=<your-account>
##SBATCH --partition=<gpu-partition>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg MLFLOW_ALLOW_FILE_STORE=true

PY="${PY:-python}"
MODEL="${MODEL:?set MODEL, e.g. MODEL=unet_se}"
mkdir -p logs

"$PY" train.py --model "$MODEL" \
    --data-dir "${DATA_DIR:-data/subset_NL_256}" \
    --output-root "${OUTPUT_ROOT:-outputs}" \
    --crop-size "${CROP:-256}" \
    --epochs "${EPOCHS:-50}" --patience "${PATIENCE:-10}" \
    --batch-size "${BATCH_SIZE:-16}" --lr "${LR:-0.001}" --seed "${SEED:-42}" \
    --num-workers "${SLURM_CPUS_PER_TASK:-4}" --device cuda \
    --mlflow-uri "file:./mlruns" --mlflow-experiment "${MLFLOW_EXP:-field-boundary}"
