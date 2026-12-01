#!/bin/bash
# Download + preprocess AI4Boundaries for one region, then verify the splits.
# Usage (from repo root):  sbatch slurm_sample/prep_data.sbatch
#   Overrides: REGION=NL CROP=256 DATA_DIR=data/subset_NL_256 PY=python sbatch ...
# Edit the #SBATCH lines below for your cluster (account/partition are site-specific).
#SBATCH --job-name=prep_data
##SBATCH --account=<your-account>
##SBATCH --partition=<cpu-partition>
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg

PY="${PY:-python}"
REGION="${REGION:-NL}"
CROP="${CROP:-256}"
DATA_DIR="${DATA_DIR:-data/subset_${REGION}_${CROP}}"
mkdir -p logs

# --max-* 0 = use every chip of the region
"$PY" -m utils.prepare_data --region "$REGION" --crop-size "$CROP" \
    --max-train 0 --max-val 0 --max-test 0 \
    --workers "${SLURM_CPUS_PER_TASK:-8}" \
    --raw-root data/raw_tmp --cleanup-raw --out-dir "$DATA_DIR"
rm -rf data/raw_tmp

"$PY" -m utils.verify_dataset --data-dir "$DATA_DIR"
du -sh "$DATA_DIR"
