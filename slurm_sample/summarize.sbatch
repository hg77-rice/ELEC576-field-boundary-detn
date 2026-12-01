#!/bin/bash
# Build the cross-model comparison table + figures from finished runs.
# Usage (from repo root):  sbatch slurm_sample/summarize.sbatch
#SBATCH --job-name=summarize
##SBATCH --account=<your-account>
##SBATCH --partition=<gpu-partition>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg MLFLOW_ALLOW_FILE_STORE=true

PY="${PY:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
"$PY" -m utils.compare_results --output-root "$OUTPUT_ROOT"
"$PY" -m utils.poster_report_artifacts --data-dir "${DATA_DIR:-data/subset_NL_256}" \
    --output-root "$OUTPUT_ROOT" --device cuda \
    --mlflow-uri "file:./mlruns" --mlflow-experiment "${MLFLOW_EXP:-field-boundary}"
