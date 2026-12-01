#!/bin/bash
# One H2 ablation run (see ablations/README_H2.md). Submitted by submit_ablations.sh.
# Usage (from repo root):  VARIANT=convlstm SEED=0 sbatch slurm_sample/train_ablation.sbatch
#SBATCH --job-name=ablation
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
VARIANT="${VARIANT:?set VARIANT}"; SEED="${SEED:?set SEED}"; BASE="${BASE:-32}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs_ablation}"
mkdir -p logs

"$PY" -m ablations.run_ablation --variant "$VARIANT" --base-channels "$BASE" --seed "$SEED" \
    --data-dir "${DATA_DIR:-data/subset_NL_256}" --output-root "$OUTPUT_ROOT" --crop-size 256 \
    --epochs 50 --patience 10 --batch-size 16 --lr 0.001 \
    --num-workers "${SLURM_CPUS_PER_TASK:-4}" --device cuda \
    --mlflow-uri "file:./mlruns" --mlflow-experiment "${MLFLOW_EXP:-field-boundary-ablation}"

# Month-order test for sequence models (no training)
if [ "$VARIANT" != "multidate" ]; then
    "$PY" -m ablations.eval_month_order --run-dir "$OUTPUT_ROOT/${VARIANT}_c${BASE}_s${SEED}" --device cuda
fi
