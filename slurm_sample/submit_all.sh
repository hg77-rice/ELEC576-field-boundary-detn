#!/bin/bash
# Full pipeline as a SLURM dependency chain:
#   prep data -> train all 6 models in parallel -> summarize
# Usage (from repo root):  bash slurm_sample/submit_all.sh
#   SKIP_PREP=1 bash slurm_sample/submit_all.sh    # data already prepared
# Shared settings are exported to every job; override any of them on the command line.
set -euo pipefail
mkdir -p logs
export PY="${PY:-python}" DATA_DIR="${DATA_DIR:-data/subset_NL_256}" OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
export EPOCHS="${EPOCHS:-50}" PATIENCE="${PATIENCE:-10}" BATCH_SIZE="${BATCH_SIZE:-16}" SEED="${SEED:-42}"

DEP=""
if [ "${SKIP_PREP:-0}" != "1" ]; then
    PREP=$(sbatch --parsable --export=ALL slurm_sample/prep_data.sbatch)
    echo "prep: $PREP"; DEP="--dependency=afterok:$PREP"
fi

JIDS=()
for m in unet_single unet_multidate unet_se unet_cbam cnn_convlstm vit_seg; do
    jid=$(sbatch --parsable $DEP --job-name="train_$m" --export="ALL,MODEL=$m" slurm_sample/train_model.sbatch)
    echo "train_$m: $jid"; JIDS+=("$jid")
done

SUM=$(sbatch --parsable --dependency="afterok:$(IFS=:; echo "${JIDS[*]}")" --export=ALL slurm_sample/summarize.sbatch)
echo "summarize: $SUM"
