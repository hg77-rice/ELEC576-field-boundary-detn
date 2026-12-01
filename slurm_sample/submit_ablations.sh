#!/bin/bash
# Submit all H2 ablation runs (from repo root):
#   bash slurm_sample/submit_ablations.sh             # 4 variants x 3 seeds = 12 jobs
#   EXTRA=1 bash slurm_sample/submit_ablations.sh     # + bottleneck_only
# When all finish:  python -m ablations.aggregate --root outputs_ablation
set -euo pipefail
mkdir -p logs outputs_ablation
submit () { sbatch --job-name="h2_$1_c$2_s$3" --export=ALL,VARIANT="$1",BASE="$2",SEED="$3" slurm_sample/train_ablation.sbatch; }
for s in ${SEEDS:-0 1 2}; do
    submit multidate     32 "$s"   # channel stacking baseline
    submit convlstm      32 "$s"   # main model
    submit temporal_mean 32 "$s"   # ConvLSTM replaced by a mean over months
    submit convlstm      16 "$s"   # parameter-matched ConvLSTM (~2M params)
    if [ "${EXTRA:-0}" = "1" ]; then submit bottleneck_only 32 "$s"; fi
done
