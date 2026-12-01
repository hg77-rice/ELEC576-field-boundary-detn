# H2 ablations: where does the CNN–ConvLSTM gain come from?

Owner: Yulia Zhou. These scripts plug into the shared `utils/` and `models/` code without
modifying any shared file. They use the same data, loss, optimizer, early stopping and
metrics as the main runs (`utils.engine.run_experiment`).

## Question

In the main results, the CNN–ConvLSTM beats the stacked multi-date U-Net. However, it differs
from that U-Net in two ways: (1) each month is encoded separately by a shared CNN, and
(2) months are fused by ConvLSTM recurrence. It also has 4.2x more parameters. These
ablations separate those factors.

## Variants (`ablations/run_ablation.py --variant ...`)

| Variant | Params | Purpose |
|---|---|---|
| `multidate` (base 32) | 1.95M | Baseline: 6 months stacked into 24 channels |
| `convlstm` (base 32) | 8.22M | Main model: per-month encoder + ConvLSTM at all 4 scales |
| `temporal_mean` (base 32) | 1.95M | Same per-month encoder/decoder, every ConvLSTM replaced by a mean over months |
| `convlstm --base-channels 16` | 2.06M | Parameter-matched ConvLSTM |
| `bottleneck_only` (base 32) | — | ConvLSTM only at the bottleneck (optional) |

After each sequence model is trained, `ablations/eval_month_order.py` re-evaluates it on the
test split with the months reversed and shuffled (no retraining). This checks whether the
model actually uses chronological order.

Two differences from the original entry points:
- The seed is set **before** the model is built, so `--seed` also controls weight
  initialization. (`models/*.py` build the model before `run_experiment()` seeds the RNGs.)
- Each run also writes `per_chip_test.csv` for paired tests.

## Files

| File | Purpose |
|---|---|
| `run_ablation.py` | Train/evaluate one (variant, base width, seed) run through the shared engine |
| `eval_month_order.py` | Month-order test (original / reversed / shuffled) |
| `aggregate.py` | Mean ± std over seeds, per-seed differences, paired Wilcoxon tests -> `h2_summary.md` |
| `../slurm_sample/train_ablation.sbatch`, `../slurm_sample/submit_ablations.sh` | SLURM submission (same settings as `slurm_sample/train_model.sbatch`) |
| `H2_ablations_colab.ipynb` | Self-contained Colab version (used for the results below) |

## How to run

On a SLURM cluster, run from the repo root:
```bash
bash slurm_sample/submit_ablations.sh           # multidate, convlstm, temporal_mean, convlstm-c16 x seeds 0 1 2
python -m ablations.aggregate --root outputs_ablation
```

On Colab, open `H2_ablations_colab.ipynb` and run the cells top to bottom. Finished runs are
skipped automatically.

## Results so far (seed 0, Colab T4, batch size 8)

Results are in `outputs_ablation/`. Model checkpoints are not included. Because the batch size
(8) and GPU differ from the main NL256 runs (16, L40S), compare these numbers only with each
other.

| Model (seed 0) | Params | Ext. IoU | Bnd F1 (0 m) | Bnd F1 (±10 m) | Bnd F1 (±20 m) |
|---|---|---|---|---|---|
| Multi-date U-Net (stacked) | 1.95M | 0.8326 | 0.7433 | 0.8852 | 0.9347 |
| Per-month encoder + temporal mean | 1.95M | 0.8290 | 0.7429 | 0.8858 | 0.9352 |
| Per-month encoder + ConvLSTM | 8.22M | 0.8329 | 0.7508 | 0.8918 | 0.9384 |

Month-order test (exact Boundary F1): ConvLSTM scored 0.7508 in the original order, 0.6264
with months reversed, and 0.6842 with months shuffled (mean of 3 permutations). The
temporal-mean model gave the same score under every ordering, as expected.

Not yet run: seeds 1–2 and the parameter-matched ConvLSTM (`convlstm_c16_s0` was interrupted).
