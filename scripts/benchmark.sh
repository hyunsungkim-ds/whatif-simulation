#!/usr/bin/env bash
# Train one JointDiff model on the public benchmark with the paper's recipe (200 epochs, batch 16,
# lr 1e-3 halved every 40 epochs), then generate and score 20 completions of every test scene.
#
# Usage: bash scripts/benchmark.sh TRIAL [GPU] [...]
#   TRIAL   trial ID
#   ...     any further arguments go to train.py as they are
#
# Examples:
#   bash scripts/benchmark.sh 0 0                      # 000: joint model, future generation
#   bash scripts/benchmark.sh 1 0 --lambda_e 0         # 001: w/o joint
#   bash scripts/benchmark.sh 2 0 --task imputation    # 002: joint model, imputation
set -euo pipefail

TRIAL="${1:?trial id}"
export CUDA_VISIBLE_DEVICES="${2:-0}"

python train.py \
  --trial "$TRIAL" \
  --dataset benchmark \
  --n_epochs 200 \
  --batch_size 16 \
  --start_lr 1e-3 \
  --lr_step 40 \
  --lr_factor 0.5 \
  "${@:3}"

python inference.py --trial "$TRIAL" --split test --n_modes 20
python eval.py --trial "$TRIAL" --split test
