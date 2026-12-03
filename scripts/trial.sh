#!/usr/bin/env bash
# Train one JointDiff model (200 epochs, batch 16, lr 1e-3 halved at every 40 epochs without a better validation),
# then generate and score 20 completions of every test scene.
#
# Usage: bash scripts/trial.sh TRIAL [GPU] [...]
#   TRIAL   trial ID
#   ...     any further arguments go to train.py as they are
set -euo pipefail

TRIAL="${1:?trial id}"
export CUDA_VISIBLE_DEVICES="${2:-0}"

python train.py \
  --trial "$TRIAL" \
  --n_epochs 200 \
  --batch_size 16 \
  --start_lr 1e-3 \
  --lr_patience 40 \
  --lr_factor 0.5 \
  "${@:3}"

python inference.py --trial "$TRIAL" --split test --n_modes 20
python eval.py --trial "$TRIAL" --split test
