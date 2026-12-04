#!/usr/bin/env bash
# Train one JointDiff model, then generate and score 20 completions of every test scene.
# Defaults: observed kinematics, up to 1000 epochs, batch 16, lr 1e-3 halved at every 20 epochs without a better
# validation, weights averaged with EMA 0.9995, and a stop after 100 epochs without one.
#
# Usage: bash scripts/trial.sh TRIAL [GPU] [...]
#   TRIAL   trial ID
#   ...     any further arguments go to train.py after the defaults, so a value given here replaces the default
#           --action: guide by the action at the end of the observation (custom datasets, datatools.action_guide)
#           e.g. bash scripts/trial.sh 723 0 --dataset custom --inducing --action
set -euo pipefail

TRIAL="${1:?trial id}"
export CUDA_VISIBLE_DEVICES="${2:-0}"

python train.py \
  --trial "$TRIAL" \
  --kinematics \
  --n_epochs 1000 \
  --batch_size 16 \
  --start_lr 1e-3 \
  --lr_patience 20 \
  --lr_factor 0.5 \
  --ema_decay 0.9995 \
  --es_patience 100 \
  "${@:3}"

python inference.py --trial "$TRIAL" --split test --n_modes 20
python eval.py --trial "$TRIAL" --split test
