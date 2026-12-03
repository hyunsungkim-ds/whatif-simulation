#!/usr/bin/env bash
# Train one JointDiff model with the paper's recipe (200 epochs, batch 16, lr 1e-3 halved every 40 epochs),
# then generate and score 20 completions of every test scene.
#
# Usage: bash scripts/trial.sh TRIAL [GPU] [...]
#   TRIAL   trial ID
#   ...     any further arguments go to train.py as they are
#
# Trial IDs: the hundreds give the dataset, the tens the features, the ones a variant.
#   0xx   public benchmark
#   5xx   datasets of datatools.preprocess
#   x0x   positions only                      x1x and above: kinematic features
#
# Examples:
#   bash scripts/trial.sh 0 0                                   # 000: joint model
#   bash scripts/trial.sh 1 0 --lambda_e 0                      # 001: w/o joint
#   bash scripts/trial.sh 500 0 --dataset custom                # 500: 2 s observed + 6 s generated
#   bash scripts/trial.sh 501 0 --dataset custom_10s            # 501: 2 s observed + 8 s generated
#   bash scripts/trial.sh 510 0 --dataset custom --kinematics   # 510: as 500 with the kinematic features
set -euo pipefail

TRIAL="${1:?trial id}"
export CUDA_VISIBLE_DEVICES="${2:-0}"

python train.py \
  --trial "$TRIAL" \
  --n_epochs 200 \
  --batch_size 16 \
  --start_lr 1e-3 \
  --lr_step 40 \
  --lr_factor 0.5 \
  "${@:3}"

python inference.py --trial "$TRIAL" --split test --n_modes 20
python eval.py --trial "$TRIAL" --split test
