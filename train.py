"""Train JointDiff on the scenes of a dataset: the positions and the possessor of the unobserved frames are
denoised jointly, at diffusion steps drawn by their recent losses.

Completions of the validation scenes are generated and scored every few epochs, and the model of the lowest
scene-level error (sade_avg) is kept. The learning rate decays at every --lr_patience epochs without a better
validation, and --es_patience of them end the training. With --ema_decay the weights are averaged over the updates,
and the averaged model is the one validated and saved.

A dataset without a validation split has --valid_ratio of its training scenes held out as one; with 0 it trains on
all of them, the learning rate decays every --lr_patience epochs and only the model of the last epoch is left, as in
the paper.

Usage: python train.py --trial 0 --team_split --inducing [--task imputation] [--lambda_e 0] [--valid_ratio 0]
       python train.py --trial 610 --dataset custom --kinematics --wpg --team_split --inducing
       python train.py --trial 700 --dataset custom --kinematics --action --inducing
       python train.py --trial 521 --dataset custom --kinematics --inducing --ema_decay 0.999 --es_patience 100

Artifacts: saved/{trial:03d}/args.json, log.txt, model/state_dict_last.pt (rewritten after every epoch),
model/state_dict_best.pt (lowest validation sade_avg).
"""

import argparse
import copy
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datatools.config import DATA_DIRS, SAVED_DIR
from datatools.dataset import TASKS, has_valid_split
from eval import evaluate_split
from inference import generate_split, load_dataset
from models.diffusion import DISC_SCHEDULES, StepSampler, build_model

VALID_KEYS = ("sade_min", "sade_avg", "sfde_min", "sfde_avg", "acc_max", "acc_avg", "adhere_avg")


def printlog(line: str, save_path: Path) -> None:
    """Print to stdout and append to ``save_path/log.txt``."""
    print(line, flush=True)
    with open(save_path / "log.txt", "a") as f:
        f.write(line + "\n")


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float, n_updates: int) -> None:
    """Move the averaged weights towards the model's, by a decay that grows to its value over the first updates."""
    decay = min(decay, (1 + n_updates) / (10 + n_updates))
    with torch.no_grad():
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.lerp_(param, 1 - decay)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--dataset", type=str, default="benchmark", choices=list(DATA_DIRS))
    parser.add_argument("--task", type=str, default="future", choices=TASKS)
    parser.add_argument("--kinematics", action="store_true", help="Observe velocity, speed and acceleration too.")
    parser.add_argument("--wpg", action="store_true", help="Guide by the sequence of possessors (weak-possessor).")
    parser.add_argument("--action", action="store_true", help="Guide by [actor, target] at the observation's end.")

    parser.add_argument("--model_dim", type=int, default=256, help="Width of the denoiser.")
    parser.add_argument("--social_dim", type=int, default=128, help="Width inside the social module.")
    parser.add_argument("--n_heads", type=int, default=8, help="Attention heads of the temporal module.")
    parser.add_argument("--n_blocks", type=int, default=2, help="Residual denoising blocks.")
    parser.add_argument("--team_split", action="store_true", help="Social module: [PPE; FPE] by team, not FPE alone.")
    parser.add_argument("--inducing", action="store_true", help="Social module: ISABs, not SABs.")

    parser.add_argument("--n_steps", type=int, default=50, help="Diffusion steps of the positions.")
    parser.add_argument("--n_disc_steps", type=int, default=10, help="Diffusion steps of the possessor.")
    parser.add_argument("--disc_schedule", type=str, default="resample", choices=DISC_SCHEDULES)
    parser.add_argument("--lambda_e", type=float, default=0.1, help="Weight of the possessor loss; 0: w/o joint.")

    parser.add_argument("--n_epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--start_lr", type=float, default=1e-3)
    parser.add_argument("--min_lr", type=float, default=6.25e-5)
    parser.add_argument("--lr_patience", type=int, default=40, help="Epochs without a better validation per decay.")
    parser.add_argument("--lr_factor", type=float, default=0.5)
    parser.add_argument("--es_patience", type=int, default=0, help="Epochs without a better validation; 0: no stop.")
    parser.add_argument("--ema_decay", type=float, default=0.0, help="Of the averaged weights; 0: not averaged.")
    parser.add_argument("--clip", type=float, default=1.0, help="Gradient clipping (L2 norm).")
    parser.add_argument("--valid_ratio", type=float, default=0.1, help="Training scenes held out for validation.")
    parser.add_argument("--valid_epochs", type=int, default=5, help="Epochs between validations.")
    parser.add_argument("--valid_modes", type=int, default=5, help="Completions per validation scene.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.wpg and args.action:
        parser.error("--wpg and --action are two guidances: give one")
    if has_valid_split(args.dataset):
        args.valid_ratio = 0.0  # the validation split of the dataset is used: nothing is held out
    validated = has_valid_split(args.dataset) or args.valid_ratio > 0
    if args.es_patience > 0 and not validated:
        parser.error("--es_patience needs a validation split")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_path = Path(SAVED_DIR) / f"{args.trial:03d}"
    os.makedirs(save_path / "model", exist_ok=True)
    with open(save_path / "args.json", "w") as f:
        json.dump(vars(args), f, indent=4)
    open(save_path / "log.txt", "w").close()  # fresh log per run
    (save_path / "model" / "state_dict_best.pt").unlink(missing_ok=True)  # of an earlier run: inference prefers it

    dataset = load_dataset(vars(args), "train")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    valid_set = load_dataset(vars(args), "valid") if validated else None
    n_valid = 0 if valid_set is None else len(valid_set)
    printlog(f"scenes: {len(dataset)} train, {n_valid} valid ({args.dataset}, {args.task})", save_path)

    model = build_model(vars(args), device)
    printlog(f"params: {sum(p.numel() for p in model.parameters()):,}", save_path)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.start_lr)
    step_sampler = StepSampler(args.n_steps)
    eval_model = model  # the model that is validated and saved: of the averaged weights, if they are kept
    if args.ema_decay > 0:
        eval_model = copy.deepcopy(model).requires_grad_(False)

    lr, best_sade, best_epoch, n_updates = args.start_lr, float("inf"), 0, 0
    model.train()
    for epoch in range(1, args.n_epochs + 1):
        epoch_start = time.time()
        stale = epoch - 1 - best_epoch  # epochs since the best validation; all of them without a validation split
        lr_updated = lr > args.min_lr and stale > 0 and stale % args.lr_patience == 0
        if lr_updated:
            lr = max(lr * args.lr_factor, args.min_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
        sums = defaultdict(float)  # of every loss term the model returns

        for batch in loader:
            feats, poss, obs_mask, guide = (x.to(device) for x in batch)
            step, weights = step_sampler.sample(len(feats), device)
            losses = model(feats, poss, obs_mask, step, guide)
            step_sampler.update(step, losses["loss"].detach())

            optimizer.zero_grad()
            (weights * losses["loss"]).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            if eval_model is not model:
                n_updates += 1
                update_ema(eval_model, model, args.ema_decay, n_updates)

            for key, value in losses.items():  # weighted sums estimate the means over the diffusion steps
                sums[key] += (weights * value).sum().item()

        torch.save(eval_model.state_dict(), save_path / "model" / "state_dict_last.pt")
        printlog(
            f"epoch {epoch} | "
            + ", ".join(f"{k}: {v / len(dataset):.4f}" for k, v in sums.items())
            + f", time: {time.time() - epoch_start:.0f}s"
            + (f"  -> lr {lr:.2e}" if lr_updated else ""),
            save_path,
        )

        if valid_set is not None and epoch % args.valid_epochs == 0:
            eval_model.eval()
            pos, poss = generate_split(eval_model, valid_set, args.valid_modes, args.batch_size, device, verbose=False)
            model.train()
            blocks = evaluate_split(torch.from_numpy(pos), torch.from_numpy(poss).long(), valid_set)
            valid = blocks["scene"] | blocks["possessor"]
            if "action" in blocks:  # the actions of the evaluated scenes performed, only logged
                valid["adhere_avg"] = blocks["action"]["adhere_avg"]
            is_best = valid["sade_avg"] < best_sade
            if is_best:
                best_sade, best_epoch = valid["sade_avg"], epoch
                torch.save(eval_model.state_dict(), save_path / "model" / "state_dict_best.pt")
            printlog(
                f"valid {epoch} | "
                + ", ".join(f"{k}: {valid[k]:.4f}" for k in VALID_KEYS if k in valid)
                + ("  -> best" if is_best else ""),
                save_path,
            )
            if args.es_patience > 0 and epoch - best_epoch >= args.es_patience:
                printlog(f"early stop: no better validation in {args.es_patience} epochs", save_path)
                break

    best = f". best valid sade_avg {best_sade:.4f} (epoch {best_epoch})" if best_epoch else ""
    printlog(f"done{best} -> {save_path}", save_path)


if __name__ == "__main__":
    main()
