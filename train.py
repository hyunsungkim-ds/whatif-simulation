"""Train JointDiff on the scenes of a dataset: the positions and the possessor of the unobserved frames are
denoised jointly, at diffusion steps drawn by their recent losses.

Where the dataset has a validation split, completions of its scenes are generated and scored every few epochs,
and the model of the lowest scene-level error (sade_avg) is kept.

Usage: python train.py --trial 0 [--task imputation] [--lambda_e 0]
       python train.py --trial 610 --dataset custom --kinematics --wpg

Artifacts: saved/{trial:03d}/args.json, log.txt, model/state_dict_last.pt (rewritten after every epoch),
model/state_dict_best.pt (lowest validation sade_avg).
"""

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from datatools.config import DATA_DIRS, SAVED_DIR
from datatools.dataset import TASKS
from eval import evaluate_split
from inference import generate_split, load_dataset
from models.diffusion import DISC_SCHEDULES, StepSampler, build_model

VALID_KEYS = ("sade_min", "sade_avg", "sfde_min", "sfde_avg", "acc_max", "acc_avg")


def printlog(line: str, save_path: Path) -> None:
    """Print to stdout and append to ``save_path/log.txt``."""
    print(line, flush=True)
    with open(save_path / "log.txt", "a") as f:
        f.write(line + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--dataset", type=str, default="benchmark", choices=list(DATA_DIRS))
    parser.add_argument("--task", type=str, default="future", choices=TASKS)
    parser.add_argument("--kinematics", action="store_true", help="Observe velocity, speed and acceleration too.")
    parser.add_argument("--wpg", action="store_true", help="Guide by the sequence of possessors (weak-possessor).")

    parser.add_argument("--dim", type=int, default=256, help="Width of the denoiser.")
    parser.add_argument("--n_heads", type=int, default=8, help="Attention heads of the temporal module.")
    parser.add_argument("--n_blocks", type=int, default=2, help="Residual denoising blocks.")

    parser.add_argument("--n_steps", type=int, default=50, help="Diffusion steps of the positions.")
    parser.add_argument("--n_disc_steps", type=int, default=10, help="Diffusion steps of the possessor.")
    parser.add_argument("--disc_schedule", type=str, default="resample", choices=DISC_SCHEDULES)
    parser.add_argument("--lambda_e", type=float, default=0.1, help="Weight of the possessor loss; 0: w/o joint.")

    parser.add_argument("--n_epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--start_lr", type=float, default=1e-3)
    parser.add_argument("--lr_step", type=int, default=40, help="Epochs between learning-rate decays.")
    parser.add_argument("--lr_factor", type=float, default=0.5)
    parser.add_argument("--clip", type=float, default=1.0, help="Gradient clipping (L2 norm).")
    parser.add_argument("--valid_epochs", type=int, default=10, help="Epochs between validations.")
    parser.add_argument("--valid_modes", type=int, default=5, help="Completions per validation scene.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_path = Path(SAVED_DIR) / f"{args.trial:03d}"
    os.makedirs(save_path / "model", exist_ok=True)
    with open(save_path / "args.json", "w") as f:
        json.dump(vars(args), f, indent=4)
    open(save_path / "log.txt", "w").close()  # fresh log per run

    dataset = load_dataset(vars(args), "train")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    valid_set = None
    if os.path.exists(f"{DATA_DIRS[args.dataset]}/valid.npy"):
        valid_set = load_dataset(vars(args), "valid")
    n_valid = 0 if valid_set is None else len(valid_set)
    printlog(f"scenes: {len(dataset)} train, {n_valid} valid ({args.dataset}, {args.task})", save_path)

    model = build_model(vars(args), device)
    printlog(f"params: {sum(p.numel() for p in model.parameters()):,}", save_path)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.start_lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step, gamma=args.lr_factor)
    step_sampler = StepSampler(args.n_steps)

    lr, best_sade = args.start_lr, float("inf")
    model.train()
    for epoch in range(1, args.n_epochs + 1):
        epoch_start = time.time()
        lr_updated = scheduler.get_last_lr()[0] != lr
        lr = scheduler.get_last_lr()[0]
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

            for key, value in losses.items():  # weighted sums estimate the means over the diffusion steps
                sums[key] += (weights * value).sum().item()

        scheduler.step()
        torch.save(model.state_dict(), save_path / "model" / "state_dict_last.pt")
        printlog(
            f"epoch {epoch} | "
            + ", ".join(f"{k}: {v / len(dataset):.4f}" for k, v in sums.items())
            + f", time: {time.time() - epoch_start:.0f}s"
            + (f"  -> lr {lr:.2e}" if lr_updated else ""),
            save_path,
        )

        if valid_set is not None and epoch % args.valid_epochs == 0:
            model.eval()
            pos, poss = generate_split(model, valid_set, args.valid_modes, args.batch_size, device, verbose=False)
            model.train()
            blocks = evaluate_split(torch.from_numpy(pos), torch.from_numpy(poss).long(), valid_set)
            valid = blocks["scene"] | blocks["possessor"]
            is_best = valid["sade_avg"] < best_sade
            if is_best:
                best_sade = valid["sade_avg"]
                torch.save(model.state_dict(), save_path / "model" / "state_dict_best.pt")
            printlog(
                f"valid {epoch} | "
                + ", ".join(f"{k}: {valid[k]:.4f}" for k in VALID_KEYS if k in valid)
                + ("  -> best" if is_best else ""),
                save_path,
            )

    printlog(f"done -> {save_path}", save_path)


if __name__ == "__main__":
    main()
