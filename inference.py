"""Generate K completions of every scene of a split with a trained JointDiff model, for the task it was trained on.
The model is the checkpoint of the lowest validation SADE if the trial has one, else the last one. A guided model
follows the true guide of each scene: the sequence of its possessors (--wpg), or the action at the end of its
observation (--action), none for a scene without one.

Usage: python inference.py --trial 0 [--split test] [--n_modes 20] [--recon_ball]

Output: saved/{trial:03d}/samples/{split}.npz with xy (n, K, T, N, 2) float32 in metres and poss (n, K, T) int8.
A model trained without the possessor (lambda_e 0) gets the poss of its generated frames from their positions by
the heuristic.
With --recon_ball the ball of every frame, the observed ones too, is rebuilt from the possessors, so that it stays
with its possessor and runs straight and slowing down between two of them (datatools.dataset.reconstruct_ball); the
file then holds these completions in place of the raw ones, and says so in recon_ball (bool).
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from datatools.config import SAVED_DIR, XY_SCALE
from datatools.dataset import SceneDataset, heuristic_possessor, reconstruct_ball
from models.diffusion import build_model, guidance_of


def load_args(trial: int) -> tuple[Path, dict]:
    """Directory of a trial and the arguments of its training run."""
    save_path = Path(SAVED_DIR) / f"{trial:03d}"
    with open(save_path / "args.json") as f:
        return save_path, json.load(f)


def samples_path(save_path: Path, split: str) -> Path:
    """File of the completions of a split in the directory of a trial."""
    return save_path / "samples" / f"{split}.npz"


def load_dataset(args: dict, split: str) -> SceneDataset:
    """A split of the dataset of a training run, with the task, the features, the validation split and the guide of
    that run."""
    valid_rate = args["valid_rate"] if "valid_rate" in args else args["valid_ratio"]  # its name before 2026-12-04
    return SceneDataset(args["dataset"], split, args["task"], args["kinematics"], valid_rate, guidance_of(args))


def load_model(trial: int) -> tuple[nn.Module, dict, torch.device]:
    """The model of a trial in eval mode, with the arguments of its training run."""
    save_path, args = load_args(trial)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args, device)
    model_path = save_path / "model" / "state_dict_best.pt"
    if not model_path.exists():  # trained without a validation split
        model_path = save_path / "model" / "state_dict_last.pt"
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    return model.eval(), args, device


def generate_split(
    model: nn.Module,
    dataset: SceneDataset,
    n_modes: int,
    batch_size: int,
    device: torch.device,
    recon_ball: bool = False,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Completions of every scene: xy (n, K, T, N, 2) in metres and poss (n, K, T).
    With recon_ball, the ball of every frame, is rebuilt from the possessors."""
    all_xy, all_poss = [], []
    for batch in tqdm(DataLoader(dataset, batch_size=batch_size), desc="Generating", disable=not verbose):
        feats, poss, obs_mask, guide = (x.to(device).repeat_interleave(n_modes, dim=0) for x in batch)
        pred_xy, pred_poss = model.sample(feats, poss, obs_mask, guide)
        pred_xy = pred_xy * XY_SCALE
        if not model.joint:  # the observed frames keep the possessors of the scene, as those of a joint model do
            pred_poss = torch.where(obs_mask, poss, heuristic_possessor(pred_xy))
        pred_xy, pred_poss = pred_xy.cpu().numpy(), pred_poss.cpu().numpy()
        if recon_ball:
            pred_xy, pred_poss = reconstruct_ball(pred_xy, pred_poss, dataset.fps)
        all_xy.append(pred_xy.reshape(-1, n_modes, *pred_xy.shape[1:]))
        all_poss.append(pred_poss.reshape(-1, n_modes, pred_poss.shape[1]).astype(np.int8))
    return np.concatenate(all_xy), np.concatenate(all_poss)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--n_modes", type=int, default=20, help="Completions per scene.")
    parser.add_argument("--batch_size", type=int, default=8, help="Scenes per batch (each expands to n_modes).")
    parser.add_argument("--recon_ball", action="store_true", help="Rebuild the ball from the possessors (docstring).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model, train_args, device = load_model(args.trial)
    dataset = load_dataset(train_args, args.split)
    xy, poss = generate_split(model, dataset, args.n_modes, args.batch_size, device, recon_ball=args.recon_ball)

    out_path = samples_path(load_args(args.trial)[0], args.split)
    os.makedirs(out_path.parent, exist_ok=True)
    np.savez(out_path, xy=xy, poss=poss, recon_ball=args.recon_ball)
    print(out_path)


if __name__ == "__main__":
    main()
