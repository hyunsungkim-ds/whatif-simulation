"""Score the generated completions of a trial (inference.py) with the benchmark metrics.

Usage: python eval.py --trial 0 [--split test]

Output: saved/{trial:03d}/eval.json (eval_{split}.json for another split):
{"config": {...}, "scene" | "agent" | "possessor" | "ball": {...}}, every value a mean over the split.
- scene: SADE / SFDE, the errors of whole scenes (min / avg over the modes)
- agent: ADE / FDE, the errors of single agents (min / avg over the modes)
- possessor: acc against the true possessor (max / avg / min over the modes, sade_min of the mode of the lowest
  SADE); where the true possessor is the heuristic one also consistency, the same accuracy against the heuristic
  possessor of the generated positions (1 for a model without the possessor, whose possessor is that heuristic)
- ball: real_loss and free_ball, how the generated ball moves among the generated players (avg over the modes),
  next to the same of the true scenes (true); not errors, so read against the true values
- action (a dataset labelled by datatools.action_guide): on the scenes whose actor certain from the observation is
  the actor of their action (evaluated, their share of the split): adhere, the share of modes in which the actor
  performs the action of the scene (max / avg over the modes, avg over the scenes of a pass and of a dribble),
  adhere_true the same of the true scene, which reads the action off the possessors as a mode does; and the scene
  and possessor scores of those scenes
The final-frame errors (SFDE, FDE) are left out for imputation, where the last frame is observed.
"""

import argparse
import json

import numpy as np
import torch

from datatools.action_guide import performed_targets
from datatools.config import POS_SCALE
from datatools.dataset import SceneDataset, heuristic_possessor
from datatools.metrics import (
    compute_acc,
    compute_ade_fde,
    compute_ball,
    compute_sade_sfde,
    possessor_accuracy,
    scene_errors,
)
from inference import load_args, load_dataset, samples_path


def action_block(
    pred_pos: torch.Tensor, pred_poss: torch.Tensor, dataset: SceneDataset, dists: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Scores of the action block (see the module docstring): evaluated over the scenes, the rest over the evaluated
    scenes; arguments as of evaluate_split, dists (n, K, T, N)."""
    actor, target, certain = dataset.actions.T
    chosen = (certain > 0) & (certain == actor)  # an action whose actor the observation tells
    actors = actor[chosen].numpy()
    performed = performed_targets(pred_pos[chosen].numpy(), pred_poss[chosen].numpy(), actors, dataset.fps)
    true_pos, true_poss = (dataset.pos * POS_SCALE)[chosen, None].numpy(), dataset.poss[chosen, None].numpy()
    true_performed = performed_targets(true_pos, true_poss, actors, dataset.fps)[:, 0]

    adhered = (torch.from_numpy(performed) == target[chosen, None]).float()  # (m, K)
    dribble = target[chosen] == actor[chosen]
    obs_mask = dataset.obs_mask.expand(int(chosen.sum()), -1)
    block = {
        "evaluated": chosen.float(),
        "adhere_max": adhered.max(dim=1).values,
        "adhere_avg": adhered.mean(dim=1),
        "adhere_avg_pass": adhered[~dribble].mean(dim=1),
        "adhere_avg_dribble": adhered[dribble].mean(dim=1),
        "adhere_true": (torch.from_numpy(true_performed) == target[chosen]).float(),
    }
    scores = compute_sade_sfde(dists[chosen], obs_mask) | compute_acc(pred_poss[chosen], dataset.poss[chosen], obs_mask)
    return block | scores


def evaluate_split(
    pred_pos: torch.Tensor, pred_poss: torch.Tensor, dataset: SceneDataset
) -> dict[str, dict[str, float]]:
    """Metric blocks of a split: pred_pos (n, K, T, N, 2) in metres, pred_poss (n, K, T)."""
    obs_mask = dataset.obs_mask.expand(len(dataset), -1)
    true_pos = dataset.pos * POS_SCALE
    dists = torch.linalg.norm(pred_pos - true_pos[:, None], dim=-1)  # (n, K, T, N)
    heuristic_poss = heuristic_possessor(pred_pos)

    possessor = compute_acc(pred_poss, dataset.poss, obs_mask)
    best = scene_errors(dists, obs_mask)[0].argmin(dim=1, keepdim=True)  # the mode of the lowest SADE
    possessor["acc_sade_min"] = possessor_accuracy(pred_poss, dataset.poss, obs_mask).gather(1, best)[:, 0]
    if dataset.heuristic_poss:
        consistency = compute_acc(pred_poss, heuristic_poss, obs_mask)
        possessor |= {k.replace("acc", "consistency"): v for k, v in consistency.items()}

    true_ball = compute_ball(true_pos[:, None], heuristic_possessor(true_pos)[:, None], obs_mask)
    ball = {}
    for key, value in compute_ball(pred_pos, heuristic_poss, obs_mask).items():
        ball |= {key: value, key.replace("avg", "true"): true_ball[key]}  # the true scenes have a single mode

    blocks = {
        "scene": compute_sade_sfde(dists, obs_mask),
        "agent": compute_ade_fde(dists, obs_mask),
        "possessor": possessor,
        "ball": ball,
    }
    if dataset.actions is not None:
        blocks["action"] = action_block(pred_pos, pred_poss, dataset, dists)
    last_observed = bool(dataset.obs_mask[-1])
    return {
        name: {k: v.mean().item() for k, v in block.items() if not (last_observed and k.startswith(("sfde", "fde")))}
        for name, block in blocks.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()

    save_path, train_args = load_args(args.trial)
    samples = np.load(samples_path(save_path, args.split))
    pred_pos, pred_poss = torch.from_numpy(samples["pos"]), torch.from_numpy(samples["poss"]).long()

    dataset = load_dataset(train_args, args.split)
    blocks = evaluate_split(pred_pos, pred_poss, dataset)

    for name, block in blocks.items():
        print(f"{name} | " + ", ".join(f"{k}: {v:.4f}" for k, v in block.items()))

    result = {"config": {"split": args.split, "n_modes": pred_pos.shape[1]}} | blocks
    out_path = save_path / ("eval.json" if args.split == "test" else f"eval_{args.split}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=4)
    print(out_path)


if __name__ == "__main__":
    main()
