"""Score the generated completions of a trial (inference.py) with the benchmark metrics.

Usage: python eval.py --trial 0 [--split test]

Output: saved/{trial:03d}/eval.json (eval_{split}.json for another split):
{"config": {...}, "scene" | "agent" | "possessor": {"overall": {...}}}, every value a mean over the split.
- scene: SADE / SFDE, the errors of whole scenes (min / avg over the modes)
- agent: ADE / FDE, the errors of single agents (min / avg over the modes)
- possessor: acc against the true possessor (max / avg / min over the modes); where the true possessor is the
  heuristic one also consistency, the same accuracy against the heuristic possessor of the generated positions
  (1 for a model without the possessor, whose possessor is that heuristic)
The final-frame errors (SFDE, FDE) are left out for imputation, where the last frame is observed.
"""

import argparse
import json

import numpy as np
import torch

from datatools.config import POS_SCALE
from datatools.dataset import SceneDataset, heuristic_possessor
from datatools.metrics import compute_acc, compute_ade_fde, compute_sade_sfde
from inference import load_args, load_dataset, samples_path


def evaluate_split(
    pred_pos: torch.Tensor, pred_poss: torch.Tensor, dataset: SceneDataset
) -> dict[str, dict[str, float]]:
    """Metric blocks of a split: pred_pos (n, K, T, N, 2) in metres, pred_poss (n, K, T)."""
    obs_mask = dataset.obs_mask.expand(len(dataset), -1)
    dists = torch.linalg.norm(pred_pos - (dataset.pos * POS_SCALE)[:, None], dim=-1)  # (n, K, T, N)

    possessor = compute_acc(pred_poss, dataset.poss, obs_mask)
    if dataset.heuristic_poss:
        consistency = compute_acc(pred_poss, heuristic_possessor(pred_pos), obs_mask)
        possessor |= {k.replace("acc", "consistency"): v for k, v in consistency.items()}

    blocks = {
        "scene": compute_sade_sfde(dists, obs_mask),
        "agent": compute_ade_fde(dists, obs_mask),
        "possessor": possessor,
    }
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
        print(name.capitalize())
        print("[overall] " + ", ".join(f"{k}: {v:.4f}" for k, v in block.items()))
        print()

    result = {"config": {"split": args.split, "n_modes": pred_pos.shape[1]}}
    result |= {name: {"overall": block} for name, block in blocks.items()}
    out_path = save_path / ("eval.json" if args.split == "test" else f"eval_{args.split}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=4)
    print(out_path)


if __name__ == "__main__":
    main()
