"""Scenes of a dataset split as model inputs (from the AllSports loader of the official benchmark)."""

from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from datatools.config import DATA_DIRS, OBS_LEN, POS_SCALE, POSS_THRESHOLD, SEQ_LEN

TASKS = ("future", "imputation")


def heuristic_possessor(pos: torch.Tensor, threshold: float = POSS_THRESHOLD) -> torch.Tensor:
    """Possessor of every frame, 0 = nobody (the ball's own class) or the slot 1-22 of the player closest to the
    ball if within the threshold: pos (..., N, 2) in metres -> (...) long.

    The rule of the official benchmark (utils.fn_poss_idx): players tied for the closest give 0 as well.
    """
    dists = torch.linalg.norm(pos[..., 1:, :] - pos[..., :1, :], dim=-1)  # (..., N - 1)
    min_dist, closest = dists.min(dim=-1)
    unique = (dists == min_dist.unsqueeze(-1)).sum(dim=-1) == 1
    return torch.where((min_dist < threshold) & unique, closest + 1, 0)


def observation_mask(task: str) -> torch.Tensor:
    """Observed frames of a task, (T,) bool: the first OBS_LEN, and for imputation the last one too."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}: expected one of {TASKS}")
    obs_mask = torch.zeros(SEQ_LEN, dtype=torch.bool)
    obs_mask[:OBS_LEN] = True
    if task == "imputation":
        obs_mask[-1] = True
    return obs_mask


class SceneDataset(Dataset):
    """Scenes of {DATA_DIRS[name]}/{split}.npy: positions divided by POS_SCALE, possessors and the task's mask.

    The training split is doubled with the 180-degree rotation of every scene, appended after the originals.
    """

    def __init__(self, name: str, split: str, task: str = "future"):
        pos = torch.from_numpy(np.load(f"{DATA_DIRS[name]}/{split}.npy") / POS_SCALE).float()  # (n, T, N, 2)
        if split == "train":
            pos = torch.cat([pos, -pos])
        self.pos = pos
        self.poss = heuristic_possessor(pos * POS_SCALE)  # (n, T), from the same float32 metres as the official
        self.obs_mask = observation_mask(task)

    def __len__(self) -> int:
        return len(self.pos)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """pos (T, N, 2) float, poss (T,) long, obs_mask (T,) bool."""
        return self.pos[idx], self.poss[idx], self.obs_mask
