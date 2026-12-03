"""Scenes of a dataset split as model inputs (from the AllSports loader of the official benchmark)."""

from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from datatools.config import (
    DATA_DIRS,
    FEAT_CLIP,
    FEAT_SCALES,
    KINEMATICS,
    OBS_LEN,
    POS_SCALE,
    POSS_THRESHOLD,
    WINDOW_SECONDS,
)

TASKS = ("future", "imputation")
ROTATION_SIGNS = [-1, -1, -1, -1, 1, 1]  # of KINEMATICS under the 180-degree rotation of the pitch


def heuristic_possessor(pos: torch.Tensor, threshold: float = POSS_THRESHOLD) -> torch.Tensor:
    """Possessor of every frame, 0 = nobody (the ball's own class) or the slot 1-22 of the player closest to the
    ball if within the threshold: pos (..., N, 2) in metres -> (...) long.

    The rule of the official benchmark (utils.fn_poss_idx): players tied for the closest give 0 as well.
    """
    dists = torch.linalg.norm(pos[..., 1:, :] - pos[..., :1, :], dim=-1)  # (..., N - 1)
    min_dist, closest = dists.min(dim=-1)
    unique = (dists == min_dist.unsqueeze(-1)).sum(dim=-1) == 1
    return torch.where((min_dist < threshold) & unique, closest + 1, 0)


def observation_mask(task: str, seq_len: int) -> torch.Tensor:
    """Observed frames of a task, (T,) bool: the first OBS_LEN, and for imputation the last one too."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}: expected one of {TASKS}")
    obs_mask = torch.zeros(seq_len, dtype=torch.bool)
    obs_mask[:OBS_LEN] = True
    if task == "imputation":
        obs_mask[-1] = True
    return obs_mask


class SceneDataset(Dataset):
    """Scenes of {DATA_DIRS[name]}/{split}.npy: scaled features, possessors and the observation mask of the task.

    The features are the positions, with the other KINEMATICS (scaled and clipped) if asked for. The possessor
    comes from {split}_poss.npy in a dataset built by datatools.preprocess, and from the heuristic otherwise.
    The training split is doubled with the 180-degree rotation of every scene, appended after the originals.
    """

    def __init__(self, name: str, split: str, task: str = "future", kinematics: bool = False):
        scenes = np.load(f"{DATA_DIRS[name]}/{split}.npy")  # (n, T, N, C)
        n_feats = len(KINEMATICS) if kinematics else 2
        if scenes.shape[-1] < n_feats:
            raise ValueError(f"the {name} dataset has positions only: no kinematic features")

        feats = torch.from_numpy(scenes[..., :n_feats] / np.array(FEAT_SCALES[:n_feats])).float()
        feats[..., 2:] = feats[..., 2:].clamp(-FEAT_CLIP, FEAT_CLIP)
        if split == "train":
            feats = torch.cat([feats, feats * torch.tensor(ROTATION_SIGNS[:n_feats])])
        self.feats = feats  # (n, T, N, n_feats)
        self.pos = feats[..., :2]  # positions divided by POS_SCALE

        self.heuristic_poss = name not in WINDOW_SECONDS
        if self.heuristic_poss:
            self.poss = heuristic_possessor(self.pos * POS_SCALE)  # from the same float32 metres as the official
        else:
            poss = torch.from_numpy(np.load(f"{DATA_DIRS[name]}/{split}_poss.npy")).long()
            self.poss = torch.cat([poss, poss]) if split == "train" else poss
        self.obs_mask = observation_mask(task, feats.shape[1])

    def __len__(self) -> int:
        return len(self.feats)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """feats (T, N, F) float with the position first, poss (T,) long, obs_mask (T,) bool."""
        return self.feats[idx], self.poss[idx], self.obs_mask
