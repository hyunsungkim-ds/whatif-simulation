"""Scenes of a dataset split as model inputs (from the AllSports loader of the official benchmark)."""

import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from datatools.config import (
    DATA_DIRS,
    FEAT_CLIP,
    FEAT_SCALES,
    FPS,
    KINEMATICS,
    OBS_LEN,
    PITCH_X,
    PITCH_Y,
    POSS_THRESHOLD,
    WINDOW_SECONDS,
    XY_SCALE,
)

TASKS = ("future", "imputation")
ROTATION_SIGNS = [-1, -1, -1, -1, 1, 1]  # of KINEMATICS under the 180-degree rotation of the pitch
VALID_SEED = 0  # of the training scenes held out as a validation split

# Of reconstruct_ball, from the 25 fps tracking of the training matches
BALL_LEAD = 0.7  # metres a held ball is ahead of its possessor: the median distance between the two
LEAD_SPEED = 2.0  # m/s from which a possessor has the ball that far ahead, and nearer in proportion below
BALL_DRAG = 0.03  # 1/m of the drag v' = -BALL_DRAG v^2 on a free ball (Spearman et al. 2017, Eq. 1)
BALL_RADIUS = 0.11  # metres: the ball is out once the whole of it is over a line


def heuristic_possessor(xy: torch.Tensor, threshold: float = POSS_THRESHOLD) -> torch.Tensor:
    """Possessor of every frame, 0 = nobody (the ball's own class) or the slot 1-22 of the player closest to the
    ball if within the threshold: xy (..., N, 2) in metres -> (...) long.

    The rule of the official benchmark (utils.fn_poss_idx): players tied for the closest give 0 as well.
    """
    dists = torch.linalg.norm(xy[..., 1:, :] - xy[..., :1, :], dim=-1)  # (..., N - 1)
    min_dist, closest = dists.min(dim=-1)
    unique = (dists == min_dist.unsqueeze(-1)).sum(dim=-1) == 1
    return torch.where((min_dist < threshold) & unique, closest + 1, 0)


def possessor_sequence(poss: torch.Tensor) -> torch.Tensor:
    """Weak-possessor guidance of every scene, (n, T) -> (n, T): the players in the order they possess the ball,
    a player once per run of frames even if nobody has the ball in between, zero-padded to the scene length.

    The rule of the official benchmark (utils.poss_conditioning).
    """
    guide = torch.zeros_like(poss)
    for i, scene_poss in enumerate(poss):
        players = torch.unique_consecutive(scene_poss[scene_poss > 0])
        guide[i, : len(players)] = players
    return guide


def pitch_exit(path: np.ndarray) -> Optional[Tuple[float, np.ndarray]]:
    """When and where a path (n, 2) that starts in the pitch first has the whole ball over a line: the time in
    frames since its first point and the point (2,), None if it never does."""
    limits = np.array([PITCH_X / 2, PITCH_Y / 2]) + BALL_RADIUS
    if (np.abs(path[0]) >= limits).any():
        return None
    out = (np.abs(path) > limits).any(axis=-1)
    if not out.any():
        return None
    first = int(out.argmax())  # the first point outside, reached from the one before
    inside, step = path[first - 1], path[first] - path[first - 1]
    over = np.abs(path[first]) > limits
    share = ((np.sign(path[first]) * limits - inside)[over] / step[over]).min()  # of the step to the nearest line
    return first - 1 + share, inside + share * step


def reconstruct_ball(xy: np.ndarray, poss: np.ndarray, fps: float) -> Tuple[np.ndarray, np.ndarray]:
    """Scenes with the ball rebuilt from the possessors, so that it moves as a ball can: xy (..., T, N, 2) in metres
    from the pitch centre and poss (..., T) -> xy with the new ball and poss as the new ball has them.

    - held: BALL_LEAD ahead of the possessor along its course
    - free between two possessors: along the straight line from where the one left it to where the other gets it,
      slowing down by the drag v' = -BALL_DRAG v^2
    - free to the end of the scene: likewise to where the given ball is at the last frame; if the given ball goes
      out of the pitch, to where and when it crosses the line, rolling on beyond it, and nobody has it after that
    - free at the first frame of the scene: from where the given ball is at that frame
    - a gap between two runs of the same possessor is that player's
    """
    new_xy, new_poss = xy.astype(np.float64, order="C"), poss.copy()  # C order: the reshapes below are views
    scenes = zip(new_xy.reshape(-1, *xy.shape[-3:]), new_poss.reshape(-1, poss.shape[-1]))
    for scene, owners in scenes:  # (T, N, 2) and (T,), written in place
        n_frames, frames = len(owners), np.arange(len(owners))
        given = scene[:, 0].copy()

        t = 1
        while t < n_frames:  # gaps with the same possessor on both sides
            end = t
            while end < n_frames and owners[end] == 0:
                end += 1
            if t < end < n_frames and owners[end] == owners[t - 1]:
                owners[t:end] = owners[end]
            t = end + 1

        vel = np.gradient(scene[:, 1:], axis=0)[frames, owners - 1] * fps  # of the possessors, (T, 2)
        ahead = BALL_LEAD * vel / np.maximum(np.linalg.norm(vel, axis=-1, keepdims=True), LEAD_SPEED)
        ball = np.where((owners > 0)[:, None], scene[frames, owners] + ahead, given)

        t = 0
        while t < n_frames:  # runs of frames without a possessor
            end = t
            while end < n_frames and owners[end] == 0:
                end += 1
            if end == t:
                t += 1
                continue
            t_start = max(t - 1, 0)  # the ball sets off from where it is at this frame
            start = ball[t_start]
            leaves = pitch_exit(np.concatenate([ball[t_start:t], given[t:end]]))  # the given ball from t_start on
            if leaves is not None:
                owners[end:] = 0
                end = n_frames
                t_target, target = t_start + leaves[0], leaves[1]
            elif end < n_frames:
                t_target, target = end, ball[end]
            else:
                t_target, target = n_frames - 1, given[-1]
            if t_target > t_start:
                dist = np.linalg.norm(target - start)
                share = (np.arange(t, end) - t_start) / (t_target - t_start)  # of the time, over 1 beyond the line
                if BALL_DRAG * dist > 1e-6:  # the same share of the distance if the ball barely moves
                    share = np.log1p(np.expm1(BALL_DRAG * dist) * share) / (BALL_DRAG * dist)
                ball[t:end] = start + (target - start) * share[:, None]
            t = end

        scene[:, 0] = ball
    return new_xy.astype(xy.dtype), new_poss


def derive_kinematics(xy: np.ndarray, fps: float) -> np.ndarray:
    """KINEMATICS of scenes that hold positions only, (n, T, N, 2) -> (n, T, N, 6).

    Every feature is a difference to the previous frame, so none reads a later frame: the velocity (the first
    frame repeats the second), its norm as the speed, and the norm of its change as the acceleration (zero on
    the first two frames). PathCRF's rule without the smoothing, its acceleration taken backwards.
    """
    vel = np.diff(xy, axis=1, prepend=xy[:, :1]) * fps
    vel[:, 0] = vel[:, 1]
    speed = np.linalg.norm(vel, axis=-1, keepdims=True)
    accel = np.linalg.norm(np.diff(vel, axis=1, prepend=vel[:, :1]), axis=-1, keepdims=True) * fps
    return np.concatenate([xy, vel, speed, accel], axis=-1)


def observation_mask(task: str, seq_len: int) -> torch.Tensor:
    """Observed frames of a task, (T,) bool: the first OBS_LEN, and for imputation the last one too."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}: expected one of {TASKS}")
    obs_mask = torch.zeros(seq_len, dtype=torch.bool)
    obs_mask[:OBS_LEN] = True
    if task == "imputation":
        obs_mask[-1] = True
    return obs_mask


def has_valid_split(name: str) -> bool:
    """Whether a dataset comes with a validation split of its own."""
    return os.path.exists(f"{DATA_DIRS[name]}/valid.npy")


def held_out(n_scenes: int, valid_rate: float) -> np.ndarray:
    """Training scenes held out as the validation split, (n_scenes,) bool: the same ones at every call."""
    held = np.zeros(n_scenes, dtype=bool)
    held[np.random.default_rng(VALID_SEED).permutation(n_scenes)[: round(n_scenes * valid_rate)]] = True
    return held


ACTION_COLUMNS = ["actor", "target", "certain_actor"]


def action_path(name: str, split: str) -> str:
    """File of the actions of the scenes of a split (datatools.action_guide), there for the datasets it labelled."""
    return f"{DATA_DIRS[name]}/{split}_action.csv"


def load_actions(name: str, split: str) -> torch.Tensor:
    """Actions of the scenes of a split, (n, 3) long: the actor and target slots of the action guide and the actor
    certain from the observation (0 for none)."""
    return torch.from_numpy(pd.read_csv(action_path(name, split))[ACTION_COLUMNS].to_numpy()).long()


class SceneDataset(Dataset):
    """Scenes of {DATA_DIRS[name]}/{split}.npy: scaled features, possessors, the observation mask of the task
    and a guide.

    A dataset without a validation split gets one with valid_rate: that share of the scenes of train.npy, drawn
    at random as the test split of the public benchmark is, and the training split is the rest.

    The features are the positions, with the other KINEMATICS (scaled and clipped) if asked for; a dataset of
    positions only gets them from derive_kinematics. The possessor comes from {split}_poss.npy in a dataset built
    by datatools.preprocess, and from the heuristic otherwise. A dataset labelled by datatools.action_guide has the
    actions of its scenes too (load_actions). The guide is the possessor_sequence of the possessors, or with
    guidance "action" the [actor, target] of the actions.
    The training split is doubled with the 180-degree rotation of every scene, appended after the originals.
    """

    def __init__(
        self,
        name: str,
        split: str,
        task: str = "future",
        kinematics: bool = False,
        valid_rate: float = 0.0,
        guidance: Optional[str] = None,
    ):
        if valid_rate > 0 and has_valid_split(name):
            raise ValueError(f"{name} has a validation split of its own: valid_rate must be 0")
        held = valid_rate > 0 and split in ("train", "valid")
        source = "train" if held else split  # file that holds the scenes of the split
        scenes = np.load(f"{DATA_DIRS[name]}/{source}.npy")  # (n, T, N, C)
        keep = slice(None)  # scenes of the file that belong to the split
        if held:
            keep = held_out(len(scenes), valid_rate) == (split == "valid")
        scenes = scenes[keep]
        n_feats = len(KINEMATICS) if kinematics else 2
        if scenes.shape[-1] < n_feats:
            if task == "imputation":
                raise ValueError("derived kinematics of the observed last frame would read the unobserved one before")
            scenes = derive_kinematics(scenes, FPS[name])

        feats = torch.from_numpy(scenes[..., :n_feats] / np.array(FEAT_SCALES[:n_feats])).float()
        feats[..., 2:] = feats[..., 2:].clamp(-FEAT_CLIP, FEAT_CLIP)
        if split == "train":
            feats = torch.cat([feats, feats * torch.tensor(ROTATION_SIGNS[:n_feats])])
        self.feats = feats  # (n, T, N, n_feats)
        self.xy = feats[..., :2]  # positions divided by XY_SCALE

        self.heuristic_poss = name not in WINDOW_SECONDS
        if self.heuristic_poss:
            self.poss = heuristic_possessor(self.xy * XY_SCALE)  # from the same float32 metres as the official
        else:
            poss = torch.from_numpy(np.load(f"{DATA_DIRS[name]}/{source}_poss.npy")[keep]).long()
            self.poss = torch.cat([poss, poss]) if split == "train" else poss
        self.fps = FPS[name]
        self.actions = None  # (n, 3): actor, target, certain actor
        if not self.heuristic_poss and os.path.exists(action_path(name, source)):
            actions = load_actions(name, source)[keep]
            self.actions = torch.cat([actions, actions]) if split == "train" else actions
        if guidance == "action":
            if self.actions is None:
                raise FileNotFoundError(f"no actions of {name}: python -m datatools.action_guide --dataset {name}")
            self.guide = self.actions[:, :2]  # (n, 2): 0 0 = no guidance
        else:
            self.guide = possessor_sequence(self.poss)  # (n, T): 0 = no further possessor
        self.obs_mask = observation_mask(task, feats.shape[1])

    def __len__(self) -> int:
        return len(self.feats)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """feats (T, N, F) float with the position first, poss (T,) long, obs_mask (T,) bool, guide (T,) or (2,)
        long."""
        return self.feats[idx], self.poss[idx], self.obs_mask, self.guide[idx]
