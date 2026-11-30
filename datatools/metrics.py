"""Benchmark metrics over K generated modes per scene (from metrics.py of the official benchmark).

Every function scores the unobserved frames only and returns one value per scene (per scene and agent for
ADE / FDE); the benchmark numbers are their means over the test split. Final-frame errors are NaN when the
last frame is observed (imputation).
"""

from typing import Dict, Tuple

import torch


def scene_errors(dists: torch.Tensor, obs_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """SADE and SFDE of every mode, each (B, K): dists (B, K, T, N) in metres, obs_mask (B, T) bool."""
    target = (~obs_mask).float()[:, None, :, None]  # (B, 1, T, 1)
    sade = (dists * target).sum(dim=(2, 3)) / (target.sum(dim=(2, 3)) * dists.shape[3])
    sfde = torch.where(~obs_mask[:, -1:], dists[:, :, -1].mean(dim=2), torch.nan)
    return sade, sfde


def compute_sade_sfde(dists: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Scene-level errors, each (B,): dists (B, K, T, N) in metres, obs_mask (B, T) bool."""
    sade, sfde = scene_errors(dists, obs_mask)
    return {
        "sade_min": sade.min(dim=1).values,
        "sade_avg": sade.mean(dim=1),
        "sfde_min": sfde.min(dim=1).values,
        "sfde_avg": sfde.mean(dim=1),
    }


def compute_ade_fde(dists: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Agent-level errors, each (B * N,): dists (B, K, T, N) in metres, obs_mask (B, T) bool."""
    target = (~obs_mask).float()[:, None, :, None]  # (B, 1, T, 1)
    ade = (dists * target).sum(dim=2) / target.sum(dim=2)  # (B, K, N)
    fde = torch.where(~obs_mask[:, -1, None, None], dists[:, :, -1], torch.nan)  # (B, K, N)
    return {
        "ade_min": ade.min(dim=1).values.reshape(-1),
        "ade_avg": ade.mean(dim=1).reshape(-1),
        "fde_min": fde.min(dim=1).values.reshape(-1),
        "fde_avg": fde.mean(dim=1).reshape(-1),
    }


def compute_acc(pred_poss: torch.Tensor, true_poss: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Possessor accuracy over time, each (B,): pred_poss (B, K, T), true_poss (B, T) or one per mode (B, K, T),
    obs_mask (B, T) bool."""
    target = (~obs_mask).float()[:, None, :]  # (B, 1, T)
    if true_poss.dim() == 2:
        true_poss = true_poss[:, None, :]
    correct = (pred_poss == true_poss).float()
    acc = (correct * target).sum(dim=2) / target.sum(dim=2)  # (B, K)
    return {
        "acc_max": acc.max(dim=1).values,
        "acc_avg": acc.mean(dim=1),
        "acc_min": acc.min(dim=1).values,
    }
