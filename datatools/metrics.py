"""Metrics over K generated modes per scene: those of the official benchmark (from its metrics.py) and the realism
of the ball.

Every compute_* function scores the unobserved frames only and returns one value per scene (per scene and agent for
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


def possessor_accuracy(pred_poss: torch.Tensor, true_poss: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
    """Possessor accuracy of every mode over time, (B, K): pred_poss (B, K, T), true_poss (B, T) or one per mode
    (B, K, T), obs_mask (B, T) bool."""
    target = (~obs_mask).float()[:, None, :]  # (B, 1, T)
    if true_poss.dim() == 2:
        true_poss = true_poss[:, None, :]
    correct = (pred_poss == true_poss).float()
    return (correct * target).sum(dim=2) / target.sum(dim=2)


def compute_acc(pred_poss: torch.Tensor, true_poss: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Possessor accuracy over time, each (B,): arguments as of possessor_accuracy."""
    acc = possessor_accuracy(pred_poss, true_poss, obs_mask)
    return {
        "acc_max": acc.max(dim=1).values,
        "acc_avg": acc.mean(dim=1),
        "acc_min": acc.min(dim=1).values,
    }


def compute_ball(pos: torch.Tensor, heuristic_poss: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Realism of the ball among the players, each (B,), averaged over the modes: pos (B, K, T, N, 2) in metres with
    the ball first, heuristic_poss (B, K, T) the possessor by the distance rule, obs_mask (B, T) bool.

    real_loss: the reality loss of ballradar, tanh of the angle the ball turns by at a frame times its distance to
        the nearest player; the first and the last frame have no turn and are left out.
    free_ball: share of the frames at which the ball has no possessor by the distance rule.
    """
    ball, players = pos[..., 0, :], pos[..., 1:, :]
    vel = ball[:, :, 1:] - ball[:, :, :-1]  # (B, K, T - 1, 2): vel[t - 1] arrives at frame t
    vel_in, vel_out = vel[:, :, :-1], vel[:, :, 1:]  # around the frames 1 .. T - 2
    speeds = vel_in.norm(dim=-1) * vel_out.norm(dim=-1)
    cos = (vel_in * vel_out).sum(dim=-1) / speeds.clamp_min(1e-12)
    turn = torch.where(speeds > 1e-12, torch.arccos(cos.clamp(-1, 1)), 0.0)  # a ball at rest does not turn
    nearest = torch.linalg.norm(players - ball[..., None, :], dim=-1).min(dim=-1).values  # (B, K, T)

    target = (~obs_mask).float()[:, None, :]  # (B, 1, T)
    inner = target[:, :, 1:-1]
    real_loss = (torch.tanh(turn) * nearest[:, :, 1:-1] * inner).sum(dim=2) / inner.sum(dim=2)  # (B, K)
    free_ball = ((heuristic_poss == 0).float() * target).sum(dim=2) / target.sum(dim=2)
    return {"real_loss_avg": real_loss.mean(dim=1), "free_ball_avg": free_ball.mean(dim=1)}
