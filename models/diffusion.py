"""Joint continuous-discrete diffusion of JointDiff (paper Sec. 4.2).

The positions follow a Gaussian diffusion over n_steps steps, the possessor of each frame a multinomial one
(Hoogeboom et al. 2021) over n_disc_steps coarser steps; one network denoises both. Only the unobserved frames
are noised and scored: the network reads the observed ones as a condition (as in CSDI, the base of U2Diff).

A guided model also reads a guide of the scene: the weak-possessor guide (paper Sec. 4.3), or the action at the
end of the observation, [actor, target] (datatools.action_guide). It is trained classifier-free: the guide of a scene is
emptied with probability guide_drop. Sampling takes one pass with the guide it is given; an all-zero guide gives
the unguided completion.

Schedule of the possessor diffusion (the paper does not give its betas):
- resample: the cumulative alphas of the Gaussian schedule at every (n_steps / n_disc_steps)-th step
- quad: its own quadratic schedule between the same two betas
"""

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from datatools.config import KINEMATICS, N_AGENTS
from models.denoiser import JointDenoiser

DISC_SCHEDULES = ("resample", "quad")
GUIDE_DROP = 0.25  # probability of training a guided model on a scene without its guide
EPS = 1e-30  # floor of the probabilities inside logarithms


def quadratic_alpha_bar(n_steps: int, beta_start: float, beta_end: float) -> torch.Tensor:
    """Cumulative alphas of a quadratic beta schedule, (n_steps + 1,) with a leading 1 for step 0."""
    betas = torch.linspace(beta_start**0.5, beta_end**0.5, n_steps, dtype=torch.float64) ** 2
    return torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1 - betas, 0)])


class StepSampler:
    """Loss-aware sampler of the diffusion step (Nichol & Dhariwal 2021): p(s) proportional to sqrt(E[L_s^2])
    over the last HISTORY losses of each step, uniform until every step has that many."""

    HISTORY = 10
    UNIFORM_PROB = 0.001

    def __init__(self, n_steps: int):
        self.history = np.zeros((n_steps, self.HISTORY))
        self.counts = np.zeros(n_steps, dtype=int)

    def probs(self) -> np.ndarray:
        """Sampling probability of the steps 1..n_steps, (n_steps,)."""
        n_steps = len(self.counts)
        if (self.counts < self.HISTORY).any():
            return np.full(n_steps, 1 / n_steps)
        probs = np.sqrt((self.history**2).mean(axis=1))
        return probs / probs.sum() * (1 - self.UNIFORM_PROB) + self.UNIFORM_PROB / n_steps

    def sample(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Steps (B,) in 1..n_steps and the weights (B,) that make a weighted loss estimate its mean over the steps."""
        probs = self.probs()
        idx = np.random.choice(len(probs), size=batch_size, p=probs)
        weights = 1 / (len(probs) * probs[idx])
        return torch.as_tensor(idx + 1, device=device), torch.as_tensor(weights, dtype=torch.float32, device=device)

    def update(self, step: torch.Tensor, loss: torch.Tensor) -> None:
        """Record the unweighted losses (B,) of the sampled steps (B,)."""
        for s, value in zip(step.tolist(), loss.tolist()):
            self.history[s - 1] = np.roll(self.history[s - 1], -1)
            self.history[s - 1, -1] = value
            self.counts[s - 1] = min(self.counts[s - 1] + 1, self.HISTORY)


class JointDiffusion(nn.Module):
    def __init__(
        self,
        denoiser: nn.Module,
        n_steps: int = 50,
        n_disc_steps: int = 10,
        disc_schedule: str = "resample",
        lambda_e: float = 0.1,  # weight of the possessor loss; 0 drops the possessor from the model (w/o joint)
        guide_drop: float = 0.0,  # probability of emptying the guide of a scene in training
        beta_start: float = 1e-4,
        beta_end: float = 0.5,
    ):
        super().__init__()
        if disc_schedule not in DISC_SCHEDULES:
            raise ValueError(f"unknown disc_schedule {disc_schedule!r}: expected one of {DISC_SCHEDULES}")
        if n_steps % n_disc_steps:
            raise ValueError(f"n_steps ({n_steps}) must be a multiple of n_disc_steps ({n_disc_steps})")

        self.denoiser = denoiser
        self.n_steps = n_steps
        self.lambda_e = lambda_e
        self.joint = lambda_e > 0  # whether the possessor is modelled at all
        self.guide_drop = guide_drop

        alpha_bar = quadratic_alpha_bar(n_steps, beta_start, beta_end)
        if disc_schedule == "resample":
            disc_alpha_bar = alpha_bar[:: n_steps // n_disc_steps]
        else:
            disc_alpha_bar = quadratic_alpha_bar(n_disc_steps, beta_start, beta_end)
        disc_step = torch.tensor([math.ceil(s * n_disc_steps / n_steps) for s in range(n_steps + 1)])

        self.register_buffer("alpha_bar", alpha_bar.float(), persistent=False)  # (n_steps + 1,)
        self.register_buffer("disc_alpha_bar", disc_alpha_bar.float(), persistent=False)  # (n_disc_steps + 1,)
        self.register_buffer("disc_step", disc_step, persistent=False)  # (n_steps + 1,): possessor step of each step

    def q_sample(
        self, pos: torch.Tensor, poss: torch.Tensor, step: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Noisy positions (B, T, N, 2) and possessors (B, T) at the steps (B,), with the Gaussian noise added."""
        alpha_bar = self.alpha_bar[step][:, None, None, None]
        noise = torch.randn_like(pos)
        noisy_pos = alpha_bar.sqrt() * pos + (1 - alpha_bar).sqrt() * noise

        keep = torch.rand(poss.shape, device=poss.device) < self.disc_alpha_bar[self.disc_step[step]][:, None]
        noisy_poss = torch.where(keep, poss, torch.randint_like(poss, N_AGENTS))
        return noisy_pos, noisy_poss, noise

    def denoise(
        self,
        noisy_pos: torch.Tensor,
        noisy_poss: torch.Tensor,
        feats: torch.Tensor,
        poss: torch.Tensor,
        obs_mask: torch.Tensor,
        step: torch.Tensor,
        guide: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predicted noise (B, T, N, 2) and log-probabilities of the clean possessor (B, T, N).

        The network sees the noisy positions and possessor on the unobserved frames, the clean features
        (B, T, N, F) and possessor on the observed frames, and the guide (B, L) if it is a guided one.
        """
        obs = obs_mask[:, :, None, None].float()  # (B, T, 1, 1)
        noisy_onehot = F.one_hot(noisy_poss, N_AGENTS).float().unsqueeze(-1) * self.joint  # (B, T, N, 1)
        onehot = F.one_hot(poss, N_AGENTS).float().unsqueeze(-1) * self.joint
        x = [(1 - obs) * noisy_pos, (1 - obs) * noisy_onehot, obs * feats, obs * onehot, obs.expand_as(onehot)]
        pred_noise, logits = self.denoiser(torch.cat(x, -1), step, guide)
        return pred_noise, logits.log_softmax(-1)

    def poss_posterior(
        self, noisy_poss: torch.Tensor, probs: torch.Tensor, k: torch.Tensor, k_prev: torch.Tensor
    ) -> torch.Tensor:
        """q(E_k_prev | E_k, E_0) as probabilities (B, T, N), for a noisy possessor (B, T) at possessor step k (B,)
        and probabilities (B, T, N) of the clean one."""
        alpha = (self.disc_alpha_bar[k] / self.disc_alpha_bar[k_prev])[:, None, None]  # of the steps k_prev -> k
        alpha_bar_prev = self.disc_alpha_bar[k_prev][:, None, None]
        post = (alpha * F.one_hot(noisy_poss, N_AGENTS) + (1 - alpha) / N_AGENTS) * (
            alpha_bar_prev * probs + (1 - alpha_bar_prev) / N_AGENTS
        )
        return post / post.sum(-1, keepdim=True)

    def forward(
        self,
        feats: torch.Tensor,
        poss: torch.Tensor,
        obs_mask: torch.Tensor,
        step: torch.Tensor,
        guide: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Losses of each scene at the steps (B,), averaged over its unobserved frames, each (B,): pos_loss, the
        squared error of the noise; poss_loss, the variational term of the possessor (zero without the joint
        model); loss, their sum weighted by lambda_e.

        feats (B, T, N, F) scaled, the position first; poss (B, T) long; obs_mask (B, T) bool; guide (B, L) long.
        """
        if self.guide_drop > 0:
            dropped = torch.rand(len(guide), 1, device=guide.device) < self.guide_drop
            guide = guide.masked_fill(dropped, 0)
        noisy_pos, noisy_poss, noise = self.q_sample(feats[..., :2], poss, step)
        pred_noise, log_probs = self.denoise(noisy_pos, noisy_poss, feats, poss, obs_mask, step, guide)
        target = (~obs_mask).float()  # (B, T)

        pos_loss = ((pred_noise - noise) ** 2).mean(dim=(2, 3))  # (B, T)
        pos_loss = (pos_loss * target).sum(1) / target.sum(1)
        if not self.joint:
            return {"loss": pos_loss, "pos_loss": pos_loss, "poss_loss": torch.zeros_like(pos_loss)}

        # KL between the true and the predicted posterior of the previous step; at the first step the NLL of E_0
        k = self.disc_step[step]
        true_post = self.poss_posterior(noisy_poss, F.one_hot(poss, N_AGENTS).float(), k, k - 1)
        pred_post = self.poss_posterior(noisy_poss, log_probs.exp(), k, k - 1)
        kl = (true_post * (true_post.clamp_min(EPS).log() - pred_post.clamp_min(EPS).log())).sum(-1)  # (B, T)
        nll = -log_probs.gather(-1, poss.unsqueeze(-1)).squeeze(-1)
        poss_loss = torch.where((k == 1)[:, None], nll, kl)
        poss_loss = (poss_loss * target).sum(1) / target.sum(1)
        return {"loss": pos_loss + self.lambda_e * poss_loss, "pos_loss": pos_loss, "poss_loss": poss_loss}

    @torch.no_grad()
    def sample(
        self,
        feats: torch.Tensor,
        poss: torch.Tensor,
        obs_mask: torch.Tensor,
        guide: Optional[torch.Tensor] = None,
        skip: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """One completion of each scene: positions (B, T, N, 2) and possessors (B, T), observed frames kept.

        DDIM over every skip-th step and step 1 for the positions; the possessor is drawn from its posterior
        whenever its own step decreases, and is the most likely clean one at the end. A guided model follows
        the guide (B, L) in a single conditional pass.
        """
        B, T = poss.shape
        pos = feats[..., :2]
        steps = list(range(self.n_steps, 1, -skip)) + [1]
        noisy_pos = torch.randn_like(pos)
        noisy_poss = torch.randint_like(poss, N_AGENTS)

        for s, s_prev in zip(steps, steps[1:] + [0]):
            step = torch.full((B,), s, device=pos.device)
            pred_noise, log_probs = self.denoise(noisy_pos, noisy_poss, feats, poss, obs_mask, step, guide)

            ratio = (self.alpha_bar[s_prev] / self.alpha_bar[s]).sqrt()
            sigma, sigma_prev = (1 - self.alpha_bar[s]).sqrt(), (1 - self.alpha_bar[s_prev]).sqrt()
            noisy_pos = ratio * noisy_pos + (sigma_prev - ratio * sigma) * pred_noise

            k, k_prev = self.disc_step[step], self.disc_step[torch.full_like(step, s_prev)]
            if s_prev == 0:
                noisy_poss = log_probs.argmax(-1)
            elif k_prev[0] < k[0]:
                post = self.poss_posterior(noisy_poss, log_probs.exp(), k, k_prev)
                noisy_poss = torch.multinomial(post.reshape(B * T, N_AGENTS), 1).reshape(B, T)

        return torch.where(obs_mask[:, :, None, None], pos, noisy_pos), torch.where(obs_mask, poss, noisy_poss)


def guidance_of(args: dict) -> Optional[str]:
    """Guidance of a training run (args.json): "wpg", "action" or None. Runs from before --action have no such key."""
    if args["wpg"]:
        return "wpg"
    return "action" if args.get("action", False) else None


def build_model(args: dict, device: torch.device) -> JointDiffusion:
    """JointDiff from the arguments of a training run (args.json)."""
    guidance = guidance_of(args)
    feat_dim = len(KINEMATICS) if args["kinematics"] else 2
    denoiser = JointDenoiser(
        args["model_dim"],
        args["n_heads"],
        args["n_blocks"],
        feat_dim,
        guidance=guidance,
        social_dim=args["social_dim"],
        team_split=args["team_split"],
        inducing=args["inducing"],
    )
    guide_drop = GUIDE_DROP if guidance else 0.0
    model = JointDiffusion(
        denoiser,
        args["n_steps"],
        args["n_disc_steps"],
        args["disc_schedule"],
        args["lambda_e"],
        guide_drop,
    )
    return model.to(device)
