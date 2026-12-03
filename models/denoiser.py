"""Denoising network of JointDiff (paper App. B) with LineupFormer's temporal and social modules in its blocks.

Two residual denoising blocks, each a social-temporal block conditioned on the diffusion step: the temporal
module runs over the frames of each agent, then the social module over the agents of each frame. The paper's
Temporal Mamba and Social Transformers stand in the same places; CrossGuid would sit between the two.
"""

import math
from typing import Tuple

import torch
import torch.nn as nn

from datatools.config import N_AGENTS
from models.social import PPE_FPE
from models.temporal import TemporalAttention


class SocialTemporalBlock(nn.Module):
    """STB: temporal attention per agent, then [PPE; FPE] per frame, projected back to the block width."""

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.temporal = TemporalAttention(dim, n_heads)
        self.social = PPE_FPE(dim, dim // 2)
        self.proj = nn.Linear(2 * dim, dim)  # no activation: the output is added to the residual stream

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """(B, T, N, D) -> (B, T, N, D)."""
        B, T, N, D = h.shape
        h = self.temporal(h.transpose(1, 2).reshape(B * N, T, D))
        h = h.reshape(B, N, T, D).transpose(1, 2).reshape(B * T, N, D)
        return self.proj(torch.cat([h, self.social(h)], -1)).reshape(B, T, N, D)


class JointDenoiser(nn.Module):
    def __init__(self, dim: int = 256, n_heads: int = 8, n_blocks: int = 2, feat_dim: int = 2, step_dim: int = 128):
        super().__init__()
        self.step_dim = step_dim

        # input: noisy (x, y, possessor), observed (feat_dim features, possessor), observation mask
        self.in_proj = nn.Linear(3 + feat_dim + 2, dim)
        self.agent_embed = nn.Parameter(torch.randn(N_AGENTS, dim) * 0.02)  # N'_emb: one vector per slot
        self.in_mix = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU())
        self.step_proj = nn.Sequential(nn.Linear(step_dim, step_dim), nn.SiLU())

        self.block_step_projs = nn.ModuleList(nn.Linear(step_dim, dim) for _ in range(n_blocks))
        self.blocks = nn.ModuleList(SocialTemporalBlock(dim, n_heads) for _ in range(n_blocks))

        self.out_proj = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
        self.noise_head = nn.Linear(dim, 2)
        self.poss_head = nn.Linear(dim, 1)

    def embed_step(self, step: torch.Tensor) -> torch.Tensor:
        """Sinusoidal embedding of the diffusion step: (B,) -> (B, step_dim)."""
        half = self.step_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=step.device) / half)
        angles = step.float()[:, None] * freqs[None, :]
        return torch.cat([angles.sin(), angles.cos()], -1)

    def forward(self, x: torch.Tensor, step: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x (B, T, N, feat_dim + 5), step (B,) -> noise (B, T, N, 2), possessor logits over the agents (B, T, N)."""
        B, T, N, _ = x.shape
        h = self.in_mix(torch.cat([self.in_proj(x), self.agent_embed.expand(B, T, N, -1)], -1))
        step_embed = self.step_proj(self.embed_step(step))
        for step_proj, block in zip(self.block_step_projs, self.blocks):
            h = h + block(h + step_proj(step_embed)[:, None, None, :])
        h = self.out_proj(h)
        return self.noise_head(h), self.poss_head(h).squeeze(-1)
