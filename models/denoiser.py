"""Denoising network of JointDiff (paper App. B) with LineupFormer's temporal and social modules in its blocks.

Two residual denoising blocks, each a social-temporal block conditioned on the diffusion step: the temporal
module runs over the frames of each agent, then the social module over the agents of each frame. The paper's
Temporal Mamba and Social Transformers stand in the same places. A guided denoiser has CrossGuid between the two.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from datatools.config import N_AGENTS
from models.social import SocialAttention
from models.temporal import PositionalEncoding, TemporalAttention

GUIDANCES = ("wpg", "action")


class CrossGuid(nn.Module):
    """Guidance by a sequence of slots (paper Sec. 4.3): queries over time attend to the slot embeddings of the
    guide, positionally encoded along it.

    - weak-possessor guidance (paper Sec. 4.3.1): the guide is the possessors in their order; the ball attends to
      it, and every player gets the embedding of its slot
    - action guidance (all_agents): the guide is [actor, target], the player on the ball once the observation
      ends and the teammate it passes to or itself for a dribble; every agent attends to it with the embedding of
      its slot added, as all agents attend to the text in the paper's text guidance (Sec. 4.3.2)

    Row 0 of the embedding, the ball's, stands for an empty entry: an all-zero guide is no guidance, as in training
    with the condition dropped.
    """

    def __init__(self, model_dim: int, n_heads: int, all_agents: bool = False):
        super().__init__()
        self.all_agents = all_agents
        self.agent_embed = nn.Embedding(N_AGENTS, model_dim)  # N_emb
        self.pe = PositionalEncoding(model_dim)
        self.attn = nn.MultiheadAttention(model_dim, n_heads, batch_first=True)

    def forward(self, h: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        """h (B, N, T, D), guide (B, L) long -> (B, N, T, D)."""
        keys = self.pe(self.agent_embed(guide))  # (B, L, D)
        if self.all_agents:
            B, N, T, D = h.shape
            h = h + self.agent_embed.weight[:, None, :]
            keys = keys.repeat_interleave(N, dim=0)  # (B * N, L, D)
            update = self.attn(self.pe(h.reshape(B * N, T, D)), keys, keys, need_weights=False)[0]
            return h + update.reshape(B, N, T, D)
        ball = h[:, 0] + self.attn(self.pe(h[:, 0]), keys, keys, need_weights=False)[0]
        players = h[:, 1:] + self.agent_embed.weight[1:, None, :]
        return torch.cat([ball[:, None], players], dim=1)


class SocialTemporalBlock(nn.Module):
    """STB: temporal attention per agent, CrossGuid with a guidance, then social attention per frame, projected back
    to the block width."""

    def __init__(
        self,
        model_dim: int,
        n_heads: int,
        guidance: Optional[str] = None,
        social_dim: int = 128,
        team_split: bool = False,
        inducing: bool = False,
    ):
        super().__init__()
        self.temporal = TemporalAttention(model_dim, n_heads)  # ends in a layer norm, the paper's LN before CrossGuid
        self.cross_guid = CrossGuid(model_dim, n_heads, guidance == "action") if guidance else None
        self.social = SocialAttention(model_dim, social_dim, team_split, inducing)
        self.proj = nn.Linear(2 * model_dim, model_dim)  # no activation: the output is added to the residual stream

    def forward(self, h: torch.Tensor, guide: Optional[torch.Tensor] = None) -> torch.Tensor:
        """h (B, T, N, D), guide (B, L) long -> (B, T, N, D)."""
        B, T, N, D = h.shape
        h = self.temporal(h.transpose(1, 2).reshape(B * N, T, D)).reshape(B, N, T, D)
        if self.cross_guid is not None:
            h = self.cross_guid(h, guide)
        h = h.transpose(1, 2).reshape(B * T, N, D)
        return self.proj(torch.cat([h, self.social(h)], -1)).reshape(B, T, N, D)


class JointDenoiser(nn.Module):
    def __init__(
        self,
        model_dim: int = 256,
        n_heads: int = 8,
        n_blocks: int = 2,
        feat_dim: int = 2,
        guidance: Optional[str] = None,  # of GUIDANCES: the guide the blocks read; None: no guide
        social_dim: int = 128,  # social module: width inside its set encoders
        team_split: bool = False,  # social module: [PPE; FPE] by team, else one set of all agents
        inducing: bool = False,  # social module: ISABs, else SABs
        step_dim: int = 128,
    ):
        super().__init__()
        if guidance is not None and guidance not in GUIDANCES:
            raise ValueError(f"unknown guidance {guidance!r}: expected one of {GUIDANCES} or None")
        self.step_dim = step_dim

        # input: noisy (x, y, possessor), observed (feat_dim features, possessor), observation mask
        self.in_proj = nn.Linear(3 + feat_dim + 2, model_dim)
        self.agent_embed = nn.Parameter(torch.randn(N_AGENTS, model_dim) * 0.02)  # N'_emb: one vector per slot
        self.in_mix = nn.Sequential(nn.Linear(2 * model_dim, model_dim), nn.ReLU())
        self.step_proj = nn.Sequential(nn.Linear(step_dim, step_dim), nn.SiLU())

        self.block_step_projs = nn.ModuleList(nn.Linear(step_dim, model_dim) for _ in range(n_blocks))
        self.blocks = nn.ModuleList(
            SocialTemporalBlock(model_dim, n_heads, guidance, social_dim, team_split, inducing)
            for _ in range(n_blocks)
        )

        self.out_proj = nn.Sequential(nn.Linear(model_dim, model_dim), nn.ReLU())
        self.noise_head = nn.Linear(model_dim, 2)
        self.poss_head = nn.Linear(model_dim, 1)

    def embed_step(self, step: torch.Tensor) -> torch.Tensor:
        """Sinusoidal embedding of the diffusion step: (B,) -> (B, step_dim)."""
        half = self.step_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=step.device) / half)
        angles = step.float()[:, None] * freqs[None, :]
        return torch.cat([angles.sin(), angles.cos()], -1)

    def forward(
        self, x: torch.Tensor, step: torch.Tensor, guide: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """x (B, T, N, feat_dim + 5), step (B,), guide (B, L) long with a guidance (L = 2 for actions) -> noise
        (B, T, N, 2), possessor logits over the agents (B, T, N)."""
        B, T, N, _ = x.shape
        h = self.in_mix(torch.cat([self.in_proj(x), self.agent_embed.expand(B, T, N, -1)], -1))
        step_embed = self.step_proj(self.embed_step(step))
        for step_proj, block in zip(self.block_step_projs, self.blocks):
            h = h + block(h + step_proj(step_embed)[:, None, None, :], guide)
        h = self.out_proj(h)
        return self.noise_head(h), self.poss_head(h).squeeze(-1)
