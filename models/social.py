"""Social module of the denoiser: set attention over the agents of a frame.

With team_split and inducing it is PathCRF's [PPE; FPE], adapted from PPE_FPE of soccertagger@efc6147
(models/lineupformer.py) to the slot order of a scene, ball first: the ball takes the place of the outside nodes,
and every slot is always filled, so there is no mask.
"""

import torch
import torch.nn as nn

from datatools.config import TEAM_SIZE
from set_transformer.model import SetTransformer


class SocialAttention(nn.Module):
    """Equivariant set encoders over the agents of a frame, social_dim wide inside.

    team_split: [PPE; FPE], an encoder within each team (a row-wise layer to the ball) next to one across all
        agents, each half as wide; else the one across all agents alone.
    inducing: the encoders attend through inducing points (two ISABs); else between the agents themselves
        (two SABs).
    """

    def __init__(self, model_dim: int, social_dim: int = 128, team_split: bool = False, inducing: bool = False):
        super().__init__()
        self.team_split = team_split
        out_dim = model_dim // 2 if team_split else model_dim
        if team_split:
            self.ball_enc = nn.Linear(model_dim, out_dim)
            self.team_encs = nn.ModuleList(
                SetTransformer(model_dim, out_dim, "e", inducing, social_dim) for _ in range(2)
            )
        self.fpe_enc = SetTransformer(model_dim, out_dim, "e", inducing, social_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (b, N, model_dim) -> (b, N, model_dim)."""
        if not self.team_split:
            return self.fpe_enc(x)
        ppe = [self.ball_enc(x[:, :1])]
        for k, enc in enumerate(self.team_encs):
            ppe.append(enc(x[:, 1 + k * TEAM_SIZE : 1 + (k + 1) * TEAM_SIZE]))
        return torch.cat([torch.cat(ppe, 1), self.fpe_enc(x)], -1)
