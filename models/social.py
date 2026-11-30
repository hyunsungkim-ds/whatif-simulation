"""Social module of the denoiser: PathCRF's [PPE; FPE] set encoders over the agents of a frame.

Adapted from PPE_FPE of soccertagger@efc6147 (models/lineupformer.py) to the slot order of a scene, ball first:
the ball takes the place of the outside nodes, and every slot is always filled, so there is no mask.
"""

import torch
import torch.nn as nn

from datatools.config import TEAM_SIZE
from set_transformer.model import SetTransformer


class PPE_FPE(nn.Module):
    """[PPE; FPE] for every agent of a frame.

    PPE applies an equivariant set encoder within each team (a row-wise layer to the ball),
    FPE one across all agents; both are out_dim wide.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.ball_enc = nn.Linear(in_dim, out_dim)
        self.team_encs = nn.ModuleList(SetTransformer(in_dim, out_dim, embed_type="e") for _ in range(2))
        self.fpe_enc = SetTransformer(in_dim, out_dim, embed_type="e")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (b, N, in_dim) -> (b, N, 2 * out_dim)."""
        ppe = [self.ball_enc(x[:, :1])]
        for k, enc in enumerate(self.team_encs):
            ppe.append(enc(x[:, 1 + k * TEAM_SIZE : 1 + (k + 1) * TEAM_SIZE]))
        return torch.cat([torch.cat(ppe, 1), self.fpe_enc(x)], -1)
