# Copied unchanged from soccertagger@efc6147 (models/temporal.py).

"""The temporal module that every stage shares (paper Eq. 4): SAB(SAB(h + PE))"""

import math

import torch
import torch.nn as nn

from set_transformer.blocks import RFF, SAB


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al. 2017) added to batch-first (B, T, D) sequences."""

    def __init__(self, d_model: int, dropout: float = 0.0, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)[:, : d_model // 2]
        self.register_buffer("pe", pe, persistent=False)  # a function of the shape alone, so not saved

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, T, D) -> (B, T, D)."""
        return self.dropout(x + self.pe[: x.size(1)])


class TemporalAttention(nn.Module):
    """Temporal module SAB(SAB(h + PE)) over the time steps of each sequence of a batch."""

    def __init__(self, d: int, n_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.pe = PositionalEncoding(d, dropout)
        self.sabs = nn.ModuleList([SAB(d, n_heads, RFF(d)), SAB(d, n_heads, RFF(d))])

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """(B, T, D) -> (B, T, D)."""
        h = self.pe(h)
        for sab in self.sabs:
            h = sab(h)
        return h
