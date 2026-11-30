# Copied unchanged from soccertagger@efc6147 (set_transformer/blocks.py).

import torch
import torch.nn as nn

from set_transformer.attention import MultiheadAttention


class RFF(nn.Module):
    """
    Row-wise FeedForward layers.
    """

    def __init__(self, d: int) -> None:
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(inplace=True),
            nn.Linear(d, d),
            nn.ReLU(inplace=True),
            nn.Linear(d, d),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Arguments:
            x: a float tensor with shape [b, n, d].
        Returns:
            a float tensor with shape [b, n, d].
        """
        return self.layers(x)


class MAB(nn.Module):
    def __init__(self, d: int, h: int, rff: RFF) -> None:
        """
        Arguments:
            d: an integer, input dimension.
            h: an integer, number of heads.
            rff: a module, row-wise feedforward layers.
                It takes a float tensor with shape [b, n, d] and
                returns a float tensor with the same shape.
        """
        super().__init__()

        self.multihead = MultiheadAttention(d, h)
        self.layer_norm1 = nn.LayerNorm(d)
        self.layer_norm2 = nn.LayerNorm(d)
        self.rff = rff

    def forward(self, x: torch.Tensor, y: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        It is equivariant to permutations of the
        second dimension of tensor x (`n`).

        It is invariant to permutations of the
        second dimension of tensor y (`m`).

        Arguments:
            x: a float tensor with shape [b, n, d].
            y: a float tensor with shape [b, m, d].
            key_mask: an optional bool tensor with shape [b, m]; False rows of y are not attended to.
        Returns:
            a float tensor with shape [b, n, d].
        """
        h = self.layer_norm1(x + self.multihead(x, y, y, key_mask))
        return self.layer_norm2(h + self.rff(h))


class SAB(nn.Module):
    def __init__(self, d: int, h: int, rff: torch.Tensor) -> None:
        super().__init__()
        self.mab = MAB(d, h, rff)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Arguments:
            x: a float tensor with shape [b, n, d].
            mask: an optional bool tensor with shape [b, n], True for real elements. Masked
                elements are never attended to; their own output rows are meaningless.
        Returns:
            a float tensor with shape [b, n, d].
        """
        return self.mab(x, x, key_mask=mask)


class ISAB(nn.Module):
    def __init__(self, d: int, m: int, h: int, rff1: RFF, rff2: RFF) -> None:
        """
        Arguments:
            d: an integer, input dimension.
            m: an integer, number of inducing points.
            h: an integer, number of heads.
            rff1, rff2: modules, row-wise feedforward layers.
                It takes a float tensor with shape [b, n, d] and
                returns a float tensor with the same shape.
        """
        super().__init__()
        self.mab1 = MAB(d, h, rff1)
        self.mab2 = MAB(d, h, rff2)
        self.inducing_points = nn.Parameter(torch.randn(1, m, d))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Arguments:
            x: a float tensor with shape [b, n, d].
            mask: an optional bool tensor with shape [b, n], True for real elements. Only the
                inducing points' attention over x needs it; every inducing point is a valid key.
        Returns:
            a float tensor with shape [b, n, d].
        """
        b = x.size(0)
        p = self.inducing_points
        p = p.repeat([b, 1, 1])  # shape [b, m, d]
        h = self.mab1(p, x, key_mask=mask)  # shape [b, m, d]
        return self.mab2(x, h)


class PMA(nn.Module):
    def __init__(self, d: int, k: int, h: int, rff1: RFF, rff2: RFF) -> None:
        """
        Arguments:
            d: an integer, input dimension.
            k: an integer, number of seed vectors.
            h: an integer, number of heads.
            rff1: a module, row-wise feedforward layers applied to the set before it is pooled.
            rff2: a module, row-wise feedforward layers of the MAB.
                Both take a float tensor with shape [b, n, d] and
                return a float tensor with the same shape.
        """
        super().__init__()
        self.rff = rff1
        self.mab = MAB(d, h, rff2)
        self.seed_vectors = nn.Parameter(torch.randn(1, k, d))

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Arguments:
            z: a float tensor with shape [b, n, d].
            mask: an optional bool tensor with shape [b, n], True for real elements; the seeds
                pool over those only.
        Returns:
            a float tensor with shape [b, k, d].
        """
        b = z.size(0)
        s = self.seed_vectors
        s = s.repeat([b, 1, 1])  # shape [b, k, d]
        return self.mab(s, self.rff(z), key_mask=mask)  # PMA(Z) = MAB(S, rFF(Z)) as in Lee et al. (2019)
