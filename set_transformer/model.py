# Copied from soccertagger@efc6147 (set_transformer/model.py); added: an encoder of SABs (inducing=False) and
# the width of the blocks as an argument (hidden_dim).

import torch
import torch.nn as nn

from set_transformer.blocks import ISAB, PMA, RFF, SAB


class SetTransformer(nn.Module):
    def __init__(self, in_dim, out_dim=None, embed_type="invariant", inducing=True, hidden_dim=128):
        """
        Arguments:
            in_dim: an integer.
            out_dim: an integer.
            embed_type: a string, either "invariant" or "equivariant".
            inducing: a bool, whether the encoder attends through inducing points (ISAB)
                or between the elements themselves (SAB).
            hidden_dim: an integer, width of the blocks (a multiple of the 4 heads).
        """
        super().__init__()

        d = hidden_dim
        m = 16  # number of inducing points
        h = 4  # number of heads
        k = 4  # number of seed vectors
        self.embed_type = embed_type

        self.embed = nn.Sequential(nn.Linear(in_dim, d), nn.ReLU(inplace=True))
        # ModuleLists rather than nn.Sequential so that the element mask can be passed to every block
        if inducing:
            self.encoder = nn.ModuleList([ISAB(d, m, h, RFF(d), RFF(d)), ISAB(d, m, h, RFF(d), RFF(d))])
        else:
            self.encoder = nn.ModuleList([SAB(d, h, RFF(d)), SAB(d, h, RFF(d))])
        if self.embed_type.startswith("i"):  # invariant
            self.decoder = nn.ModuleList([PMA(d, k, h, RFF(d), RFF(d)), SAB(d, h, RFF(d))])
            self.predictor = nn.Linear(k * d, out_dim)
        else:  # self.embed_type.startswith("e"):  # equivariant
            self.predictor = nn.Linear(d, out_dim)

        def weights_init(m):
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        self.apply(weights_init)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Arguments:
            x: a float tensor with shape [b, n, in_dim].
            mask: an optional bool tensor with shape [b, n], True for real elements. Masked
                elements are excluded from every attention (ISAB inducing points, PMA seeds);
                in the equivariant case their output rows are undefined and must be ignored.
        Returns:
            if embed_type is "invariant", returns a float tensor with shape [b, out_dim].
            if embed_type is "equivariant", returns a float tensor with shape [b, n, out_dim].
        """

        x_enc = self.embed(x)  # shape [b, n, d]
        for block in self.encoder:
            x_enc = block(x_enc, mask)  # shape [b, n, d]

        if self.embed_type.startswith("i"):  # invariant
            x_dec = self.decoder[0](x_enc, mask)  # PMA pools the real elements only: shape [b, k, d]
            x_dec = self.decoder[1](x_dec)  # SAB over the k seeds
            b, k, d = x_dec.shape
            return self.predictor(x_dec.view(b, k * d))

        else:  # elif self.embed_type.startswith("e"):  # equivariant
            return self.predictor(x_enc)
