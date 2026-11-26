"""Encoder E: a frame of token ids -> one latent vector per patch.

    grid (B, H, W) uint8  ──►  z (B, T, d)

The input layer is the same as the pixel world model's (`training/model.py: WorldModel.embed`):
a patch's embedding is the sum of one learned vector per cell, with a separate table for each
position inside the patch, plus a learned position vector per patch. There is no action here:
the encoder only describes the frame. The action enters in the predictor.

After the embedding come a few ordinary (not looped) transformer blocks. We reuse
`LoopedBlock` from `rustexport/qat.py` with loops=1 and always call it with loop index 0, so it
is one plain pre-norm block (RMSNorm, attention, RMSNorm, ReLU MLP, both with residuals).
`ActQuant.enabled` stays False, so it runs in float; its quantizers only record ranges.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from tinyworldformer.games import Game
from tinyworldformer.rustexport.qat import LoopedBlock
from tinyworldformer.training.model import patchify


class Encoder(nn.Module):
    def __init__(self, g: Game, d: int, heads: int, ff: int, layers: int):
        super().__init__()
        self.g = g
        self.tok = nn.Parameter(
            torch.randn(g.SUB, g.V, d) * 0.3
        )  # (cell in patch, token id, d)
        self.pos = nn.Parameter(torch.randn(g.T, d) * 0.3)  # one per patch
        self.blocks = nn.ModuleList(
            LoopedBlock(d, heads, ff, loops=1) for _ in range(layers)
        )
        self.norm = nn.RMSNorm(d, eps=1e-5)

    def embed(self, grid: torch.Tensor) -> torch.Tensor:
        """(B, H, W) token ids -> (B, T, d). Same as WorldModel.embed, minus the action."""
        onehot = F.one_hot(patchify(grid.long(), self.g), self.g.V).to(
            self.tok.dtype
        )  # (B, T, SUB, V)
        return torch.einsum("btsv,svd->btd", onehot, self.tok) + self.pos

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        """(B, H, W) token ids -> z (B, T, d).

        TODO (yours):
          1. x = self.embed(grid)
          2. run x through each block: `x = block(x, 0)` (the block adds its own residuals)
          3. return the final norm of x

        Questions to think about:
          - Should the latent be normalized at the end? With RMSNorm every token vector has
            about the same length, so the predictor cannot "cheat" by shrinking everything.
            VICReg's variance term then works on directions, not sizes. Try with and without.
          - The final RMSNorm has a learnable per-dimension weight. Could that weight shrink a
            dimension to 0 and hide collapse from you? (Watch `dead_dims` in the metrics.)
        """
        x = self.embed(grid)  # (B, T, d): one vector per patch
        for block in self.blocks:  # different weights per block (a plain stack, not a loop)
            x = block(x, 0)  # x + attention(x), then + MLP(x); 0 = the only loop index
        return self.norm(x)  # every token vector to RMS ~1
