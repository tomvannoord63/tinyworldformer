"""Predictor P: the current latent plus an action -> the predicted next latent.

    z_t (B, T, d), action (B,)  ──►  ẑ_{t+1} (B, T, d)

Stage 1 version: a few ordinary transformer blocks (not looped yet). In stage 2 these become one
`LoopedBlock` applied several times, with a loss after every pass.

The action is added to every token, the same way the pixel world model does it: a learned
vector per action, broadcast over the T patches. Attention then lets each patch use what the
others know (the ball's patch needs to know where the paddle is).
"""

import torch
import torch.nn as nn

from tinyworldformer.games import Game
from tinyworldformer.rustexport import qat
from tinyworldformer.rustexport.qat import LoopedBlock


def local_mask(gh: int, gw: int, radius: int = 1) -> torch.Tensor:
    """(T, T) additive attention bias: 0 where patch j is within `radius` rows and columns of patch
    i (its (2r+1)x(2r+1) neighbourhood, itself included), -inf elsewhere. Patches are row-major,
    as `patchify` lays them out."""
    r, c = torch.arange(gh).repeat_interleave(gw), torch.arange(gw).repeat(gh)
    near = ((r[:, None] - r[None]).abs() <= radius) & ((c[:, None] - c[None]).abs() <= radius)
    return torch.zeros(gh * gw, gh * gw).masked_fill(~near, float("-inf"))


class LocalBlock(LoopedBlock):
    """A LoopedBlock whose attention only sees each patch's neighbourhood (Exp 19). Same parameters
    as LoopedBlock, so the weights are interchangeable; only `attend` differs, by adding `bias`
    to the logits. Kept here rather than in rustexport/qat.py, which the Rust export shares."""

    def __init__(self, d: int, heads: int, ff: int, bias: torch.Tensor):
        super().__init__(d, heads, ff, loops=1)
        self.register_buffer("bias", bias, persistent=False)  # rebuilt from the config, not saved

    def attend(self, x: torch.Tensor, i: int) -> torch.Tensor:
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x), i).chunk(3, -1)
        q, k, v = (a(t, i).view(B, N, self.h, self.dh).transpose(1, 2)
                   for a, t in ((self.qa, q), (self.ka, k), (self.va, v)))
        # qat.softmax_u8 looked up at call time, so rollout.capture_attention still sees it
        p = qat.softmax_u8((q @ k.transpose(-1, -2)) / self.dh**0.5 + self.bias)
        return self.o((p @ v).transpose(1, 2).reshape(B, N, D), i)



class LocalPredictor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(z + action)



class Predictor(nn.Module):
    def __init__(self, n_actions: int, d: int, heads: int, ff: int, layers: int, T: int, delta: bool = False,
                 pos: bool = False, center: bool = False, local: tuple[int, int] | None = None):
        """delta=False: predict the next latent directly (Exp 1-3).
        delta=True: predict the change, ẑ = z + out(...), with `out` zero-initialized so that
        step 0 predicts exactly ẑ = z ("nothing moves") and training only adds the changes.
        `out` still learns: its weight gradient is norm(x) times the error, which isn't zero,
        and once it moves away from zero the blocks behind it get gradients too."""
        super().__init__()
        self.delta, self.center = delta, center
        self.act = nn.Parameter(torch.randn(n_actions, d) * 0.3)
        self.blocks = nn.ModuleList(
            LocalBlock(d, heads, ff, local_mask(*local)) if local else LoopedBlock(d, heads, ff, loops=1)
            for _ in range(layers)
        )
        self.pos = nn.Parameter(torch.randn(T, d) * 0.3) if pos else None  # one per patch
        self.norm = nn.RMSNorm(d, eps=1e-5)
        self.out = nn.Linear(d, d)
        if delta:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """z (B, T, d), action (B,) int -> ẑ (B, T, d).

        TODO (yours):
          1. look up the action vectors: self.act[action.long()] is (B, d); add it to every
             token with [:, None]
          2. run through the blocks: `x = block(x, 0)`
          3. return self.out(self.norm(x))

        Questions to think about:
          - Why a final linear layer? The target is whatever the encoder outputs (possibly
            RMS-normalized); a free linear map lets the predictor match its scale and basis.
          - Should the predictor get its own position vectors? z already carries position
            from the encoder. Does adding them again help? (Exp 15: not on its own; Exp 16
            found attention wasn't working at all, see `center`.)
          - Most cells don't change between frames. Would predicting the *change*
            (return z + delta) be easier? It's a one-line experiment.
        """
        a = self.act[
            action.long()
        ]  # (B, d): the learned vector of each row's recorded action
        x = z - z.mean(1, keepdim=True) if self.center else z  # attention sees the differences between tokens
        x = x + a[:, None]  # (B, 1, d) broadcasts: the same action vector on all T patches
        if self.pos is not None:
            x = x + self.pos  # (T, d) broadcasts over the batch: a fixed position signal per patch
        for block in self.blocks:  # a plain stack; becomes one looped block in stage 2
            x = block(x, 0)
        out = self.out(self.norm(x))  # free linear map into the encoder's latent space
        return z + out if self.delta else out  # delta: only the change is predicted
