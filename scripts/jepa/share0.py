"""Exp 21 (b): where is the JEPA's loss at step 0? With --delta and a zero-initialized `out`, the
prediction is copy, so the loss per patch is ||z_next - z||^2. How much of it is on the ball?

    python scripts/jepa/share0.py [models/pong_jepa_enc0.pt]
"""
import sys
from pathlib import Path

import torch

from tinyworldformer.games import get
from tinyworldformer.jepa.train import Config, build, moving_patches
from tinyworldformer.training.dataset import Transitions

ck = torch.load(sys.argv[1] if len(sys.argv) > 1 else "models/pong_jepa_enc0.pt", map_location="cpu", weights_only=False)
c = Config(**ck["config"]) if isinstance(ck["config"], dict) else ck["config"]
enc, _ = build(c)
enc.load_state_dict(ck["encoder"])
enc.eval()
d = Transitions(Path("data/pong/val.npz")).d
b = {k: torch.from_numpy(v[:4000]) for k, v in d.items()}
g = get("pong")
with torch.no_grad():
    e = ((enc(b["next_grid"]) - enc(b["grid"])) ** 2).sum(-1)  # (B, T)
ball = moving_patches(b, g)
print(f"step-0 loss share in ball patches (source or destination): {(e * ball).sum() / e.sum():.2f}")
print(f"ball patches are {ball.float().mean():.3f} of all patches")
print(f"per-patch error: ball patch {e[ball].mean():.2f}, other changed patch {e[~ball & (e > 1e-6)].mean():.2f}, "
      f"changed non-ball patches per frame {(~ball & (e > 1e-6)).float().sum(1).mean():.1f}")
