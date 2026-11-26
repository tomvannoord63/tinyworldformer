"""Attention of a pixel world model on Pong crossing steps (Exps 17, 21): per loop, the best head's
weight from the destination patch to the source patch, the mean over heads, and the entropy.

    python scripts/jepa/attn_pixel.py models/pong_wm.pt models/pong_wm_short_*.pt
"""
import sys

import numpy as np
import torch

from common import attention_maps, crossing_set
from tinyworldformer.training.model import Config, WorldModel

grid, action, src, dst = crossing_set("cpu")
ar = torch.arange(len(src))
for path in sys.argv[1:] or ["models/pong_wm.pt"]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = WorldModel(Config(**ck["config"]))
    m.load_state_dict(ck["state"])
    m.eval()
    print(f"{path}, {len(src)} crossing steps")
    for L, a in enumerate(attention_maps(m, grid, action)):
        w = a[ar, :, dst, src]
        ent = -(a * a.clamp_min(1e-9).log()).sum(-1).mean().item()
        print(f"  loop {L}: attn dest->source best head {w.max(1).values.mean():.3f} (mean {w.mean():.3f}), "
              f"max weight {a.amax(-1).mean():.3f}, entropy {ent:.2f} (uniform {np.log(a.shape[-1]):.2f})")
