"""Shared pieces for the Pong routing diagnostics (Exps 17-22). Run the scripts from the repo root.

`crossing_set` picks held-out crossing steps (the ball moves into another patch, with no random
event and no change of heading) and their source and destination patches. `attention_to_source`
runs a forward pass while capturing every softmax_u8 call (the attention maps of LoopedBlock and
LocalBlock), and returns the best head's mean attention from destination to source per call.
"""
from pathlib import Path

import numpy as np
import torch

from tinyworldformer.jepa import probes as P
from tinyworldformer.rustexport import qat
from tinyworldformer.training.dataset import Transitions


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def crossing_set(dev: str, n_frames: int = 3000, max_steps: int = 512, path: str = "data/pong/val.npz"):
    """-> grid (N, H, W), action (N,), src (N,), dst (N,) on `dev` (patches are 4x4, 8 per row)."""
    val = Transitions(Path(path)).d
    y0, ok0 = P.targets("pong", val["grid"][:n_frames])
    y1, ok1 = P.targets("pong", val["next_grid"][:n_frames])
    cross = (ok0 & ok1 & ~val["random"][:n_frames]
             & ((y0["ball_x"] // 4 != y1["ball_x"] // 4) | (y0["ball_y"] // 4 != y1["ball_y"] // 4))
             & (y0["ball_dx"] == y1["ball_dx"]) & (y0["ball_dy"] == y1["ball_dy"]))
    i = np.flatnonzero(cross)[:max_steps]
    src = torch.from_numpy((y0["ball_y"][i] // 4) * 8 + y0["ball_x"][i] // 4)
    dst = torch.from_numpy((y1["ball_y"][i] // 4) * 8 + y1["ball_x"][i] // 4)
    return (torch.from_numpy(val["grid"][i]).to(dev), torch.from_numpy(val["action"][i]).to(dev), src, dst)


@torch.no_grad()
def attention_maps(fwd, grid, action) -> list[torch.Tensor]:
    """Every attention map (B, heads, T, T) computed during fwd(grid, action), in call order."""
    maps, orig = [], qat.softmax_u8

    def grab(logits):
        p = orig(logits)
        maps.append(p.cpu())
        return p

    qat.softmax_u8 = grab
    try:
        fwd(grid, action)
    finally:
        qat.softmax_u8 = orig
    return maps


def attention_to_source(fwd, grid, action, src, dst) -> list[float]:
    """Per attention call (layer or loop): mean over steps of the best head's weight dest -> source."""
    ar = torch.arange(len(src))
    return [a[ar, :, dst, src].max(1).values.mean().item() for a in attention_maps(fwd, grid, action)]
