"""Exp 22 (a): does the local predictor's error separate destinations from sources?

Trains LocalPredictor on the frozen zero-layer encoder (Exp 18's) for 3000 steps, then compares its
per-patch error with copy's (ẑ = z) on held-out frames, by kind of patch. Saves models/pong_local.pt.

    python scripts/jepa/local_measure.py [STEPS [HIDDEN]]     (Exp 22 (a) used 20000 384)
"""
import math, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from tinyworldformer.training.model import patchify
from tinyworldformer.training.dataset import Transitions
from tinyworldformer.jepa.train import build, Config
from tinyworldformer.jepa.local import LocalPredictor
from tinyworldformer.games import get

dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)
g = get("pong")
ck = torch.load("models/pong_jepa_enc0.pt", map_location="cpu", weights_only=False)
jc = Config(**ck["config"]) if isinstance(ck["config"], dict) else ck["config"]
enc, _ = build(jc)
enc.load_state_dict(ck["encoder"]); enc.to(dev).eval().requires_grad_(False)
train = {k: torch.from_numpy(v).to(dev) for k, v in Transitions(Path("data/pong/train.npz")).d.items()}
val = {k: torch.from_numpy(v[:8000]).to(dev) for k, v in Transitions(Path("data/pong/val.npz")).d.items()}

import sys
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
HID = int(sys.argv[2]) if len(sys.argv) > 2 else 96
local = LocalPredictor(g.A, jc.d, HID).to(dev)
opt = torch.optim.AdamW(local.parameters(), lr=1e-3, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 300) * 0.5 * (1 + math.cos(math.pi * s / steps)))
N, t0 = len(train["action"]), time.time()
for step in range(steps):
    idx = torch.randint(N, (512,), device=dev)
    with torch.no_grad():
        z, zn = enc(train["grid"][idx]), enc(train["next_grid"][idx])
    loss = F.mse_loss(local(z, train["action"][idx]), zn)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if step % 5000 == 0:
        print(f"step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)

with torch.no_grad():
    z, zn = enc(val["grid"]), enc(val["next_grid"])
    e_loc = ((local(z, val["action"]) - zn) ** 2).sum(-1)  # (B, T)
    e_copy = ((z - zn) ** 2).sum(-1)
here = (patchify(val["grid"].long(), g) >= g.BG).any(-1)  # patch holds the ball now
nxt = (patchify(val["next_grid"].long(), g) >= g.BG).any(-1)  # ... in the next frame
ok = ~val["random"][:, None]  # leave out steps after a random event (serve, reset)
kinds = {
    "source (ball leaves)": here & ~nxt,
    "destination (ball arrives)": ~here & nxt,
    "ball stays in patch": here & nxt,
    "other changed patch": ~here & ~nxt & (e_copy > 1e-4),
    "unchanged patch": ~here & ~nxt & (e_copy <= 1e-4),
}
total = (e_loc * ok).sum()
print(f"\n{'kind':28s} {'share':>7s} {'copy err':>9s} {'local err':>10s} {'local/copy':>11s} {'share of local err':>19s}")
for name, m in kinds.items():
    m = m & ok
    print(f"{name:28s} {m.float().mean():7.3f} {e_copy[m].mean():9.3f} {e_loc[m].mean():10.3f} "
          f"{(e_loc[m].mean() / e_copy[m].mean().clamp_min(1e-9)):11.2f} {(e_loc[m].sum() / total):19.2f}")
torch.save({"state": local.state_dict(), "d": jc.d, "hidden": HID}, "models/pong_local.pt")
print("saved models/pong_local.pt")
