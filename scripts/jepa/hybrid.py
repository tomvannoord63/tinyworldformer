"""Exps 21 (d), (e) and 22 (b): is the JEPA's routing blocker its target or its predictor, and
which per-patch loss weights let routing be discovered?

Most variants use the pixel model's trunk (learned embedding, one looped block, x + inp before
every pass, a loss after every pass) with a d -> d head, trained with MSE on the JEPA's target:
the frozen zero-layer encoder's latent of the next frame (Exp 18's encoder, from
models/pong_jepa_enc0.pt). 2000 steps, batch 512, lr 1e-3, warmup 500 + cosine over 10k, no QAT,
clip 1.0. Prints attention dest -> source on crossing steps at a few points.

  latent              no weights
  linear              target without the encoder's final RMSNorm (a fixed linear map of the cells)
  plainmse            per-cell MSE onto one-hot cells through the cell head, no ball weight
  ballw41             ball patches (this frame or next) x 41
  destK               the patch holding the ball next frame x (1 + K), e.g. dest40, dest1000
  srcK                the patch the ball leaves x (1 + K)
  srcdestK            both
  srcdest_srcoff750   dest x 1001 always, source x 1001 until step 750
  srcdest_srcon1000   dest x 1001 always, source x 1001 from step 1000
  localwK             1 + K * e_local / mean(e_local), from the frozen local predictor in
                      models/pong_local.pt (scripts/jepa/local_measure.py); no labels
  jepapred_cells      the JEPA's predictor (frozen-encoder input, 4 separate blocks, pos, no delta)
                      with a d -> SUB*V head on pixel_bisect.py's ball_cell_mse target

    python scripts/jepa/hybrid.py latent dest40 localw10
(STEPS=50 for a quick smoke run.)
"""
import math, os, sys, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import attention_to_source, crossing_set, device
from tinyworldformer.games import get
from tinyworldformer.jepa.local import LocalPredictor
from tinyworldformer.jepa.train import Config as JConfig, build, moving_patches
from tinyworldformer.rustexport.qat import ActQuant
from tinyworldformer.training.dataset import Transitions
from tinyworldformer.training.model import Config as PConfig, WorldModel, patchify

STEPS = int(os.environ.get("STEPS", 2000))
dev = device()
g = get("pong")
train = {k: torch.from_numpy(v).to(dev) for k, v in Transitions(Path("data/pong/train.npz")).d.items()}
cgrid, cact, src, dst = crossing_set(dev)

ck = torch.load("models/pong_jepa_enc0.pt", map_location="cpu", weights_only=False)
jc = JConfig(**ck["config"]) if isinstance(ck["config"], dict) else ck["config"]
encoder, _ = build(jc)
encoder.load_state_dict(ck["encoder"])
encoder.to(dev).eval().requires_grad_(False)
_local = None


def local():
    global _local
    if _local is None:
        lk = torch.load("models/pong_local.pt", map_location="cpu")
        _local = LocalPredictor(g.A, lk["d"], lk["hidden"])
        _local.load_state_dict(lk["state"])
        _local.to(dev).eval().requires_grad_(False)
    return _local


def ball_cell_mse(cells, next_grid):
    nxt = patchify(next_grid.long(), g)
    (lo, hi, _), = g.singletons
    is_ball = ((nxt >= lo) & (nxt < hi)).flatten(1)
    has, pos = is_ball.any(1), is_ball.float().argmax(1)
    oh = F.one_hot(nxt, g.V).float()
    ar = torch.arange(len(pos), device=pos.device)
    return F.mse_loss(cells, oh) * g.V + 2 * F.mse_loss(cells.flatten(1, 2)[ar, pos][has], oh.flatten(1, 2)[ar, pos][has]) * g.V


def weights(variant, batch, target, step):
    w = torch.ones(target.shape[:2], device=target.device)
    here = (patchify(batch["grid"].long(), g) >= g.BG).any(-1)  # holds the ball now
    nxt = (patchify(batch["next_grid"].long(), g) >= g.BG).any(-1)  # ... next frame
    leaves = here & ~nxt  # the source on a crossing step
    if variant == "ballw41":
        w = 1 + 40 * moving_patches(batch, g).float()
    elif variant.startswith("srcdest_"):
        src_on = step < 750 if variant == "srcdest_srcoff750" else step >= 1000
        w = 1 + 1000 * nxt.float() + (1000 * leaves.float() if src_on else 0)
    elif variant.startswith("srcdest"):
        w = 1 + float(variant.removeprefix("srcdest")) * (leaves | nxt).float()
    elif variant.startswith("src"):
        w = 1 + float(variant.removeprefix("src")) * leaves.float()
    elif variant.startswith("dest"):
        w = 1 + float(variant.removeprefix("dest")) * nxt.float()
    elif variant.startswith("localw"):
        e = ((local()(encoder(batch["grid"]), batch["action"]) - target) ** 2).sum(-1)
        w = 1 + float(variant.removeprefix("localw")) * e / e.mean()
    return w


def make(variant):
    """-> (fwd(grid, action) for the attention capture, loss(batch, step), params)."""
    if variant == "jepapred_cells":
        _, pred = build(JConfig(**{**vars(jc), "delta": False, "pred_pos": True, "pred_layers": 4}))
        pred.out = nn.Linear(jc.d, g.SUB * g.V)
        pred.to(dev)

        def fwd(grid, action):
            with torch.no_grad():
                z = encoder(grid)
            return pred(z, action).view(len(grid), g.T, g.SUB, g.V)

        return fwd, lambda b, s: ball_cell_mse(fwd(b["grid"], b["action"]), b["next_grid"]), list(pred.parameters())

    m = WorldModel(PConfig(48, 3, 96, 4, "pong")).to(dev)
    head = nn.Linear(48, 48).to(dev)

    def passes(grid, action):
        inp = m.embed(grid, action)
        x = torch.zeros_like(inp)
        for i in range(m.c.loops):
            x = m.block(x + inp, i)
            yield i, m.norm(x)

    def fwd(grid, action):
        return [head(h) for _, h in passes(grid, action)]

    def loss(batch, step):
        if variant == "plainmse":
            oh = F.one_hot(patchify(batch["next_grid"].long(), g), g.V).float()
            return sum(F.mse_loss(m.cell_head(h, i).view(*h.shape[:2], g.SUB, g.V), oh) * g.V
                       for i, h in passes(batch["grid"], batch["action"]))
        with torch.no_grad():
            target = encoder.embed(batch["next_grid"]) if variant == "linear" else encoder(batch["next_grid"])
            w = weights(variant, batch, target, step)
        return sum((((o - target) ** 2).mean(-1) * w).sum() / w.sum() for o in fwd(batch["grid"], batch["action"]))

    return fwd, loss, list(m.parameters()) + list(head.parameters())  # unused heads get no gradient


def run(variant):
    torch.manual_seed(0)
    fwd, loss_fn, params = make(variant)
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 500) * 0.5 * (1 + math.cos(math.pi * s / 10000)))
    ActQuant.enabled = False
    N, t0, line = len(train["action"]), time.time(), []
    for step in range(STEPS + 1):
        if step in (500, 750, 1000, 1500, 2000, STEPS):
            line.append(f"{step}: " + " ".join(f"{a:.2f}" for a in attention_to_source(fwd, cgrid, cact, src, dst)))
        if step == STEPS:
            break
        idx = torch.randint(N, (512,), device=dev)
        loss = loss_fn({k: v[idx] for k, v in train.items()}, step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    print(f"{variant:18s} ({time.time() - t0:.0f}s) attn dest->source per layer/loop | " + " | ".join(line), flush=True)


for v in sys.argv[1:]:
    run(v)
