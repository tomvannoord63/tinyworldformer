"""Exp 21 (b): which part of the pixel model lets it escape the routing plateau?

Trains the pixel world model (d 48, heads 3, ff 96, loops 4; batch 512, lr 1e-3, warmup 500 +
cosine over 10k, no QAT, clip 1.0) for 2000 steps with one change at a time, and prints the
attention dest -> source on crossing steps at a few points.

  base           as trained (training/train.py's loss, with its singleton term for the ball)
  frozen_embed   tok and pos stay at their random init
  last_loop      loss after the last pass only
  no_readd       input added once, not before every pass
  plain_ce       per-cell cross-entropy on every cell, the ball an ordinary token; no singleton term
  ball_cell      plain_ce + 2 x the CE of the ball's next cell over the V tokens, per frame
  ball_cell_mse  ball_cell with MSE onto one-hot targets instead of CE

    python scripts/jepa/pixel_bisect.py base plain_ce ball_cell ...
(STEPS=50 for a quick smoke run.)
"""
import math, os, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import attention_to_source, crossing_set, device
from tinyworldformer.rustexport.qat import ActQuant
from tinyworldformer.training.dataset import Transitions
from tinyworldformer.training.model import Config, WorldModel, patchify
from tinyworldformer.training.train import losses

STEPS = int(os.environ.get("STEPS", 2000))
dev = device()
train = {k: torch.from_numpy(v).to(dev) for k, v in Transitions(Path("data/pong/train.npz")).d.items()}
cgrid, cact, src, dst = crossing_set(dev)


def plain_ce(model, batch, *_, **__):
    nxt = patchify(batch["next_grid"].long(), model.g)
    return sum(F.cross_entropy(cells.flatten(0, 2), nxt.flatten()) for cells, _ in model(batch["grid"], batch["action"]))


def _ball(model, batch):
    g = model.g
    nxt = patchify(batch["next_grid"].long(), g)  # (B, T, SUB)
    (lo, hi, _), = g.singletons
    is_ball = ((nxt >= lo) & (nxt < hi)).flatten(1)
    return nxt, is_ball.any(1), is_ball.float().argmax(1)


def ball_cell(model, batch, *_, **__):
    nxt, has, pos = _ball(model, batch)
    ar, total = torch.arange(len(pos), device=pos.device), 0.0
    for cells, _ in model(batch["grid"], batch["action"]):
        total = total + F.cross_entropy(cells.flatten(0, 2), nxt.flatten())
        at_ball = cells.flatten(1, 2)[ar, pos]  # (B, V): the logits of the ball's next cell
        total = total + 2 * F.cross_entropy(at_ball[has], nxt.flatten(1)[ar, pos][has])
    return total


def ball_cell_mse(model, batch, *_, **__):
    nxt, has, pos = _ball(model, batch)
    V, ar, total = model.g.V, torch.arange(len(pos), device=pos.device), 0.0
    oh = F.one_hot(nxt, V).float()
    for cells, _ in model(batch["grid"], batch["action"]):
        total = total + F.mse_loss(cells, oh) * V  # summed over tokens, averaged over cells
        total = total + 2 * F.mse_loss(cells.flatten(1, 2)[ar, pos][has], oh.flatten(1, 2)[ar, pos][has]) * V
    return total


def run(variant: str):
    torch.manual_seed(0)
    model = WorldModel(Config(48, 3, 96, 4, "pong")).to(dev)
    loss_fn = {"plain_ce": plain_ce, "ball_cell": ball_cell, "ball_cell_mse": ball_cell_mse}.get(variant, losses)
    if variant == "frozen_embed":
        model.tok.requires_grad_(False)
        model.pos.requires_grad_(False)
    if variant in ("last_loop", "no_readd"):
        full = model.forward

        def fwd(grid, action, loops=None):
            if variant == "last_loop":
                return full(grid, action, loops)[-1:]
            x = model.embed(grid, action)  # added once
            for i in range(model.c.loops):
                x = model.block(x, i)
            h = model.norm(x)
            return [(model.cell_head(h, i).view(*h.shape[:2], model.g.SUB, model.g.V), model.reward_head(h.mean(1), i))]

        model.forward = fwd
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 500) * 0.5 * (1 + math.cos(math.pi * s / 10000)))
    ActQuant.enabled = False
    N, t0, line = len(train["action"]), time.time(), []
    for step in range(STEPS + 1):
        if step in (500, 750, 1000, 1500, 2000, STEPS):
            model.eval()
            line.append(f"{step}: " + " ".join(f"{a:.2f}" for a in attention_to_source(model, cgrid, cact, src, dst)))
            model.train()
        if step == STEPS:
            break
        idx = torch.randint(N, (512,), device=dev)
        loss = loss_fn(model, {k: v[idx] for k, v in train.items()}, 5.0, 3.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    print(f"{variant:13s} ({time.time() - t0:.0f}s) attn dest->source per loop | " + " | ".join(line), flush=True)


for v in sys.argv[1:] or ["base"]:
    run(v)
