"""Stage 1: train a minimal JEPA world model (plain predictor, one-step loss, VICReg).

    python -m tinyworldformer.jepa.train --data data/pong --out models/pong_jepa.pt

One training step:

    grid ───────► E ──► z ──────────┬──► P(z, action) ──► ẑ ──┐
                                    │                         ├─ prediction_loss
    next_grid ──► E ──► z_next ─────┼─────────── (detached) ──┘
                                    └──► vicreg(z) ── variance + covariance

With --rollout-k K (stage 3), each step also trains on K-step rollouts, where the predictor is
fed its own output (see rollout_loss).

What gets printed:
  every --log-every steps    the loss parts and collapse_metrics of z (see losses.py)
  every --probe-every steps  the linear probe table (see probes.py). Step 0 is the
                             random-encoder baseline. For games in rollout.CROSSING (Pong),
                             also one line on patch crossings: the ball's accuracy when it
                             crosses into the next patch, the destination patch's error, and how
                             much attention it pays the source patch (Exps 14-19)
  at the end                 the rollout evaluation at horizons 1, 2, 4, 8 (see rollout.py)
"""

import argparse
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from tinyworldformer.games import get
from tinyworldformer.jepa.encoder import Encoder
from tinyworldformer.jepa.losses import collapse_metrics, frame_share, prediction_loss, vicreg, vicreg_view, vs_copy
from tinyworldformer.training.model import patchify
from tinyworldformer.jepa.local import LocalPredictor, local_weight, train_local
from tinyworldformer.jepa.predictor import Predictor
from tinyworldformer.jepa.probes import ProbeSet, fmt
from tinyworldformer.jepa.windows import windows
from tinyworldformer.training.dataset import Transitions
from tinyworldformer.training.train import check_loss, pick_device, to_device


@dataclass
class Config:
    game: str = "pong"
    d: int = 48
    heads: int = 3
    ff: int = 96
    enc_layers: int = 2
    pred_layers: int = 2
    delta: bool = False  # predictor predicts the change (ẑ = z + ...); older checkpoints: False
    pred_pos: bool = False  # predictor has its own position vectors (Exp 15); older checkpoints: False
    pred_center: bool = False  # predictor centers its input tokens (Exp 17); older checkpoints: False
    pred_local: bool = False  # predictor attends only to each patch's 3x3 neighbourhood (Exp 19)


@dataclass
class Weights:
    """Starting points from the VICReg paper (sim 25, var 25, cov 1); expect to tune them."""

    pred: float = 25.0
    var: float = 25.0
    cov: float = 1.0


def build(c: Config) -> tuple[Encoder, Predictor]:
    g = get(c.game)
    return (Encoder(g, c.d, c.heads, c.ff, c.enc_layers),
            Predictor(g.A, c.d, c.heads, c.ff, c.pred_layers, g.T, c.delta, c.pred_pos,
                      c.pred_center, (g.GH, g.GW) if c.pred_local else None))


def moving_patches(batch: dict[str, torch.Tensor], g) -> torch.Tensor:
    """(B, T) bool: patches holding one of the game's singleton objects (Pong: the ball; Flappy:
    the bird and the gap marker) in this frame or the next. `Game.singletons` is the same list
    the pixel decoder uses to place each object exactly once."""
    lo = g.BG  # every token id from here up belongs to a singleton group
    hit = (batch["grid"].long() >= lo) | (batch["next_grid"].long() >= lo)
    return patchify(hit.long(), g).any(-1)


def jepa_losses(encoder: Encoder, predictor: Predictor, batch: dict[str, torch.Tensor], w: Weights,
                vicreg_on: str = "tokens", pred_loss: str = "mse", local: LocalPredictor | None = None,
                local_w: float = 0.0) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    """One batch -> (total loss, {"pred", "var", "cov"} parts, z for the metrics).

    TODO (yours):
      1. z      = encoder(batch["grid"])                       (B, T, d)
      2. z_next = encoder(batch["next_grid"])                  the target
      3. z_hat  = predictor(z, batch["action"])
      4. lp     = prediction_loss(z_hat, z_next)               (detaches the target)
      5. lv, lc = vicreg(z.flatten(0, 1))                      over all B*T token vectors
      6. total  = w.pred * lp + w.var * lv + w.cov * lc
      return total, {"pred": lp, "var": lv, "cov": lc}, z

    Questions to think about:
      - Step 2 builds a graph you then detach. Would `with torch.no_grad():` be the same?
        (Same result, less memory. Why is that true here, and when would it stop being true?)
      - Encoding grid and next_grid in one call, encoder(torch.cat([...])), is faster. Does it
        change anything? (Not here: no batch norm. It would with BatchNorm.)
      - Should vicreg also see z_next? z_hat?
      - Rows where batch["random"] is True can't be predicted. Train on them, or mask them
        out of the prediction loss?
    """
    z = encoder(batch["grid"])  # 1. this frame          (B, T, d)
    z_next = encoder(batch["next_grid"])  # 2. the next frame: the target (detached in step 4)
    z_hat = predictor(z, batch["action"])  # 3. the prediction from this frame + the button
    pw = local_weight(local, z, batch["action"], z_next, local_w) if local is not None else None  # Exp 22
    lp = prediction_loss(z_hat, z_next, pred_loss, weight=pw)  # 4. how far off, in latent space
    lv, lc = vicreg(vicreg_view(z, vicreg_on))  # 5. anti-collapse: all B*T tokens, or B pooled frames
    total = w.pred * lp + w.var * lv + w.cov * lc  # 6. weighted sum
    return total, {"pred": lp, "var": lv, "cov": lc}, z


def rollout_loss(encoder: Encoder, predictor: Predictor, train: dict[str, torch.Tensor], starts: torch.Tensor,
                 k: int, batch_size: int, pred_loss: str, device: str, local: LocalPredictor | None = None,
                 local_w: float = 0.0) -> torch.Tensor:
    """Stage 3: the prediction loss on the predictor's own outputs.

        z_0 = E(frame_0)
        ẑ_1 = P(z_0, a_0)   ẑ_2 = P(ẑ_1, a_1)   ...   ẑ_k = P(ẑ_{k-1}, a_{k-1})
        loss = mean over j of prediction_loss(ẑ_j, E(frame_j))

    The one-step loss only ever shows the predictor *real* latents. Here it has to handle its
    own predictions, so a ẑ that drifts away from the form of real latents costs loss at the
    later steps (Exp 13: the ball left real-latent form within 2-4 steps).

    `starts` are window start rows (from windows.windows) on the same rows as `train`. The
    gradient flows through the whole chain (backpropagation through time), so step 1 learns to
    produce outputs that step 2 can use. The targets are encoded under no_grad: prediction_loss
    detaches them anyway, so this only saves memory.

    With `local` (Exp 22), step j's loss is weighted per patch by the local predictor's error on the
    real transition j -> j+1: which patches need context doesn't depend on the predictor's drift."""
    s = starts[torch.randint(len(starts), (batch_size,), device=starts.device)]
    z = encoder(train["grid"][s].to(device))
    losses = []
    for j in range(k):
        z = predictor(z, train["action"][s + j].to(device))  # its own output from step 2 on
        with torch.no_grad():
            target = encoder(train["next_grid"][s + j].to(device))  # the true frame j+1 steps on
            pw = None
            if local is not None:
                pw = local_weight(local, encoder(train["grid"][s + j].to(device)),
                                  train["action"][s + j].to(device), target, local_w)
        losses.append(prediction_loss(z, target, pred_loss, weight=pw))
    return torch.stack(losses).mean()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/pong"))
    p.add_argument("--out", type=Path, default=Path("models/pong_jepa.pt"))
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d", type=int, default=48)
    p.add_argument("--heads", type=int, default=3)
    p.add_argument("--ff", type=int, default=96)
    p.add_argument("--enc-layers", type=int, default=2)
    p.add_argument("--pred-layers", type=int, default=2)
    p.add_argument("--delta", action="store_true", help="predictor predicts the change: ẑ = z + ... (Exp 7)")
    p.add_argument("--freeze-encoder", action="store_true",
                   help="keep the random encoder fixed and train only the predictor (Exp 9); turns VICReg off")
    p.add_argument("--init", type=Path, default=None,
                   help="start from this checkpoint's encoder and predictor; its config (sizes, delta) wins over the flags")
    p.add_argument("--enc-lr-scale", type=float, default=1.0,
                   help="encoder learning rate = lr x this (e.g. 0.1: the encoder changes slowly)")
    p.add_argument("--pred-w", type=float, default=Weights.pred)
    p.add_argument("--var-w", type=float, default=Weights.var, help="0 with --cov-w 0: watch it collapse")
    p.add_argument("--cov-w", type=float, default=Weights.cov)
    p.add_argument("--pred-loss", choices=("mse", "smooth_l1", "standardized"), default="mse",
                   help="standardized: each feature's error divided by its variance across the batch (Exp 12)")
    p.add_argument("--vicreg-on", choices=("tokens", "pooled"), default="tokens",
                   help="VICReg over every token vector (Exp 1) or one mean vector per frame (Exp 3)")
    p.add_argument("--rollout-k", type=int, default=0,
                   help="also train on k-step rollouts of the predictor's own outputs (stage 3; 0 = off)")
    p.add_argument("--rollout-w", type=float, default=1.0, help="weight of the rollout loss, relative to --pred-w")
    p.add_argument("--rollout-batch", type=int, default=128, help="windows per step for the rollout loss")
    p.add_argument("--no-rollout-eval", action="store_true", help="skip the rollout evaluation at the end")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--probe-every", type=int, default=2000)
    p.add_argument("--pred-pos", action="store_true", help="predictor gets its own position vectors (Exp 15)")
    p.add_argument("--pred-center", action="store_true",
                   help="predictor subtracts the frame's mean token from its input (Exp 17)")
    p.add_argument("--pred-local", action="store_true",
                   help="predictor attends only to each patch's 3x3 neighbourhood of patches (Exp 19)")
    p.add_argument("--local-w", type=float, default=0.0,
                   help="weight the prediction loss per patch by 1 + K x a local (no-attention) predictor's "
                        "error, normalized: emphasis where a patch's future needs context (Exp 22; needs "
                        "--freeze-encoder). The local predictor is trained first, on the frozen encoder")
    p.add_argument("--local-steps", type=int, default=20000, help="training steps for the local predictor")
    p.add_argument("--local-anneal", type=int, nargs=2, default=None, metavar=("START", "END"),
                   help="fade --local-w linearly to 0 between these steps, then train on plain MSE. The weight "
                        "is needed to discover routing, not to keep it (Exp 21 (e)); left on, it neglects the "
                        "patches the local predictor handles, like the ball's source (Exp 22c)")
    p.add_argument("--local-hidden", type=int, default=384, help="local predictor hidden width")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    dev = pick_device(args.device)
    train, game = to_device([args.data / "train.npz"], dev)
    c = Config(game, args.d, args.heads, args.ff, args.enc_layers, args.pred_layers, args.delta,
               args.pred_pos, args.pred_center, args.pred_local)
    if args.init:  # the architecture must match the saved weights, so it comes from the checkpoint
        ck = torch.load(args.init, map_location="cpu")
        c = Config(**ck["config"])
        assert c.game == game, f"{args.init} is for {c.game}, data is {game}"
        print(f"init from {args.init}: {c}")
    w = Weights(args.pred_w, args.var_w, args.cov_w)
    g = get(c.game)
    encoder, predictor = build(c)
    if args.init:
        encoder.load_state_dict(ck["encoder"])
        predictor.load_state_dict(ck["predictor"])
    encoder, predictor = encoder.to(dev), predictor.to(dev)
    groups = [{"params": list(encoder.parameters()), "lr": args.lr * args.enc_lr_scale},
              {"params": list(predictor.parameters()), "lr": args.lr}]
    if args.freeze_encoder:
        # A property of the weights, so jepa_losses stays unchanged: autograd stops tracking
        # anything that depends only on the encoder, and z / z_next come out without a graph.
        encoder.requires_grad_(False)
        groups = groups[1:]  # optimize and clip only what can learn
        w.var = w.cov = 0.0  # VICReg on a frozen z has no gradient path: it would only add a constant
        print("encoder frozen: training the predictor only, VICReg off (still logged as a diagnostic)")
    params = [p for g in groups for p in g["params"]]
    print(f"device {dev}, game {game}, encoder {sum(p.numel() for p in encoder.parameters())} params, "
          f"predictor {sum(p.numel() for p in predictor.parameters())} params")
    print("preparing probe data (reads every frame's state once)...", flush=True)
    probes = ProbeSet(args.data, dev)
    local = None
    if args.local_w:
        assert args.freeze_encoder, "--local-w needs --freeze-encoder: the local predictor fits one fixed latent"
        print(f"training the local predictor (hidden {args.local_hidden}, {args.local_steps} steps)...", flush=True)
        local = train_local(encoder, train, g.A, c.d, args.local_hidden, args.local_steps, args.batch,
                            args.lr, dev)
        print(f"local-error weighting on: 1 + {args.local_w} x e_local / mean", flush=True)
    from tinyworldformer.jepa import rollout as R  # here, not at the top: rollout.py imports this module

    cross_w = None  # held-out one-step windows for the crossing line
    if game in R.CROSSING:
        cross_w = R.Windows(Transitions(args.data / "val.npz").d, game, 1, [1], 5000,
                            np.random.default_rng(1), dev)
    starts = None
    if args.rollout_k:  # window starts on the same rows as `train` (one dataset, so no offsets)
        starts = torch.from_numpy(windows(Transitions(args.data / "train.npz").d, args.rollout_k)).to(
            train["action"].device)
        print(f"rollout loss: {args.rollout_k}-step windows, {len(starts)} starts, "
              f"{args.rollout_batch} per step, weight {args.rollout_w} x pred-w")

    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01)  # the schedule scales each group's lr
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, s / 500) * 0.5 * (1 + math.cos(math.pi * s / args.steps)))
    n, t0 = len(train["action"]), time.time()
    for step in range(args.steps):
        if step % args.probe_every == 0:
            label = f"step {step}"
            if step == 0:
                label = f"start (from {args.init})" if args.init else "random encoder (baseline)"
            print(f"--- probes, {label}\n{fmt(probes.run(encoder, predictor))}", flush=True)
            if cross_w is not None:  # probes.z_probe: the real-latent probe the table just fit
                cross = R.crossings(encoder, predictor, cross_w, probes.z_probe, game)  # not `c`: that's the Config
                print(R.crossing_line(cross), flush=True)
        idx = torch.randint(n, (args.batch,), device=train["action"].device)
        batch = {k: v[idx].to(dev, non_blocking=True) for k, v in train.items()}
        k_local = args.local_w
        if args.local_anneal:  # 1 before START, 0 after END, linear in between
            a, b = args.local_anneal
            k_local *= min(1.0, max(0.0, (b - step) / max(1, b - a)))
        loc = local if k_local > 0 else None  # K = 0 is plain MSE: skip the local predictor
        total, parts, z = jepa_losses(encoder, predictor, batch, w, args.vicreg_on, args.pred_loss,
                                      loc, k_local)
        if starts is not None:
            parts["roll"] = rollout_loss(encoder, predictor, train, starts, args.rollout_k,
                                         args.rollout_batch, args.pred_loss, dev, loc, k_local)
            total = total + w.pred * args.rollout_w * parts["roll"]
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % args.log_every == 0 or step == args.steps - 1:
            check_loss(total.item(), step, dev)
            zd = z.detach()
            tok, pool = collapse_metrics(zd), collapse_metrics(zd.mean(1))
            with torch.no_grad():  # VICReg on both views, whichever one is trained
                vt, ct = vicreg(vicreg_view(zd, "tokens"))
                vp, cp = vicreg(vicreg_view(zd, "pooled"))
                vc = vs_copy(zd, encoder(batch["next_grid"]), predictor(zd, batch["action"]),
                             moving_patches(batch, g))
            print(f"step {step} {time.time() - t0:.0f}s | loss {total.item():.4f} "
                  + (f"local-w {k_local:.2f} " if args.local_w else "")
                  + " ".join(f"{k} {v.item():.4f}" for k, v in parts.items())
                  + f" | tokens: rank {tok['eff_rank']:.1f}/{c.d} std min {tok['std_min']:.2f} dead {tok['dead_dims']} "
                  f"cos {tok['cos_mean']:.2f} var {vt.item():.3f} cov {ct.item():.3f}"
                  f" | pooled: rank {pool['eff_rank']:.1f} var {vp.item():.3f} cov {cp.item():.3f}"
                  f" | frame share {frame_share(zd):.2f}"
                  f" | vs copy: all {vc['all']:.2f} moving {vc['moving']:.2f} (share {vc['share']:.2f})", flush=True)
    print(f"--- probes, final\n{fmt(probes.run(encoder, predictor))}")
    if not args.no_rollout_eval:
        res = R.evaluate(encoder, predictor, args.data, [1, 2, 4, 8], dev)
        for h in (1, 2, 4, 8):
            r = res[h]
            print(f"--- rollout, horizon {h} | latent error vs copy: all {r['vs_copy_all']:.2f}, "
                  f"moving patches {r['vs_copy_moving']:.2f}\n{fmt(r['table'])}", flush=True)
        if res["crossings"]:
            print(f"--- one step, by kind of step (real-latent probe on ẑ_1)\n{R.fmt_crossings(res['crossings'])}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(c), "encoder": encoder.state_dict(), "predictor": predictor.state_dict(),
                "local": local.state_dict() if local is not None else None,
                "init": str(args.init) if args.init else None,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
