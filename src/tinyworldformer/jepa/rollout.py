"""Stage 3 measurement: roll the predictor forward on its own outputs.

    python -m tinyworldformer.jepa.rollout --ckpt models/pong_jepa_frozen.pt --horizons 1,2,4,8

One-step probes (probes.py) feed the predictor a *real* latent every time. A world model used
for planning or dreaming feeds its own prediction back in:

    z_0 = E(frame_0)
    ẑ_1 = P(z_0, a_0)      ẑ_2 = P(ẑ_1, a_1)      ...      ẑ_k = P(ẑ_{k-1}, a_{k-1})

with the actions that were actually recorded, so ẑ_h can be compared with the true frame h steps
later. If ẑ_1 isn't in the form P expects (the alignment gap from Exps 9 and 12), the errors
compound and the content fades with h.

Per horizon h, on held-out windows:
  content       linear probe fit on ẑ_h (train windows) -> state at t+h. Is it in the rollout?
  content ±1    the same, within one cell (position fields)
  transfer      the probe fit on real latents E(frame), applied to ẑ_h. Does ẑ_h look real?
  no predictor  linear probe fit on z_0 -> state at t+h: what the current latent alone tells a
                linear readout about the future. The rollout has to beat this to add anything.
  copy          the real-latent probe on z_0 vs the state at t+h: "assume nothing moves"
  majority      always guessing the most common class
and the latent error ‖ẑ_h - E(frame_h)‖² relative to copying ‖z_0 - E(frame_h)‖², over all
patches and over the patches holding a moving object (now or at t+h).

Windows with a random event (a serve) anywhere inside are left out: nothing can predict those.

Then, for games with a moving object listed in CROSSING, a one-step breakdown (`crossings`) of what
Exps 14-17 found: the predictor moves the ball within a patch but fails when it crosses into the
next patch. Per kind of step, the real-latent probe's accuracy on ẑ_1; on crossing steps, the
latent error in the source patch (the ball leaves) and the destination patch (the ball arrives),
how much of the true change the predictor writes into the destination, and how much attention
the destination patch pays to the source patch in each predictor layer (uniform = 1/T; the pixel
world model: ~0.95). Same held-out windows as above, so the numbers differ a little from the
one-off scripts in Exps 14-17, which used single steps.
"""

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from tinyworldformer import games
from tinyworldformer.jepa import probes as P
from tinyworldformer.jepa.train import Config, build, moving_patches
from tinyworldformer.jepa.windows import frame_at, windows  # noqa: F401 (re-exported)
from tinyworldformer.rustexport import qat
from tinyworldformer.training.dataset import Transitions
from tinyworldformer.training.train import pick_device


@torch.no_grad()
def rollout(encoder, predictor, grid0: torch.Tensor, actions: torch.Tensor, keep: list[int],
            batch: int = 4096) -> dict[int, torch.Tensor]:
    """Encode the start frames once, then apply the predictor to its own output with each
    recorded action. grid0 (N, H, W), actions (N, k) -> {h: latent (N, T, d)} for h in `keep`
    (0 = the encoded start frame). Only the kept horizons are stored, to save memory."""
    out: dict[int, list[torch.Tensor]] = {h: [] for h in keep}
    for s in range(0, len(grid0), batch):
        z = encoder(grid0[s : s + batch])
        if 0 in out:
            out[0].append(z)
        for j in range(actions.shape[1]):
            z = predictor(z, actions[s : s + batch, j])  # fed its own prediction, not a real latent
            if j + 1 in out:
                out[j + 1].append(z)
    return {h: torch.cat(v) for h, v in out.items()}


class Windows:
    """Sampled k-step windows of one split, with their frames, actions and read() targets."""

    def __init__(self, d: dict[str, np.ndarray], game: str, k: int, horizons: list[int], n: int,
                 rng: np.random.Generator, device: str):
        starts = windows(d, k)
        starts = np.sort(rng.choice(starts, min(n, len(starts)), replace=False))
        frames = {h: frame_at(d, starts, h) for h in [0, *horizons]}
        ys, ok = {}, np.ones(len(starts), bool)
        for h, f in frames.items():
            ys[h], ok_h = P.targets(game, f)
            ok &= ok_h
        dev = lambda a: torch.from_numpy(a[ok]).to(device)  # noqa: E731
        self.n = int(ok.sum())
        self.frames = {h: dev(f) for h, f in frames.items()}
        self.actions = dev(np.stack([d["action"][starts + j] for j in range(k)], 1))
        self.y = {h: {k_: dev(v) for k_, v in y.items()} for h, y in ys.items()}


# game -> (x field, y field, heading fields) of the object whose patch crossings we break down
CROSSING = {"pong": ("ball_x", "ball_y", ("ball_dx", "ball_dy"))}


@contextmanager
def capture_attention():
    """Collect every attention map computed inside the block: a list of (B, heads, T, T) tensors,
    one per `LoopedBlock` call, in order. Works by swapping qat.softmax_u8, which `attend` looks
    up at call time, so only run the module you want to inspect inside it (the encoder's blocks
    would be captured too)."""
    maps, orig = [], qat.softmax_u8

    def grab(logits):
        p = orig(logits)
        maps.append(p.detach())
        return p

    qat.softmax_u8 = grab
    try:
        yield maps
    finally:
        qat.softmax_u8 = orig


@torch.no_grad()
def crossings(encoder, predictor, w: Windows, real_probe, game: str, attn_rows: int = 512) -> dict | None:
    """One-step breakdown by kind of step, from windows `w` (needs horizon 1). None if the game has
    no entry in CROSSING."""
    if game not in CROSSING or 1 not in w.frames:
        return None
    g = games.get(game)
    fx, fy, heading = CROSSING[game]
    y0, y1 = w.y[0], w.y[1]
    z0 = torch.cat([encoder(w.frames[0][s : s + 4096]) for s in range(0, w.n, 4096)])
    zr = torch.cat([encoder(w.frames[1][s : s + 4096]) for s in range(0, w.n, 4096)])
    zh = torch.cat([predictor(z0[s : s + 4096], w.actions[s : s + 4096, 0]) for s in range(0, w.n, 4096)])

    patch = lambda y: (y[fy] // g.patch) * g.GW + y[fx] // g.patch  # noqa: E731  token index of the object
    src, dst = patch(y0), patch(y1)
    cross = src != dst
    bounce = torch.zeros_like(cross)
    for h in heading:
        bounce |= y0[h] != y1[h]
    kinds = {}
    for name, m in [("stays in patch", ~cross & ~bounce), ("crosses patch", cross & ~bounce),
                    ("bounce, stays", ~cross & bounce), ("bounce + cross", cross & bounce)]:
        acc = real_probe.accuracy(zh[m].flatten(1), {k: v[m] for k, v in y1.items()}, only=(fx, fy)) if m.any() \
            else {fx: float("nan"), fy: float("nan")}
        kinds[name] = {"share": m.float().mean().item(), "x": acc[fx], "y": acc[fy]}

    i = torch.nonzero(cross & ~bounce).squeeze(1)
    out = {"kinds": kinds, "fields": (fx, fy), "n_cross": len(i), "uniform": 1 / g.T}
    if len(i) == 0:
        return out
    s, t = src[i], dst[i]

    def vs_copy(tok):
        e = (zh[i, tok] - zr[i, tok]).pow(2).sum(-1)
        c = (z0[i, tok] - zr[i, tok]).pow(2).sum(-1)
        return (e.sum() / c.sum()).item()

    d_pred, d_true = zh[i, t] - z0[i, t], zr[i, t] - z0[i, t]
    err_all = (zh - zr).pow(2).sum(-1)
    out.update(
        source_vs_copy=vs_copy(s), dest_vs_copy=vs_copy(t),
        dest_write=(d_pred.norm(dim=-1).mean() / d_true.norm(dim=-1).mean()).item(),
        dest_cos=torch.nn.functional.cosine_similarity(d_pred, d_true, -1).mean().item(),
        dest_loss_share=(err_all[i, t].sum() / err_all.sum()).item())

    a = i[:attn_rows]
    with capture_attention() as maps:  # z0 is already encoded: only the predictor's blocks run here
        predictor(z0[a], w.actions[a, 0])
    ar = torch.arange(len(a), device=a.device)
    out["attn"] = [{"best": m[ar, :, t[: len(a)], s[: len(a)]].max(1).values.mean().item(),
                    "mean": m[ar, :, t[: len(a)], s[: len(a)]].mean().item()} for m in maps]
    return out


def fmt_crossings(c: dict) -> str:
    fx, fy = c["fields"]
    lines = [f"{'':16s}{'share':>8s}{fx:>10s}{fy:>10s}"]
    lines += [f"{k:16s}{v['share']:8.2f}{v['x']:10.3f}{v['y']:10.3f}" for k, v in c["kinds"].items()]
    if "dest_vs_copy" in c:
        lines.append(f"on {c['n_cross']} crossing steps: error vs copy, source patch {c['source_vs_copy']:.2f}, "
                     f"destination patch {c['dest_vs_copy']:.2f} | destination write {c['dest_write']:.2f} "
                     f"of the true change (cosine {c['dest_cos']:.2f}) | {c['dest_loss_share']:.0%} of the loss")
        lines.append("attention destination -> source, per layer (best head / mean over heads, uniform "
                     f"{c['uniform']:.3f}): " + "  ".join(f"{a['best']:.3f}/{a['mean']:.3f}" for a in c["attn"]))
    return "\n".join(lines)


def crossing_line(c: dict) -> str:
    """One-line summary of `crossings` for the periodic training printout."""
    fx, fy = c["fields"]
    k = c["kinds"]["crosses patch"]
    line = f"crossings ({k['share']:.0%} of steps): {fx} {k['x']:.3f} {fy} {k['y']:.3f}"
    if "dest_vs_copy" in c:
        line += (f" | destination patch error vs copy {c['dest_vs_copy']:.2f}, write {c['dest_write']:.2f}"
                 f" | attention dest -> source, best head per layer (uniform {c['uniform']:.3f}): "
                 + " ".join(f"{a['best']:.3f}" for a in c["attn"]))
    return line


@torch.no_grad()
def evaluate(encoder, predictor, data: Path, horizons: list[int], device: str,
             n_train: int = 20000, n_val: int = 5000, seed: int = 0) -> dict[int, dict]:
    rng = np.random.default_rng(seed)
    tr_t, va_t = Transitions(data / "train.npz"), Transitions(data / "val.npz")
    game, k = tr_t.game, max(horizons)
    g, spec, pos = games.get(game), P.fields(game), P.POSITIONS.get(game, ())
    tr = Windows(tr_t.d, game, k, horizons, n_train, rng, device)
    va = Windows(va_t.d, game, k, horizons, n_val, rng, device)
    encoder.eval(), predictor.eval()
    keep = [0, *horizons]
    z_tr = {h: v.flatten(1) for h, v in rollout(encoder, predictor, tr.frames[0], tr.actions, keep).items()}
    z_va_full = rollout(encoder, predictor, va.frames[0], va.actions, keep)
    z_va = {h: v.flatten(1) for h, v in z_va_full.items()}

    real_probe = P.LinearProbes(spec).fit(z_tr[0], tr.y[0])  # trained on real latents only
    results = {}
    for h in horizons:
        content = P.LinearProbes(spec).fit(z_tr[h], tr.y[h])
        no_pred = P.LinearProbes(spec).fit(z_tr[0], tr.y[h])
        majority = {f: (torch.bincount(v).max() / len(v)).item() for f, v in va.y[h].items()}
        table = {
            "content": content.accuracy(z_va[h], va.y[h]),
            "content ±1": content.accuracy(z_va[h], va.y[h], tol=1, only=pos),
            "transfer": real_probe.accuracy(z_va[h], va.y[h]),
            "no predictor": no_pred.accuracy(z_va[0], va.y[h]),
            "copy": real_probe.accuracy(z_va[0], va.y[h]),
            "majority": majority,
        }
        z_real = torch.cat([encoder(va.frames[h][s : s + 4096]) for s in range(0, va.n, 4096)])
        z0, zh = z_va_full[0], z_va_full[h]
        e, c = (zh - z_real).pow(2).mean(-1), (z0 - z_real).pow(2).mean(-1)  # (N, T)
        mask = moving_patches({"grid": va.frames[0], "next_grid": va.frames[h]}, g)
        results[h] = {"table": table, "vs_copy_all": (e.sum() / c.sum()).item(),
                      "vs_copy_moving": (e[mask].sum() / c[mask].sum()).item()}
    results["n"] = (tr.n, va.n)
    results["crossings"] = crossings(encoder, predictor, va, real_probe, game)
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--data", type=Path, default=None, help="default: data/<game of the checkpoint>")
    p.add_argument("--horizons", default="1,2,4,8")
    p.add_argument("--n-train", type=int, default=20000)
    p.add_argument("--n-val", type=int, default=5000)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    dev = pick_device(args.device)
    ck = torch.load(args.ckpt, map_location="cpu")
    c = Config(**ck["config"])
    encoder, predictor = build(c)
    encoder.load_state_dict(ck["encoder"])
    predictor.load_state_dict(ck["predictor"])
    horizons = sorted({int(h) for h in args.horizons.split(",")})
    print(f"{args.ckpt}: {c}\nrolling out to horizons {horizons}...", flush=True)
    res = evaluate(encoder.to(dev), predictor.to(dev), args.data or Path("data") / c.game, horizons, dev,
                   args.n_train, args.n_val)
    print(f"windows without random events: {res['n'][0]} train, {res['n'][1]} val")
    for h in horizons:
        r = res[h]
        print(f"\n--- horizon {h} | latent error vs copy: all {r['vs_copy_all']:.2f}, "
              f"moving patches {r['vs_copy_moving']:.2f}\n{P.fmt(r['table'])}")
    if res["crossings"]:
        print(f"\n--- one step, by kind of step (real-latent probe on ẑ_1)\n{fmt_crossings(res['crossings'])}")


if __name__ == "__main__":
    main()
