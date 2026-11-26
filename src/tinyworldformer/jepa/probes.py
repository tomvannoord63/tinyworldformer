"""Linear probes: does the latent contain the game state?

Every game has `read(grid) -> State`, the true state behind a frame. A probe is a single linear
layer trained on *frozen* latents to predict one field of that state (ball row, paddle row, ...).
If a linear layer can read it out, the encoder has learned it. Keep probes linear: a strong
probe (an MLP) can dig information out of almost any representation, and then it measures the
probe, not the encoder.

Three probe results per field:
  z              probe fit on E(grid) -> read(grid). Does the encoder see the state?
  pred_fit       probe fit on P(E(grid), a) -> read(next_grid). Does the predictor know what
                 happens next? (A fresh probe, so it may read ẑ in its own way.)
  pred_transfer  the `z` probe applied unchanged to ẑ -> read(next_grid). Is ẑ in the *same*
                 space as real encoder outputs? This is the one that matters for rollouts
                 (stage 3), where ẑ is fed back in as if it were a real z.
  majority       accuracy of always guessing the most common class: the floor.

Run them at step 0 too: an untrained, random encoder is the baseline you have to beat by a lot.

Found while testing this file: on Pong the `z` row of a *random* encoder is already ~100% for the
ball and paddle positions. Each patch embedding is a sum of one-hot token lookups, so the
flattened (T*d) latent is a linear code of the whole frame, and a linear probe reads positions
straight out of it. So `z` mostly checks that the encoder hasn't *destroyed* information. The
rows that measure learning are `pred_fit` and, above all, `pred_transfer`, which starts at ~0.
(Exercise: probe the mean-pooled (B, d) latent instead. What does the random encoder score then?)
Rows after a random event (a serve, a new gap) are left out of the next-step probes: nothing
can predict those from (frame, action).
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tinyworldformer import games
from tinyworldformer.training.dataset import Transitions

# field -> (number of classes, State -> class index)
Fields = dict[str, tuple[int, Callable[[object], int]]]


def fields(game: str) -> Fields:
    if game == "pong":
        from tinyworldformer.games import pong as p

        return {
            "ball_x": (p.W, lambda s: s.bx),
            "ball_y": (p.H, lambda s: s.by),
            "ball_dx": (2, lambda s: (s.dx + 1) // 2),  # -1, 1 -> 0, 1
            "ball_dy": (3, lambda s: s.dy + 1),  # -1, 0, 1 -> 0, 1, 2
            "paddle": (p.H, lambda s: s.player),
            "cpu": (p.H, lambda s: s.cpu),
        }
    if game == "flappy":
        from tinyworldformer.games import flappy as f

        return {
            "bird_y": (f.H, lambda s: s.y),
            "bird_v": (5, lambda s: s.v + 2),  # -2..2
            "next_gap": (f.H, lambda s: s.next_gap),
            "pipe_x": (f.W + 1, lambda s: s.pipes[0][0] + 1 if s.pipes else f.W),  # oldest pipe; -1 = only its edge
            "pipe_gap": (f.H + 1, lambda s: s.pipes[0][1] if s.pipes else f.H),
        }
    raise NotImplementedError(f"no probe fields for {game} yet: add them here")


# fields that are positions (rows or columns), where "off by one cell" is a meaningful near miss
POSITIONS = {"pong": ("ball_x", "ball_y", "paddle", "cpu"),
             "flappy": ("bird_y", "next_gap", "pipe_x", "pipe_gap")}


def targets(game: str, grids: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """(N, H, W) frames -> ({field: (N,) int64 class}, (N,) bool readable)."""
    spec, read = fields(game), games.get(game).module.read
    out = {k: np.zeros(len(grids), np.int64) for k in spec}
    ok = np.zeros(len(grids), bool)
    for i, grid in enumerate(grids):
        s = read(grid)
        if s is None:
            continue
        ok[i] = True
        for k, (_, fn) in spec.items():
            out[k][i] = fn(s)
    return out, ok


@torch.no_grad()
def encode(encoder, grids: torch.Tensor, batch: int = 4096) -> torch.Tensor:
    """(N, H, W) -> (N, T*d) flattened latents. Flattened, not mean-pooled: a linear probe on a
    pooled vector would have a hard time telling *where* the ball is."""
    return torch.cat([encoder(grids[i : i + batch]).flatten(1) for i in range(0, len(grids), batch)])


@torch.no_grad()
def predict(encoder, predictor, grids: torch.Tensor, actions: torch.Tensor, batch: int = 4096) -> torch.Tensor:
    """(N, H, W), (N,) -> (N, T*d) flattened predicted next latents."""
    return torch.cat([predictor(encoder(grids[i : i + batch]), actions[i : i + batch]).flatten(1)
                      for i in range(0, len(grids), batch)])


class LinearProbes:
    """One linear layer per field, trained jointly (full batch, Adam) on standardized features."""

    def __init__(self, spec: Fields):
        self.spec = spec

    def fit(self, x: torch.Tensor, y: dict[str, torch.Tensor], steps: int = 300, lr: float = 1e-2) -> "LinearProbes":
        self.mean, self.std = x.mean(0), x.std(0).clamp_min(1e-6)
        x = (x - self.mean) / self.std
        sizes = [n for n, _ in self.spec.values()]
        self.lin = torch.nn.Linear(x.shape[1], sum(sizes)).to(x.device)
        opt = torch.optim.Adam(self.lin.parameters(), lr=lr, weight_decay=1e-4)
        for _ in range(steps):
            with torch.enable_grad():
                loss = sum(F.cross_entropy(logit, y[k]) for k, logit in zip(self.spec, self.lin(x).split(sizes, -1)))
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def accuracy(self, x: torch.Tensor, y: dict[str, torch.Tensor], tol: int = 0,
                 only: tuple[str, ...] | None = None) -> dict[str, float]:
        """Share of rows whose predicted class is within `tol` of the true one (tol 0: exact).
        `only`: report just these fields (±1 only makes sense for positions, not headings)."""
        logits = self.lin((x - self.mean) / self.std).split([n for n, _ in self.spec.values()], -1)
        return {k: ((logit.argmax(-1) - y[k]).abs() <= tol).float().mean().item()
                for k, logit in zip(self.spec, logits) if only is None or k in only}


class ProbeSet:
    """Fixed probe data, prepared once: `n_train` rows of train.npz to fit probes on and `n_val`
    rows of val.npz to score them on, with their `read()` targets (slow: one Python call per frame)."""

    def __init__(self, data: Path, device: str, n_train: int = 20000, n_val: int = 5000, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.device = device
        tr, va = Transitions(data / "train.npz"), Transitions(data / "val.npz")
        self.game, self.spec = tr.game, fields(tr.game)

        def take(t: Transitions, n: int):
            idx = np.sort(rng.choice(len(t), min(n, len(t)), replace=False))
            return {k: t.d[k][idx] for k in ("grid", "action", "next_grid", "random")}

        tr, va = take(tr, n_train), take(va, n_val)
        self.positions = POSITIONS.get(self.game, ())
        y_tr, ok_tr = targets(self.game, tr["grid"])
        y_va, ok_va = targets(self.game, va["grid"])
        y_tr_next, ok_tr_next = targets(self.game, tr["next_grid"])
        y_va_next, ok_va_next = targets(self.game, va["next_grid"])
        dev = lambda a: torch.from_numpy(a).to(device)  # noqa: E731

        self.tr_grid, self.tr_y = dev(tr["grid"][ok_tr]), {k: dev(v[ok_tr]) for k, v in y_tr.items()}
        self.va_grid, self.va_y = dev(va["grid"][ok_va]), {k: dev(v[ok_va]) for k, v in y_va.items()}
        # next-step rows, without random events (nothing can predict those). The pred_fit probe
        # is fit on train rows (~20k) and scored on val rows, like the z probe. Before 2026-11-13
        # it was fit on half of the val rows (~2.4k rows for 1920 features), which overfit and
        # underestimated pred_fit in Exps 1-10b.
        nf = np.flatnonzero(ok_tr & ok_tr_next & ~tr["random"])
        ne = np.flatnonzero(ok_va & ok_va_next & ~va["random"])
        self.nf_grid, self.nf_act = dev(tr["grid"][nf]), dev(tr["action"][nf])
        self.nf_y = {k: dev(v[nf]) for k, v in y_tr_next.items()}
        self.ne_grid, self.ne_act = dev(va["grid"][ne]), dev(va["action"][ne])
        self.ne_y = {k: dev(v[ne]) for k, v in y_va_next.items()}
        self.majority = {k: (np.bincount(v[ok_va]).max() / ok_va.sum()).item() for k, v in y_va.items()}

    def run(self, encoder, predictor) -> dict[str, dict[str, float]]:
        was = encoder.training, predictor.training
        encoder.eval(), predictor.eval()
        z_probe = LinearProbes(self.spec).fit(encode(encoder, self.tr_grid), self.tr_y)
        self.z_probe = z_probe  # kept for the crossing check in train.py, which reads ẑ with it
        out = {"z": z_probe.accuracy(encode(encoder, self.va_grid), self.va_y)}

        zh_eval = predict(encoder, predictor, self.ne_grid, self.ne_act)
        fit_probe = LinearProbes(self.spec).fit(predict(encoder, predictor, self.nf_grid, self.nf_act), self.nf_y)
        out["pred_fit"] = fit_probe.accuracy(zh_eval, self.ne_y)
        out["pred_transfer"] = z_probe.accuracy(zh_eval, self.ne_y)
        # baseline for pred_fit: the same probe fit on the *current* latent, no predictor. If
        # pred_fit isn't above this, the predictor only kept what was already readable (Exp 13:
        # Pong's ball 0.997, so pred_fit can't show learned ball dynamics; the paddle 0.53)
        nopred = LinearProbes(self.spec).fit(encode(encoder, self.nf_grid), self.nf_y)
        out["no predictor"] = nopred.accuracy(encode(encoder, self.ne_grid), self.ne_y)
        # within one cell: if these are much higher than the exact rows, the predicted position is
        # roughly right but smeared (MSE averaging over possible next positions: blur)
        out["pred_fit ±1"] = fit_probe.accuracy(zh_eval, self.ne_y, tol=1, only=self.positions)
        out["pred_trans ±1"] = z_probe.accuracy(zh_eval, self.ne_y, tol=1, only=self.positions)
        out["majority"] = self.majority
        encoder.train(was[0]), predictor.train(was[1])
        return out


def fmt(results: dict[str, dict[str, float]]) -> str:
    names = list(next(iter(results.values())))
    head = f"{'':14s}" + "".join(f"{n:>10s}" for n in names)
    rows = [f"{kind:14s}" + "".join(f"{r[n]:10.3f}" if n in r else f"{'-':>10s}" for n in names)
            for kind, r in results.items()]
    return "\n".join([head, *rows])
