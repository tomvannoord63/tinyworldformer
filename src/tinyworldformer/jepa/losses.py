"""The JEPA losses, and the metrics that tell you whether the latent is collapsing.

Losses (yours to write):
  prediction_loss   distance between the predicted and the target latent
  vicreg            variance + covariance terms that keep the batch of latents spread out

Metrics (written, read them): collapse_metrics. Log these from the first step. A collapsing
encoder makes the prediction loss look *better*, so the loss alone can't tell you it's failing.
"""

import torch
import torch.nn.functional as F


def prediction_loss(pred: torch.Tensor, target: torch.Tensor, kind: str = "mse", beta: float = 0.1,
                    floor: float = 0.01, weight: torch.Tensor | None = None) -> torch.Tensor:
    """pred, target (B, T, d) -> scalar.

    weight (B, T), MSE only: a per-patch weight, as a weighted mean (all ones = plain MSE). Used
    for the local-error weighting (Exp 22, `local.local_weight`).

    kind "standardized": each feature's squared error divided by that feature's variance across
    the batch, i.e. the error on the feature's own scale. That's how a probe sees the latent: it
    standardizes every feature, so an error e becomes e / std, squared e^2 / var. Quiet features
    (e.g. those carrying the ball, which is in 1-2 of 40 patches) count much more than in MSE.
    `floor` x the mean variance is added to every variance, so a near-constant feature can't get
    an unbounded weight from a noisy batch estimate. On the frozen random encoder (Exp 9) the
    variances span ~0.007x to ~17x their mean; the floor caps the quietest at ~11x the weight of
    a median feature. Weights are rescaled to average 1, so the loss stays on MSE's scale.

    kind "mse": big errors dominate (gradient grows with the error). Good for learning the few
    hard tokens (the ball), bad when big errors are unpredictable (serves, slip, obstacles).
    kind "smooth_l1": quadratic below `beta`, linear above, so outliers pull with capped force.
    The latent is RMS ~1, so with PyTorch's default beta=1 it would be ~0.5 x MSE almost
    everywhere; beta=0.1 is where it actually differs.

    TODO (yours):
      - stop the gradient into the target: target = target.detach()
        (without it, the encoder gets a gradient from both sides of the comparison and can
        move the target toward the prediction instead of the other way round)
      - return a distance averaged over everything: F.mse_loss, or F.smooth_l1_loss

    Questions to think about:
      - I-JEPA uses L2, V-JEPA L1. With mostly-unchanged tokens and a few that change a lot
        (the ball's patch), which one cares more about the ball?
      - Is the detach enough to prevent collapse on its own? (No: try it with vicreg weights
        set to 0 and watch `eff_rank`. That's the guide's first exercise.)
    """
    target = target.detach()  # the target can move with the encoder, but is never pulled toward pred
    if weight is not None:
        assert kind == "mse", "per-patch weights are implemented for mse only"
        return ((pred - target).pow(2).mean(-1) * weight).sum() / weight.sum()
    if kind == "mse":
        return F.mse_loss(pred, target)
    if kind == "smooth_l1":
        return F.smooth_l1_loss(pred, target, beta=beta)
    if kind == "standardized":
        var = target.var(0, keepdim=True)  # (1, T, d): how much each feature moves across frames
        w = 1.0 / (var + floor * var.mean())  # grade each feature on its own scale
        w = w / w.mean()  # same overall scale as MSE
        return (w * (pred - target).pow(2)).mean()
    raise ValueError(f"unknown prediction loss {kind!r}")


def vicreg(z: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
    """z (N, d): a batch of latent vectors (flatten (B, T, d) to (B*T, d) before calling).
    Returns (variance_loss, covariance_loss), both scalars.

    From VICReg (Bardes, Ponce & LeCun 2022), without the invariance term (our prediction loss
    plays that role):

      variance:   std_j = sqrt(Var(z[:, j]) + eps) for each dimension j
                  loss  = mean_j relu(gamma - std_j)
                  -> every dimension must vary across the batch by at least gamma.
                     Stops complete collapse (everything the same vector).

      covariance: zc = z - z.mean(0);  C = zc.T @ zc / (N - 1)        (d, d)
                  loss = sum of the squared OFF-diagonal entries of C, divided by d
                  -> dimensions must be decorrelated.
                     Stops dimensional collapse (all dimensions copying each other).

    TODO (yours): implement both. Tip: `C - torch.diag(torch.diag(C))` zeroes the diagonal.

    Questions to think about:
      - Why a hinge (relu) on the std, and not just "maximize std"?
      - What does gamma have to be, relative to the latent's scale? If the encoder ends in an
        RMSNorm, each vector has RMS ~1, so per-dimension std can't be much above 1.
      - Computed over B*T token vectors, is a patch of plain wall (always the same) a problem
        for the variance term? Compare with computing it over the mean-pooled (B, d) vectors.
    """
    n, d = z.shape

    # variance: one std per column (dimension), hinge at gamma, average over the d columns
    std = torch.sqrt(z.var(dim=0) + eps)  # (d,)
    var_loss = F.relu(gamma - std).mean()

    # covariance: center each column, compare every pair of columns
    zc = z - z.mean(dim=0)  # (n, d), every column now averages 0
    cov = zc.T @ zc / (n - 1)  # (d, d); cov[j, k] > 0: j and k rise and fall together
    off_diag = cov - torch.diag(torch.diag(cov))  # the diagonal (variances) is the term above
    cov_loss = off_diag.pow(2).sum() / d
    return var_loss, cov_loss


def vicreg_view(z: torch.Tensor, on: str) -> torch.Tensor:
    """Which vectors VICReg compares, from z (B, T, d):
      "tokens"  every token vector, (B*T, d). The 40 patch positions count as different samples,
                so position and slow features (the score) can supply all the spread (Exp 1).
      "pooled"  one mean vector per frame, (B, d). Spread must come from differences between
                frames: e.g. 36 score combinations span at most 35 of the 48 dimensions."""
    if on == "tokens":
        return z.flatten(0, 1)
    if on == "pooled":
        return z.mean(1)
    raise ValueError(f"unknown VICReg view {on!r}")


@torch.no_grad()
def vs_copy(z: torch.Tensor, z_next: torch.Tensor, z_hat: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    """Prediction error relative to copying (ẑ = z, "nothing moves"); 1 = no better than copying.

    Unlike the raw prediction loss, this stays comparable when the encoder changes, because
    the copy error is measured on the same latents. z, z_next, z_hat (B, T, d); mask (B, T) bool:
    the patches holding a moving object (the ball) in this frame or the next.
      all     error / copy error, over every patch
      moving  the same, on the masked patches only
      share   the masked patches' share of all remaining error"""
    e = (z_hat - z_next).pow(2).mean(-1)  # (B, T) per-patch error
    c = (z - z_next).pow(2).mean(-1)
    out = {"all": (e.sum() / c.sum().clamp_min(1e-12)).item(), "moving": float("nan"), "share": float("nan")}
    if mask.any():
        out["moving"] = (e[mask].sum() / c[mask].sum().clamp_min(1e-12)).item()
        out["share"] = (e[mask].sum() / e.sum().clamp_min(1e-12)).item()
    return out


@torch.no_grad()
def frame_share(z: torch.Tensor) -> float:
    """z (B, T, d) -> share of the latent's variance that changes with the frame.

    Total variance over all token vectors = variance *between* patch positions (position) +
    variance *within* each position across frames (content). This returns content / total:
    near 0 means the latent mostly says which patch it is, not what's in the frame."""
    total = z.flatten(0, 1).var(0).sum()
    within = z.var(0).sum(-1).mean()  # per position: variance across the batch, summed over d
    return (within / total.clamp_min(1e-12)).item()


@torch.no_grad()
def collapse_metrics(z: torch.Tensor, max_n: int = 4096) -> dict[str, float]:
    """z (..., d) -> numbers that reveal collapse. Uses at most `max_n` vectors.

      std_min, std_mean  per-dimension standard deviation across the batch. A dimension with
                         std ~0 carries no information.
      dead_dims          dimensions with std < 1% of the mean std.
      eff_rank           effective rank of the covariance: exp(entropy of its normalized
                         eigenvalues). Equals d if all dimensions are used equally, 1 if
                         everything lies on a line. The number to watch for dimensional collapse.
      cos_mean           mean cosine similarity between random pairs of vectors. Close to 1
                         means everything points the same way (complete collapse).
    """
    z = z.reshape(-1, z.shape[-1]).float()
    z = z[torch.randperm(len(z), device=z.device)[:max_n]].cpu()  # eigvalsh: do it on the CPU
    std = z.std(0)
    zc = z - z.mean(0)
    cov = zc.T @ zc / (len(z) - 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(0)
    p = eig / eig.sum().clamp_min(1e-12)
    eff_rank = torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum())
    a, b = z[: len(z) // 2], z[len(z) // 2 : 2 * (len(z) // 2)]
    cos = F.cosine_similarity(a, b, dim=-1).mean()
    return dict(
        std_min=std.min().item(),
        std_mean=std.mean().item(),
        dead_dims=int((std < 0.01 * std.mean().clamp_min(1e-12)).sum()),
        eff_rank=eff_rank.item(),
        cos_mean=cos.item(),
    )
