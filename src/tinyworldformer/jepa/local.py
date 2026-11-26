"""Local predictor: each patch's next latent from that patch alone (plus the action).

    z_t (B, T, d), action (B,)  ──►  ẑ_{t+1} (B, T, d), every patch on its own

No attention, so no patch sees its neighbours. It learns whatever is predictable from inside one
patch: copying the background, the ball leaving or moving within its patch, the player's paddle
(the action is given). It can't learn what neighbours cause, like the ball arriving in an empty
patch, so its remaining error marks where a patch's future needs context (Exp 21 (e): weighting
those patches is what lets the main predictor discover routing). Label-free: nothing here knows
what a ball is.
"""

import torch
import torch.nn as nn


class LocalPredictor(nn.Module):
    """Each patch's next latent from that patch alone (+ the action): no attention, no neighbours."""

    def __init__(self, n_actions: int, d: int, hidden: int):
        super().__init__()
        self.act = nn.Parameter(torch.randn(n_actions, d) * 0.3)
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, d),
        )
        # predict the change with a zero-initialized last layer: step 0 is exactly "copy"
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = z + self.act[action.long()][:, None]  # (B, T, d): same action vector on every patch
        return z + self.net(x)  # applied per patch: Linear acts on the last dim


def train_local(encoder: nn.Module, train: dict[str, torch.Tensor], n_actions: int, d: int, hidden: int = 384,
                steps: int = 20000, batch: int = 512, lr: float = 1e-3, device: str = "cpu") -> LocalPredictor:
    """Fit a LocalPredictor on a frozen encoder's latents with plain MSE; returns it frozen.
    Exp 22 (a): hidden 384 for 20k steps separates sources (error 0.01 of copy's) from
    destinations (0.96); hidden 96 for 3k underfits (sources 0.41), which blurs the weight."""
    import math
    import torch.nn.functional as F

    local = LocalPredictor(n_actions, d, hidden).to(device)
    opt = torch.optim.AdamW(local.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, s / 300) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    n = len(train["action"])
    for step in range(steps):
        idx = torch.randint(n, (batch,), device=train["action"].device)
        with torch.no_grad():
            z = encoder(train["grid"][idx].to(device))
            z_next = encoder(train["next_grid"][idx].to(device))
        loss = F.mse_loss(local(z, train["action"][idx].to(device)), z_next)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 5000 == 0 or step == steps - 1:
            print(f"local predictor step {step} loss {loss.item():.4f}", flush=True)
    return local.eval().requires_grad_(False)


@torch.no_grad()
def local_weight(local: LocalPredictor, z: torch.Tensor, action: torch.Tensor, target: torch.Tensor,
                 k: float) -> torch.Tensor:
    """(B, T) per-patch loss weight 1 + k * e / mean(e), e the local predictor's squared error on
    the real transition z -> target. High where a patch's future can't be predicted from the patch
    itself (the ball arriving), ~1 where it can (the ball leaving, the background)."""
    e = (local(z, action) - target).pow(2).sum(-1)
    return 1 + k * e / e.mean().clamp_min(1e-12)
