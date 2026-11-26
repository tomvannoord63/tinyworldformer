"""k-step windows of consecutive steps, for rollout evaluation (rollout.py) and the rollout loss
(train.py --rollout-k). Numpy only.

Relies on how `training/data.py` stores episodes: each one is a contiguous block of rows, `t`
counts 0, 1, 2, ... within it, and grid[i+1] == next_grid[i]. A window starting at row i has
the frames grid[i], next_grid[i], next_grid[i+1], ..., next_grid[i+k-1] and the actions
action[i .. i+k-1].
"""

import numpy as np


def windows(d: dict[str, np.ndarray], k: int, skip_random: bool = True) -> np.ndarray:
    """Start rows i of every k-step window: rows i .. i+k-1 are consecutive steps of one episode.
    With `skip_random`, windows containing a random event (nothing can predict it) are dropped."""
    n = len(d["action"])
    i = np.arange(max(n - k + 1, 0))
    ok = np.ones(len(i), bool)
    for j in range(1, k):  # every later row: same episode, exactly j steps on
        ok &= (d["episode"][i + j] == d["episode"][i]) & (d["t"][i + j] == d["t"][i] + j)
    if skip_random:
        for j in range(k):
            ok &= ~d["random"][i + j]
    return i[ok]


def frame_at(d: dict[str, np.ndarray], starts: np.ndarray, h: int) -> np.ndarray:
    """The true frame h steps after each window start (h = 0: the start frame itself)."""
    return d["grid"][starts] if h == 0 else d["next_grid"][starts + h - 1]
