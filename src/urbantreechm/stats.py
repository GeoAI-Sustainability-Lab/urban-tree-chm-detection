"""Interval estimates used in the evaluation."""
from __future__ import annotations

import math

import numpy as np


def wilson(k: int, n: int, z: float = 1.96):
    """Wilson score interval of a binomial proportion; returns (p, lower, upper)."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def bootstrap_ratio(x, y, n_boot: int = 4000, rng: np.random.Generator | None = None):
    """Ratio of two proportions (mean of 0/1 arrays x and y) with a percentile bootstrap interval over units.

    The resampling draws x and then y in each replicate, in the order used for the reported intervals.
    """
    rng = rng or np.random.default_rng()
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    reps = []
    for _ in range(n_boot):
        a = rng.choice(x, len(x)).mean()
        b = rng.choice(y, len(y)).mean()
        if b > 0:
            reps.append(a / b)
    return float(x.mean() / y.mean()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
