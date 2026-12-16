"""Background adjustment of a detection rate with the rate at positions without inventoried trees."""
from __future__ import annotations

import numpy as np


def abbott(p, g):
    """Abbott's correction p' = (p - g) / (1 - g), clipped to [0, 1].

    ``p`` is the detection rate of inventoried trees and ``g`` the share of control positions (midpoints between
    neighbouring inventoried trees) that meet the same rule. The two sources of a window reaching the threshold are
    taken as independent.
    """
    p = np.asarray(p, dtype=float)
    if not 0 <= g < 1:
        raise ValueError("g must lie in [0, 1)")
    return np.clip((p - g) / (1 - g), 0.0, 1.0)
