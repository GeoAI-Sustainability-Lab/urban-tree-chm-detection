"""Crown-size detection function: increasing isotonic regression of per-tree detection on crown diameter."""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

from .background import abbott


def crossing(x, y, level: float):
    """Smallest x at which the increasing curve y(x) reaches ``level``, linear between fitted points.

    Returns (value, flag) with flag ``left`` when the first fitted point already reaches the level,
    ``not_reached`` when no point reaches it (value NaN), and ``ok`` otherwise.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if y[0] >= level:
        return float(x[0]), "left"
    for i in range(1, len(x)):
        if y[i] >= level:
            x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
            return (float(x0 + (level - y0) * (x1 - x0) / (y1 - y0)) if y1 > y0 else float(x1)), "ok"
    return float("nan"), "not_reached"


def detection_function(crown_m, is_detected, g: float | None = None, levels=(0.5, 0.9)):
    """Fit the detection function of one city.

    ``crown_m``: crown diameters (m); ``is_detected``: 0/1 detection of the same trees; ``g``: background rate of the
    city (gap-midpoint rate) or None. Returns the unique crown diameters, the fitted (and, with ``g``, background-
    adjusted) detection, and the crown diameter at each level with its flag.
    """
    x = np.asarray(crown_m, dtype=float)
    d = np.asarray(is_detected, dtype=float)
    ok = np.isfinite(x) & np.isfinite(d)
    x, d = x[ok], d[ok]
    order = np.argsort(x, kind="mergesort")
    ux, inv = np.unique(x[order], return_inverse=True)
    w = np.bincount(inv)
    m = np.bincount(inv, weights=d[order]) / w
    fit = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(ux, m, sample_weight=w).predict(ux)
    curve = abbott(fit, g) if g is not None else fit
    out = {"crown_m": ux, "detection": curve, "n": len(x), "rate": float(d.mean())}
    for lv in levels:
        out[f"c{round(lv * 100)}"] = crossing(ux, curve, lv)
    return out
