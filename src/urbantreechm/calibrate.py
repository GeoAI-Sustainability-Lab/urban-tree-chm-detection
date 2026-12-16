"""Calibration of tree counts and city detection rates in a new city."""
from __future__ import annotations

import numpy as np

from .stats import wilson


def local_sample_rate(n_detected: int, n_sampled: int):
    """City detection rate from a random local sample of inventoried trees, with a Wilson 95 % interval.

    With 200 trees the binomial standard error of a rate near 0.8 is about 2.8 percentage points.
    """
    return wilson(n_detected, n_sampled)


def correct_count(crown_m, curve_crown_m, curve_detection, n_detected_on_map: int | None = None):
    """Expected detection of a set of trees from a crown-size detection function, and a count correction.

    ``crown_m``: crown diameters of the trees of interest (for example a planting list); ``curve_crown_m`` and
    ``curve_detection``: a fitted detection function (see ``crown.detection_function``). Returns the mean expected
    detection and, when ``n_detected_on_map`` is given, the number of trees implied by that many detections.
    """
    x = np.asarray(crown_m, dtype=float)
    p = np.interp(x, np.asarray(curve_crown_m, dtype=float), np.asarray(curve_detection, dtype=float))
    mean_p = float(np.nanmean(p))
    implied = float(n_detected_on_map / mean_p) if (n_detected_on_map is not None and mean_p > 0) else None
    return {"mean_detection": mean_p, "implied_trees": implied}
