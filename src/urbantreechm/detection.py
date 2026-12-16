"""Detection rule: the CHM maximum in a square window centred on the recorded tree position."""
from __future__ import annotations

import math

import numpy as np

# Web Mercator (EPSG:3857) pixel edge of the zoom levels used by the global CHM tiles, in projected metres.
PIXEL_3857_M = 1.194328566955879


def ground_sampling_distance(lat_deg: float, pixel_m: float = PIXEL_3857_M) -> float:
    """Ground edge of a Web Mercator pixel at latitude ``lat_deg`` (projected edge times cos(latitude))."""
    return pixel_m * math.cos(math.radians(lat_deg))


def window_ground_width(lat_deg: float, n_px: int = 5, pixel_m: float = PIXEL_3857_M) -> float:
    """Ground width of an ``n_px`` by ``n_px`` pixel window at latitude ``lat_deg``."""
    return n_px * ground_sampling_distance(lat_deg, pixel_m)


def window_maximum(chm: np.ndarray, row: int, col: int, n_px: int = 5) -> float:
    """Maximum of ``chm`` in the ``n_px`` by ``n_px`` window centred on (row, col); cells outside the array are ignored."""
    if n_px % 2 != 1:
        raise ValueError("n_px must be odd")
    h = n_px // 2
    r0, r1 = max(0, row - h), min(chm.shape[0], row + h + 1)
    c0, c1 = max(0, col - h), min(chm.shape[1], col + h + 1)
    block = chm[r0:r1, c0:c1]
    finite = block[np.isfinite(block)]
    return float(finite.max()) if finite.size else float("nan")


def detected(window_max, threshold: float = 2.0):
    """True where the window maximum reaches ``threshold`` metres (missing values are not detected)."""
    v = np.asarray(window_max, dtype=float)
    return np.where(np.isfinite(v), v >= threshold, False)
