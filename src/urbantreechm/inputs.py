"""The ten inputs of the fusion, read from arrays at the positions to be mapped."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import ndimage

EQUATOR_PIXEL = 2 * 20037508.342789244 / 2**25          # m, pixel of the canopy height map at the equator (Web Mercator, 2^25 pixels)
CANOPY = 2.0          # m
NDVI_COLUMNS = ("p90", "p50", "p10")


def pixel_size(latitude: float) -> float:
    """Ground size (m) of a pixel of the canopy height map."""
    return EQUATOR_PIXEL * math.cos(math.radians(latitude))


def _odd(meters: float, pixel: float) -> int:
    return max(3, int(round(meters / pixel)))


def map_inputs(chm: np.ndarray, col: np.ndarray, row: np.ndarray, pixel: float) -> pd.DataFrame:
    """Largest height within 5 x 5 and 9 x 9 pixels and share of canopy in squares of 10 and 30 m.

    ``chm``: co-registered part of the map with a margin of at least 26 pixels around the positions. ``col``, ``row``: pixel of each position.
    """
    height = np.asarray(chm, float)
    canopy = (height >= CANOPY).astype(float)
    col, row = np.asarray(col, int), np.asarray(row, int)
    return pd.DataFrame({
        "m5": ndimage.maximum_filter(height, 5)[row, col],
        "m9": ndimage.maximum_filter(height, 9)[row, col],
        "c10": ndimage.uniform_filter(canopy, _odd(10, pixel))[row, col],
        "c30": ndimage.uniform_filter(canopy, _odd(30, pixel))[row, col],
    })


def building_inputs(footprints: np.ndarray, col: np.ndarray, row: np.ndarray, pixel: float) -> pd.DataFrame:
    """Share of building footprints (1 inside, 0 outside, on the pixels of the map) in squares of 12 and 30 m."""
    mask = np.asarray(footprints, float)
    col, row = np.asarray(col, int), np.asarray(row, int)
    return pd.DataFrame({"b10": ndimage.uniform_filter(mask, _odd(12, pixel))[row, col], "b30": ndimage.uniform_filter(mask, _odd(30, pixel))[row, col]})


def _bilinear(layer: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return ndimage.map_coordinates(np.asarray(layer, float), [np.asarray(y, float) - 0.5, np.asarray(x, float) - 0.5], order=1, mode="nearest")


def ndvi_inputs(layers: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray, cell_x: float, cell_y: float) -> pd.DataFrame:
    """NDVI percentiles at the positions and mean of the median within a square of 30 m.

    ``layers``: arrays of NDVI for ``p90``, ``p50`` and ``p10`` on one grid. ``x``, ``y``: positions in cells of this grid
    (cell i spans i to i + 1). ``cell_x``, ``cell_y``: size of a cell in meters.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = {k: _bilinear(layers[k], x, y) for k in NDVI_COLUMNS}
    steps = (-12.0, -6.0, 0.0, 6.0, 12.0)
    out["p50m"] = np.mean([_bilinear(layers["p50"], x + a / cell_x, y + b / cell_y) for a in steps for b in steps], axis=0)
    return pd.DataFrame(out)
