"""Displacement of a canopy height map, estimated for one image date from public layers.

All pixels of one satellite image share a viewing geometry, so one displacement is estimated for each image date of a city.
Windows of the map are compared with two layers for every shift of up to ``MAX_SHIFT`` pixels: building footprints with
negative sign, because buildings exclude canopy, and the 90th percentile of annual NDVI, because greenness accompanies canopy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

MAX_SHIFT = 24          # pixels
MAX_HEIGHT = 25.0       # m, larger heights are set to this value before the comparison
SMOOTHING = 13          # pixels, mean filter of the map before the comparison with NDVI
AGREEMENT = 8.0         # m, largest difference between the two estimates
MIN_WINDOWS = 3         # windows per image date
BUILDING_SHARE = (0.02, 0.90)


def correlation(window: np.ndarray, layer: np.ndarray) -> np.ndarray | None:
    """Normalized cross-correlation of ``layer`` (n x n) with every part of ``window`` ((n + 2 s) x (n + 2 s)).

    Entry ``[s + v, s + u]`` belongs to the part of the window moved by ``u`` columns and ``v`` rows. ``None`` without contrast.
    """
    a, b = np.asarray(window, float), np.asarray(layer, float)
    if a.std() < 1e-6 or b.std() < 1e-6:
        return None
    a = a - a.mean()
    b = b - b.mean()
    ones = np.ones(b.shape)
    numerator = fftconvolve(a, b[::-1, ::-1], mode="valid")
    total = fftconvolve(a, ones, mode="valid")
    square = fftconvolve(a * a, ones, mode="valid")
    variance = np.maximum(square - total**2 / b.size, 0)
    denominator = np.sqrt(variance * (b * b).sum())
    return np.where(denominator > 1e-9, numerator / np.maximum(denominator, 1e-9), 0.0)


def building_surface(chm: np.ndarray, footprints: np.ndarray) -> np.ndarray | None:
    """Correlation of the map with building footprints of negative sign (1 inside a building, 0 outside)."""
    if not BUILDING_SHARE[0] < np.mean(footprints) < BUILDING_SHARE[1]:
        return None
    return correlation(np.minimum(chm, MAX_HEIGHT), -np.asarray(footprints, float))


def ndvi_surface(chm: np.ndarray, ndvi: np.ndarray) -> np.ndarray | None:
    """Correlation of the smoothed map with the 90th percentile of annual NDVI, resampled to the pixels of the map."""
    smooth = ndimage.uniform_filter(np.minimum(np.asarray(chm, float), MAX_HEIGHT), SMOOTHING, mode="mirror")
    return correlation(smooth, ndvi)


def peak(surface: np.ndarray) -> tuple[float, float, float]:
    """Shift (columns, rows) with the largest correlation, refined with a parabola, and the correlation itself."""
    row, col = np.unravel_index(int(np.nanargmax(surface)), surface.shape)

    def refine(left: float, center: float, right: float) -> float:
        curvature = left - 2 * center + right
        return 0.0 if curvature >= 0 else float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))

    inside_x, inside_y = 0 < col < surface.shape[1] - 1, 0 < row < surface.shape[0] - 1
    dx = refine(*surface[row, col - 1:col + 2]) if inside_x else 0.0
    dy = refine(*surface[row - 1:row + 2, col]) if inside_y else 0.0
    half_y, half_x = surface.shape[0] // 2, surface.shape[1] // 2
    return col + dx - half_x, row + dy - half_y, float(surface[row, col])


@dataclass(frozen=True)
class Displacement:
    """Displacement of the map in meters to the east and to the north. The co-registered map is read at x + displacement."""

    east: float
    north: float
    layers: int
    gap: float

    @property
    def length(self) -> float:
        return float(np.hypot(self.east, self.north))


def displacement(surfaces: dict[str, list[np.ndarray | None]], pixel: float, latitude: float, offsets: dict[str, tuple[float, float]]) -> Displacement:
    """Displacement of one image date from the correlation surfaces of its windows.

    ``surfaces``: lists of surfaces by layer (``"buildings"``, ``"ndvi"``). ``pixel``: ground size of a pixel (m).
    ``offsets``: constant offset of each layer relative to laser scanning (m, east and toward the pole), as in ``model.json``.
    """
    estimates = []
    for name, values in surfaces.items():
        kept = [v for v in values if v is not None and np.isfinite(v).all()]
        if len(kept) < MIN_WINDOWS:
            continue
        x, y, _ = peak(np.mean(kept, axis=0))
        east, pole = offsets[name]
        estimates.append((x * pixel - east, -y * pixel - np.sign(latitude) * pole))
    gap = float(np.hypot(*np.subtract(estimates[0], estimates[1]))) if len(estimates) == 2 else float("nan")
    if not estimates or gap > AGREEMENT:
        return Displacement(0.0, 0.0, 0, gap)
    east, north = np.mean(estimates, axis=0)
    return Displacement(float(east), float(north), len(estimates), gap)
