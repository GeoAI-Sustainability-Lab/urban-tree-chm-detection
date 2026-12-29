"""Additive fusion: tree probability and tree height as sums of ten cubic B-splines, from the coefficients in ``model.json``."""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

SOURCES = {"map": ("m5", "m9", "c10", "c30"), "ndvi": ("p90", "p50", "p10", "p50m"), "buildings": ("b10", "b30")}


def load_model(path: str | Path | None = None) -> dict:
    """Coefficients, threshold and constant offsets. Without a path, the coefficients fitted to all 56 cities."""
    source = resources.files(__package__).joinpath("model.json") if path is None else Path(path)
    return json.loads(source.read_text(encoding="utf-8"))


def contributions(part: dict, x: pd.DataFrame) -> pd.DataFrame:
    """Contribution of every input at every position (log-odds for ``model["tree"]``, meters for ``model["height"]``).

    Inputs are limited to the range of the knots, and a missing input takes the median of the training data.
    """
    out = {}
    for name, term in part["terms"].items():
        knots = np.array(term["knots"])
        value = np.asarray(x[name], float)
        value = np.where(np.isfinite(value), value, term["median"])
        spline = BSpline(knots, np.array(term["coefficients"]), 3)
        out[name] = spline(np.clip(value, knots[3], knots[-4])) + term["offset"]
    return pd.DataFrame(out, index=x.index)


def tree_probability(model: dict, x: pd.DataFrame) -> np.ndarray:
    """Probability that a tree stands at each position, for equal shares of trees and empty positions."""
    return 1 / (1 + np.exp(-(model["tree"]["intercept"] + contributions(model["tree"], x).sum(axis=1).to_numpy())))


def tree_height(model: dict, x: pd.DataFrame) -> np.ndarray:
    """Tree height (m)."""
    return model["height"]["intercept"] + contributions(model["height"], x).sum(axis=1).to_numpy()


def adjust_share(probability: np.ndarray, share: float) -> np.ndarray:
    """Probability for an actual share of trees among the positions (the coefficients refer to a share of one half)."""
    p = np.asarray(probability, float)
    return p * share / (p * share + (1 - p) * (1 - share))


def predict(x: pd.DataFrame, model: dict | None = None) -> pd.DataFrame:
    """Probability, decision, height and the contribution of each source to the log-odds."""
    model = model or load_model()
    parts = contributions(model["tree"], x)
    p = 1 / (1 + np.exp(-(model["tree"]["intercept"] + parts.sum(axis=1).to_numpy())))
    out = pd.DataFrame({"probability": p, "tree": (p > model["tree"]["threshold"]).astype(int), "height_m": tree_height(model, x)}, index=x.index)
    for source, names in SOURCES.items():
        out[f"contribution_{source}"] = parts[list(names)].sum(axis=1)
    return out
