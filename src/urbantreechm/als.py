"""Airborne LiDAR presence check of inventoried trees and CHM detection by LiDAR height."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import wilson

ALS_CLASSES = [2, 4, 8, 12, 16, 20, 40]


def summarise_run(trees: pd.DataFrame, min_class_trees: int = 50) -> dict:
    """Summary of one LiDAR acquisition.

    ``trees`` holds one row per tree of the analysis population with columns ``v1_max5`` and ``v2_max5`` (CHM window
    maxima, m), ``far5`` (1 when the tree is more than 5 m from the nearest building), ``als_max6`` and ``als_max10``
    (maximum LiDAR height above ground within 6 m and 10 m squares, m; empty where the acquisition has no coverage)
    and, optionally, ``height_m`` (inventory height).
    """
    s = trees[trees["als_max6"].notna()].copy()
    pres6 = s["als_max6"] >= 2
    pres10 = s["als_max10"] >= 2
    m1 = s["v1_max5"] < 2
    m2 = s["v2_max5"] < 2
    far = s["far5"].astype(bool)
    k = int(pres6.sum())
    p, lo, hi = wilson(k, len(s))
    out = {
        "n_trees": len(trees),
        "n_sampled": len(s),
        "present6": float(pres6.mean()),
        "present6_ci": [p, lo, hi],
        "present10": float(pres10.mean()),
        "present6_far5": float(pres6[far].mean()),
        "n_far5": int(far.sum()),
        "om_v1_all": float(m1.mean()),
        "om_v2_all": float(m2.mean()),
        "om_v1_confirmed": float(m1[pres6].mean()),
        "om_v2_confirmed": float(m2[pres6].mean()),
        "om_v2_unconfirmed": float(m2[~pres6].mean()) if (~pres6).any() else None,
        "om_v2_confirmed_far5": float(m2[pres6 & far].mean()),
        "n_confirmed": int(pres6.sum()),
        "n_unconfirmed": int((~pres6).sum()),
    }
    out["diff_all_confirmed"] = out["om_v2_all"] - out["om_v2_confirmed"]
    out["share_undetected_confirmed"] = out["present6"] * out["om_v2_confirmed"] / out["om_v2_all"]
    if "height_m" in s and s["height_m"].notna().any():
        out["r_inv_als"] = float(s[["height_m", "als_max6"]].corr().iloc[0, 1])
    c = s[pres6]
    cls = pd.cut(c["als_max6"], ALS_CLASSES, right=False)
    by = {}
    for key, g in c.groupby(cls, observed=True):
        gf = g[g["far5"].astype(bool)]
        by[str(key)] = {
            "n": len(g),
            "om_v2": float((g["v2_max5"] < 2).mean()),
            "om_v1": float((g["v1_max5"] < 2).mean()),
            "om_v2_far5": float((gf["v2_max5"] < 2).mean()) if len(gf) else None,
            "n_far5": len(gf),
        }
    out["by_als_height"] = by
    return out


def class_medians(runs: dict, classes, min_class_trees: int = 50) -> dict:
    """Median over acquisitions of the far-from-building non-detection rate in each LiDAR height class."""
    res = {}
    for c in classes:
        v = [r["by_als_height"][c]["om_v2_far5"] for r in runs.values()
             if c in r["by_als_height"] and r["by_als_height"][c]["n_far5"] >= min_class_trees]
        res[c] = {"median": float(np.median(v)), "min": float(min(v)), "max": float(max(v)), "n": len(v)}
    return res
