"""Fits the additive model again for every city left out, from the sampled positions in data/positions alone, and compares probabilities, threshold, and rates with the published values.
Needs scikit-learn and joblib (python -m pip install "scikit-learn<1.14" joblib). usage: python scripts/refit_models.py [processes]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workflow"))
from model import Fusion, weights  # noqa: E402

INPUTS = ["m5", "m9", "c10", "c30", "p90", "p50", "p10", "p50m", "b10", "b30"]
GRID = np.linspace(0.05, 0.97, 185)


def fit(T, city, y, use):
    """probabilities of one city from the model of all other cities"""
    a = use & (T.city != city).values
    model = Fusion(False, INPUTS).fit(T[a], y[a], weights(T.city.values[a], y[a]))
    return model.score(T[(T.city == city).values])


def rates(hit, T, kind):
    """share of the checked labels of one class that is mapped as a tree, by city"""
    k = (T.checked_als == 1) & (T.kind == kind)
    return pd.Series(hit)[k.values].groupby(T.city[k].values).mean()


if __name__ == "__main__":
    T = pd.concat([pd.read_csv(p) for p in sorted((ROOT / "data" / "positions").glob("*.csv.gz"))], ignore_index=True)
    y = (T.kind != "empty").values.astype(int)
    use = (T.kind != "tree_lt8").values
    cities = T.city.unique()
    parts = Parallel(int(sys.argv[1]) if len(sys.argv) > 1 else 2)(delayed(fit)(T, c, y, use) for c in cities)
    p = np.full(len(T), np.nan)
    for c, v in zip(cities, parts):
        p[(T.city == c).values] = v
    J = [(rates(p > t, T, "tree_ge8") - rates(p > t, T, "empty")).mean() for t in GRID]
    t = float(GRID[int(np.argmax(J))])
    big = (T.kind == "tree_ge8").values
    result = dict(threshold=t, detection_rate=rates(p > t, T, "tree_ge8").mean(), false_positive_rate=rates(p > t, T, "empty").mean(),
                  median_detection_rate_56=pd.Series(p > t)[big].groupby(T.city[big].values).mean().median())
    expected = json.loads((ROOT / "data" / "expected.json").read_text(encoding="utf-8"))
    published = dict(threshold=json.loads((ROOT / "src" / "urbantreechm" / "model.json").read_text(encoding="utf-8"))["tree"]["threshold"],
                     **{k: expected[k]["corrected"] for k in list(result)[1:]})
    print(f"{len(T)} positions in {len(cities)} cities; largest difference of a probability {np.abs(p - T.probability.values).max():.4f}")
    for k, v in result.items():
        print(f"{k:28s} refitted {v:.4f}   published {published[k]:.4f}")
    sys.exit(int(any(abs(v - published[k]) > 0.002 for k, v in result.items())))
