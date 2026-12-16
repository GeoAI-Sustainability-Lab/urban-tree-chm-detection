"""Recompute the airborne LiDAR check, the street-level presence check and the crown-function summary from the
released data, write the tables to outputs/tables, and compare every value with expected/results.json."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from urbantreechm.als import class_medians, summarise_run
from urbantreechm.stats import bootstrap_ratio, wilson

EXP = json.loads((ROOT / "expected" / "results.json").read_text(encoding="utf-8"))
OUT = ROOT / "outputs" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
failures: list[str] = []


def close(name: str, got, want, tol: float = 1e-9) -> None:
    if want is None or got is None:
        if want != got:
            failures.append(f"{name}: got {got}, expected {want}")
        return
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        if not (math.isfinite(float(got)) and abs(float(got) - float(want)) <= tol * max(1.0, abs(float(want)))):
            failures.append(f"{name}: got {got}, expected {want}")
    elif got != want:
        failures.append(f"{name}: got {got}, expected {want}")


# ---------------- airborne LiDAR check
runs = {}
for path in sorted((ROOT / "data" / "als" / "trees").glob("*.csv.gz")):
    runs[path.name[:-7]] = summarise_run(pd.read_csv(path))
for run, want in EXP["als"]["per_run"].items():
    for key, value in want.items():
        close(f"als.{run}.{key}", runs[run].get(key), value)
med = class_medians(runs, list(EXP["als"]["by_als_height_far5"]))
for cls, want in EXP["als"]["by_als_height_far5"].items():
    for key in ("median", "min", "max", "n"):
        close(f"als.class.{cls}.{key}", med[cls][key], want[key])
pd.DataFrame({r: {k: v for k, v in s.items() if not isinstance(v, (dict, list))} for r, s in runs.items()}).T.to_csv(OUT / "als_by_acquisition.csv")

# ---------------- street-level presence check, author as single rater (P = tree in window, N = no tree, U = not judgeable)
MAP = {"P": "P", "Y": "P", "N": "N", "A": "N", "U": "U"}
cells = pd.read_csv(ROOT / "data" / "streetview" / "cells.csv", dtype=str)
lab = pd.read_csv(ROOT / "data" / "streetview" / "labels_author.csv", dtype=str)
m = cells.merge(lab[["code", "label"]], on="code", how="left")
m["a"] = m["label"].map(MAP)
want = EXP["streetview_author"]
close("sv.n_cells", len(m), want["n_cells"])
judged = m[m["a"].isin(["P", "N"])].copy()
judged["y"] = (judged["a"] == "P").astype(int)
close("sv.judged", len(judged), want["judged"])
rows = []
for (city, stratum), g in m.groupby(["city", "stratum"]):
    n_p, n_n, n_u = int((g.a == "P").sum()), int((g.a == "N").sum()), int((g.a == "U").sum())
    p, lo, hi = wilson(n_p, n_p + n_n)
    key = f"{city}|{stratum}"
    for k, v in (("n", len(g)), ("judged", n_p + n_n), ("P", n_p), ("N", n_n), ("U", n_u), ("p", p), ("lo", lo), ("hi", hi)):
        close(f"sv.strata.{key}.{k}", v, want["strata"][key][k])
    rows.append({"city": city, "stratum": stratum, "n": len(g), "judged": n_p + n_n, "present": n_p, "share": p, "lo": lo, "hi": hi})
pd.DataFrame(rows).to_csv(OUT / "streetview_strata_author.csv", index=False)
rng = np.random.default_rng(want["seed"])
for city, num, den in (("taipei", "omitted", "detected"), ("taipei", "omitted_sunward", "detected"), ("dublin", "omitted", "detected"),
                       ("tokyo", "omitted", "detected"), ("lacounty", "lidar_unconfirmed", "lidar_present")):
    x = judged[(judged.city == city) & (judged.stratum == num)].y.values
    y = judged[(judged.city == city) & (judged.stratum == den)].y.values
    r, lo, hi = bootstrap_ratio(x, y, want["n_boot"], rng)
    key = f"{city}|{num}/{den}"
    for k, v in (("ratio", r), ("lo", lo), ("hi", hi), ("n_num", len(x)), ("n_den", len(y))):
        close(f"sv.ratio.{key}.{k}", v, want["ratios"][key][k])

# ---------------- crown-size detection function, summary over cities
pc = json.loads((ROOT / "data" / "crown" / "crown_function_by_city.json").read_text(encoding="utf-8"))
adj = [c for c in pc if pc[c]["c50_adj"] is not None and pc[c]["g"] is not None]
a = np.array([pc[c]["c50_adj"] for c in adj])
b = np.array([pc[c]["c50_adj_bins"] for c in adj])
gsd = np.array([pc[c]["gsd_m"] for c in adj])
raw = np.array([pc[c]["c50_raw"] for c in adj])
reached = [pc[c]["c90_adj"] for c in adj if pc[c]["c90_adj"] is not None and not math.isnan(pc[c]["c90_adj"])]
wc = EXP["crown_function"]
close("crown.n_cities_adj", len(adj), wc["n_cities_adj"])
close("crown.c50_adj.median", float(np.median(a)), wc["c50_adj"]["median"])
close("crown.c50_adj.q1", float(np.percentile(a, 25)), wc["c50_adj"]["q1"])
close("crown.c50_adj.q3", float(np.percentile(a, 75)), wc["c50_adj"]["q3"])
close("crown.rho_vs_bins", float(spearmanr(a, b)[0]), wc["rho_vs_bins"])
close("crown.rho_gsd", float(spearmanr(a, gsd)[0]), wc["rho_gsd"])
close("crown.c90_adj.median_reached", float(np.median(reached)), wc["c90_adj"]["median_reached"])
close("crown.cv_adj", float(np.std(a) / np.mean(a)), wc["cv_adj"])
close("crown.cv_raw_same", float(np.std(raw) / np.mean(raw)), wc["cv_raw_same"])
close("crown.shift.median", float(np.median(a - raw)), wc["shift"]["median"])
pd.DataFrame(pc).T.to_csv(OUT / "crown_function_by_city.csv")

# ---------------- headline values carried by the register
reg = json.loads((ROOT / "register" / "verified_facts.json").read_text(encoding="utf-8"))["facts"]
s1 = reg["S1.summary"]["value"]
close("headline.n_trees", s1["n_trees"], EXP["headline"]["n_trees"])
close("headline.v2_detection_city_median", 1 - s1["om_v2_all"]["median"], EXP["headline"]["v2_detection_city_median"])

if failures:
    print(f"{len(failures)} values differ from expected/results.json")
    for f in failures[:50]:
        print("  " + f)
    sys.exit(1)
print(f"Reproduced {len(runs)} ALS surveys, {len(rows)} street-level strata, 5 within-city ratios and the crown-function summary;"
      " all values match expected/results.json")
