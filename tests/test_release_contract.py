import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_lidar_tables_cover_the_reported_trees():
    exp = json.loads((ROOT / "expected" / "results.json").read_text(encoding="utf-8"))
    for run, want in exp["als"]["per_run"].items():
        df = pd.read_csv(ROOT / "data" / "als" / "trees" / f"{run}.csv.gz")
        assert len(df) == want["n_trees"]
        assert int(df["als_max6"].notna().sum()) == want["n_sampled"]


def test_streetview_labels_cover_all_cells():
    cells = pd.read_csv(ROOT / "data" / "streetview" / "cells.csv", dtype=str)
    for name in ("labels_author.csv", "labels_claude.csv", "labels_consensus.csv"):
        lab = pd.read_csv(ROOT / "data" / "streetview" / name, dtype=str)
        assert set(lab["code"]) == set(cells["code"])


def test_register_and_expected_agree():
    reg = json.loads((ROOT / "register" / "verified_facts.json").read_text(encoding="utf-8"))["facts"]
    exp = json.loads((ROOT / "expected" / "results.json").read_text(encoding="utf-8"))
    assert reg["S1.summary"]["value"]["n_trees"] == exp["headline"]["n_trees"]
    assert reg["S26.crown_tree"]["value"]["summary"]["c50_adj"]["median"] == exp["crown_function"]["c50_adj"]["median"]
