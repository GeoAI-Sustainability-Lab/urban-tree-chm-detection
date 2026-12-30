"""Derived tables that follow from the sampled positions: classes of laser scanning height, distances to canopy, image dates, and the published rows of the repeated run."""
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = json.loads((ROOT / "src" / "urbantreechm" / "model.json").read_text(encoding="utf-8"))["tree"]["threshold"]


@pytest.fixture(scope="module")
def positions():
    T = pd.concat([pd.read_csv(p) for p in sorted((ROOT / "data" / "positions").glob("*.csv.gz"))], ignore_index=True)
    return T.assign(Released=T.m5_released >= 2, **{"Co-registered": T.m5 >= 2}, Corrected=T.probability > THRESHOLD)


@pytest.fixture(scope="module")
def cities():
    return pd.read_csv(ROOT / "tables" / "cities.csv", dtype={"Code or no.": str}).set_index("File")


def test_classes_of_laser_scanning_height(positions, cities):
    T = positions[(positions.checked_als == 1) & (positions.kind == "tree_ge8")]
    table = pd.read_csv(ROOT / "tables" / "als_height_classes.csv").set_index(["City", "ALS height"])
    assert table.Trees.sum() == len(T)
    for (city, high), d in T.groupby(["city", T.height_als_m >= 8]):
        row = table[table.index.get_level_values(0) == cities.City[city]]
        row = row[row.index.get_level_values(1).str.startswith("≥8") == high].iloc[0]
        assert row.Trees == len(d)
        for product in ("Released", "Co-registered", "Corrected"):
            assert row[f"Detected trees: {product}"] == d[product].sum()


def test_distance_to_canopy(positions):
    checked = (positions.checked_als == 1) & (positions.kind == "empty")
    assert (positions.canopy_distance_m.notna() == checked).all()
    assert positions.canopy_distance_m[checked].min() >= 4


def test_cities_and_image_dates(positions, cities):
    trees = positions[positions.kind == "tree_ge8"]
    for product in ("Released", "Co-registered", "Corrected"):
        rate = trees.groupby("city")[product].mean()
        assert (rate - cities[f"Detection, trees ≥8 m: {product}"].loc[rate.index]).abs().max() < 1e-3
    dates = pd.read_csv(ROOT / "tables" / "image_dates.csv")
    name = cities.City
    sampled = {(name[c], d) for c, d in positions[["city", "image_date"]].drop_duplicates().itertuples(index=False)}
    listed = set(zip(dates.City, dates["Image date"]))
    assert (len(listed), len(sampled), len(sampled & listed)) == (188, 175, 161)


def test_published_rows_of_the_repeated_run():
    columns = ["Detection rate (%)", "False positive rate (%)", "Youden index", "AUC", "Median detection rate (%)", "Cities improved"]
    run = pd.read_csv(ROOT / "tables" / "repeated_run.csv")
    for file, d in run[run.Run == "published"].groupby("Table"):
        table = pd.read_csv(ROOT / "tables" / file)
        table = table.set_index(table.columns[0])
        assert (table.loc[d.Row, columns].astype(float).values == d[columns].astype(float).values).all()
    assert (run.groupby(["Table", "Row"]).size() == 2).all()
