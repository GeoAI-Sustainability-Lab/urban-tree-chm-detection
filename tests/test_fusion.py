import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from urbantreechm import adjust_share, building_inputs, contributions, load_model, map_inputs, ndvi_inputs, pixel_size, predict, tree_height, tree_probability

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def model():
    return load_model()


@pytest.fixture(scope="module")
def positions():
    return pd.concat([pd.read_csv(f) for f in sorted((DATA / "positions").glob("*.csv.gz"))], ignore_index=True)


def test_coefficients_reproduce_the_fitted_models(model):
    x = pd.read_csv(DATA / "example.csv")
    assert np.allclose(tree_probability(model, x), x.expected_probability, atol=1e-8)
    assert np.allclose(tree_height(model, x), x.expected_height_m, atol=1e-6)


def test_contributions_add_up(model):
    x = pd.read_csv(DATA / "example.csv").head(50)
    out = predict(x, model)
    logit = np.log(out.probability / (1 - out.probability))
    total = out[["contribution_map", "contribution_ndvi", "contribution_buildings"]].sum(axis=1) + model["tree"]["intercept"]
    assert np.allclose(logit, total)
    assert contributions(model["tree"], x).shape == (50, 10)


def test_missing_input_takes_the_median(model):
    x = pd.read_csv(DATA / "example.csv").head(3)
    a, b = x.copy(), x.copy()
    a["p90"] = np.nan
    b["p90"] = model["tree"]["terms"]["p90"]["median"]
    assert np.allclose(tree_probability(model, a), tree_probability(model, b))


def test_adjust_share():
    assert adjust_share(0.5, 0.2) == pytest.approx(0.2)
    assert adjust_share(0.8, 0.5) == pytest.approx(0.8)


def test_rates_of_the_released_positions(positions, model):
    expected = json.loads((DATA / "expected.json").read_text(encoding="utf-8"))
    assert len(positions) == expected["positions"] and positions.city.nunique() == 56
    threshold = model["tree"]["threshold"]
    decision = {"released": positions.m5_released >= 2, "coregistered": positions.m5 >= 2, "corrected": positions.probability > threshold}
    checked = positions.checked_als == 1
    for name, d in decision.items():
        for kind, key in (("tree_ge8", "detection_rate"), ("empty", "false_positive_rate")):
            k = checked & (positions.kind == kind)
            assert d[k].groupby(positions.city[k]).mean().mean() == pytest.approx(expected[key][name], abs=1e-9)
        big = positions.kind == "tree_ge8"
        assert d[big].groupby(positions.city[big]).mean().median() == pytest.approx(expected["median_detection_rate_56"][name], abs=1e-9)


def test_no_coordinates(positions):
    assert not {"lon", "lat", "x", "y", "species", "inventory_height"} & set(positions.columns)


def test_inputs_of_a_single_crown():
    chm = np.zeros((101, 101))
    chm[48:53, 48:53] = 9.0
    m = map_inputs(chm, [50, 54, 60], [50, 50, 50], pixel=1.0)
    assert m.m5.tolist() == [9.0, 9.0, 0.0]
    assert m.m9.tolist() == [9.0, 9.0, 0.0]
    assert m.c10.iloc[0] == pytest.approx(25 / 100, abs=0.01)
    b = building_inputs(chm > 0, [50], [50], pixel=1.0)
    assert b.b10.iloc[0] == pytest.approx(25 / 144, abs=0.01)


def test_ndvi_inputs_are_bilinear():
    grid = np.add.outer(np.arange(20) * 0.0, np.arange(20) * 0.01)
    out = ndvi_inputs({"p90": grid, "p50": grid, "p10": grid}, [10.5, 11.0], [10.5, 10.5], cell_x=8.0, cell_y=9.0)
    assert out.p90.tolist() == pytest.approx([0.10, 0.105])
    assert out.p50m.tolist() == pytest.approx([0.10, 0.105])


def test_pixel_size():
    assert pixel_size(0.0) == pytest.approx(1.1943285)
    assert pixel_size(60.0) == pytest.approx(1.1943285 / 2)
