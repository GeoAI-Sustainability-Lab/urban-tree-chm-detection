"""Positions with repeated records: one empty position per map pixel, and the match of a table of positions with the files of a city."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow"))
from positions import key, take, unique_pixels  # noqa: E402


def table():
    """two cities; in each, some empty positions and one tree share a pixel"""
    rows = []
    for city, x0 in (("a", 0), ("b", 100)):
        for i, (x, y, tree) in enumerate([(1, 1, 1), (2, 1, 0), (2, 1, 0), (2, 1, 1), (3, 1, 0), (2, 1, 0), (4, 1, 0), (4, 1, 0), (1, 1, 1)]):
            rows.append(dict(city=city, tree=tree, px=x0 + x, py=y, lon=(x0 + x) / 1e5, lat=y / 1e5, value=len(rows)))
    return pd.DataFrame(rows)


def test_one_empty_position_per_pixel_and_all_trees():
    T = table()
    U = unique_pixels(T, T.px, T.py)
    empty = U[U.tree == 0]
    assert not empty.duplicated(["city", "px", "py"]).any()
    assert (U.tree == 1).sum() == (T.tree == 1).sum()
    assert len(U) == len(T) - 6
    assert (T.value.values[U.i0.values] == U.value.values).all()


def test_same_pixel_in_two_cities_is_kept():
    T = table().assign(px=lambda d: d.px % 100)
    U = unique_pixels(T, T.px, T.py)
    assert (U[U.tree == 0].groupby("city").size() == 3).all()


@pytest.mark.parametrize("reduced", [False, True])
def test_take_matches_by_identifier(reduced):
    """the file of a city may hold all sampled positions or only those of the reduced table, in any order"""
    T = table()
    U = unique_pixels(T, T.px, T.py)
    full = T.assign(i0=np.arange(len(T)))
    for city in ("a", "b"):
        source = (U if reduced else full).query("city == @city")
        R = pd.DataFrame(dict(value=source.value.values)).assign(**key(source)).sample(frac=1, random_state=1)
        r = take(R, U, city)
        assert (r.value.values == U.value[U.city == city].values).all()
        assert (r.i0.values == U.i0[U.city == city].values).all()


def test_take_stops_at_a_wrong_file():
    T = table()
    U = unique_pixels(T, T.px, T.py)
    a = U[U.city == "a"]
    R = pd.DataFrame(dict(value=a.value.values)).assign(**key(a))
    with pytest.raises(ValueError, match="not b"):
        take(R, U, "b")
    with pytest.raises(ValueError, match="not in the file"):
        take(R.iloc[1:], U, "a")
    with pytest.raises(ValueError, match="repeated"):
        take(pd.concat([R, R.iloc[:1]]), U, "a")
    with pytest.raises(ValueError, match="coordinates"):
        take(R.assign(lon=R.lon + 1e-4), U, "a")
