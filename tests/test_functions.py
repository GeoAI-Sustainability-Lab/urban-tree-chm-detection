import math

import numpy as np
import pandas as pd
import pytest

from urbantreechm import abbott, correct_count, crossing, detected, detection_function, ground_sampling_distance, wilson, window_maximum
from urbantreechm.als import summarise_run


def test_window_maximum_and_rule():
    chm = np.zeros((9, 9))
    chm[2, 2] = 5.0
    assert window_maximum(chm, 4, 4) == 5.0          # (2, 2) is inside the 5 x 5 window centred on (4, 4)
    assert window_maximum(chm, 5, 5) == 0.0          # and outside the window centred on (5, 5)
    assert detected([1.9, 2.0, np.nan]).tolist() == [False, True, False]


def test_ground_sampling_distance():
    assert ground_sampling_distance(0.0) == pytest.approx(1.194328566955879)
    assert ground_sampling_distance(60.0) == pytest.approx(1.194328566955879 / 2)


def test_abbott():
    assert abbott(0.6, 0.2) == pytest.approx(0.5)
    assert abbott(0.1, 0.2) == 0.0


def test_crossing_flags():
    assert crossing([1, 2, 3], [0.6, 0.7, 0.8], 0.5) == (1.0, "left")
    v, f = crossing([1, 2, 3], [0.2, 0.4, 0.6], 0.5)
    assert f == "ok" and v == pytest.approx(2.5)
    v, f = crossing([1, 2, 3], [0.2, 0.3, 0.4], 0.9)
    assert f == "not_reached" and math.isnan(v)


def test_detection_function_is_increasing_and_adjusted():
    crown = np.repeat([1.0, 3.0, 5.0, 7.0], 100)
    det = np.concatenate([np.r_[np.ones(k), np.zeros(100 - k)] for k in (30, 50, 80, 95)])
    raw = detection_function(crown, det)
    adj = detection_function(crown, det, g=0.2)
    assert np.all(np.diff(raw["detection"]) >= 0)
    assert raw["c50"] == (3.0, "ok")
    assert adj["c50"][0] > raw["c50"][0]


def test_correct_count():
    out = correct_count([2.0, 4.0], [1.0, 5.0], [0.2, 0.6], n_detected_on_map=40)
    assert out["mean_detection"] == pytest.approx(0.4)
    assert out["implied_trees"] == pytest.approx(100.0)


def test_wilson_bounds():
    p, lo, hi = wilson(30, 42)
    assert lo < p < hi and 0 < lo and hi < 1


def test_summarise_run_on_constructed_trees():
    df = pd.DataFrame({"tree_idx": range(6), "height_m": [5, 6, 7, 8, 9, 10], "v1_max5": [0, 0, 3, 3, 0, 4],
                       "v2_max5": [0, 3, 3, 3, 0, 4], "far5": [1, 1, 1, 0, 1, 1],
                       "als_max6": [1.0, 3.0, 9.0, 13.0, 2.5, np.nan], "als_max10": [2.5, 3.5, 9.5, 13.0, 3.0, np.nan]})
    s = summarise_run(df)
    assert s["n_trees"] == 6 and s["n_sampled"] == 5
    assert s["present6"] == pytest.approx(0.8) and s["present10"] == pytest.approx(1.0)
    assert s["om_v2_confirmed"] == pytest.approx(0.25)
