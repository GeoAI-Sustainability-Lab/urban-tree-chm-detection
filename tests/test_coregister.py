import numpy as np
import pytest
from scipy import ndimage

from urbantreechm import building_surface, correlation, displacement, ndvi_surface, peak

S, M = 160, 24


def scene(seed=0):
    """Trees and buildings that do not overlap, on (S + 2 M) x (S + 2 M) pixels."""
    rng = np.random.default_rng(seed)
    n = S + 2 * M
    building = np.zeros((n, n))
    for _ in range(18):
        r, c = rng.integers(0, n - 24, 2)
        building[r:r + rng.integers(10, 24), c:c + rng.integers(10, 24)] = 1
    seeds = (rng.random((n, n)) > 0.996) & (building == 0)
    canopy = 12.0 * (ndimage.maximum_filter(seeds.astype(float), 9) * (building == 0))
    return canopy, building


def moved(a, dx, dy):
    """array whose content is moved by dx columns and dy rows"""
    return np.roll(np.roll(a, dy, 0), dx, 1)


def test_correlation_equals_the_definition():
    rng = np.random.default_rng(1)
    a, b = rng.random((14, 14)), rng.random((8, 8))
    surface = correlation(a, b)
    assert surface.shape == (7, 7)
    for v in range(7):
        for u in range(7):
            assert surface[v, u] == pytest.approx(np.corrcoef(a[v:v + 8, u:u + 8].ravel(), b.ravel())[0, 1], abs=1e-9)


def test_correlation_without_contrast():
    assert correlation(np.zeros((14, 14)), np.ones((8, 8))) is None


@pytest.mark.parametrize("dx,dy", [(0, 0), (5, -3), (-11, 8)])
def test_displacement_of_a_moved_map(dx, dy):
    surfaces = {"buildings": [], "ndvi": []}
    for seed in range(4):
        canopy, building = scene(seed)
        chm = moved(canopy, dx, dy)
        inner = slice(M, -M)
        surfaces["buildings"].append(building_surface(chm, building[inner, inner]))
        surfaces["ndvi"].append(ndvi_surface(chm, ndimage.uniform_filter(canopy, 13)[inner, inner]))
    d = displacement(surfaces, pixel=0.8, latitude=48.0, offsets={"buildings": (0.0, 0.0), "ndvi": (0.0, 0.0)})
    assert d.layers == 2
    assert d.east == pytest.approx(0.8 * dx, abs=0.6)
    assert d.north == pytest.approx(-0.8 * dy, abs=0.6)


def test_offsets_point_to_the_pole():
    surface = np.zeros((49, 49))
    surface[24, 24] = 1.0
    kwargs = dict(pixel=1.0, offsets={"ndvi": (0.5, -1.0)})
    north = displacement({"ndvi": [surface] * 3}, latitude=50.0, **kwargs)
    south = displacement({"ndvi": [surface] * 3}, latitude=-35.0, **kwargs)
    assert (north.east, north.north) == (-0.5, 1.0)
    assert (south.east, south.north) == (-0.5, -1.0)


def test_estimates_that_disagree_or_are_missing():
    a, b = np.zeros((49, 49)), np.zeros((49, 49))
    a[24, 24], b[24, 40] = 1.0, 1.0
    zero = {"buildings": (0.0, 0.0), "ndvi": (0.0, 0.0)}
    apart = displacement({"buildings": [a] * 3, "ndvi": [b] * 3}, pixel=1.0, latitude=0.0, offsets=zero)
    assert apart.layers == 0 and apart.length == 0 and apart.gap == pytest.approx(16.0)
    few = displacement({"buildings": [a] * 2, "ndvi": [None] * 5}, pixel=1.0, latitude=0.0, offsets=zero)
    assert few.layers == 0


def test_peak_between_pixels():
    x = np.arange(-24, 25)
    surface = -((x[None, :] - 3.3) ** 2) - (x[:, None] + 2.2) ** 2
    u, v, _ = peak(surface.astype(float))
    assert (u, v) == (pytest.approx(3.3), pytest.approx(-2.2))
