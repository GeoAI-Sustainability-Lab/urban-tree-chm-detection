"""Correction of a released 1 m canopy height map at urban trees with public layers.

Two steps: co-registration of the map by image date (``coregister``) and additive fusion of the co-registered map with
annual Sentinel-2 greenness and building footprints (``inputs``, ``fusion``).
"""
from .coregister import Displacement, building_surface, correlation, displacement, ndvi_surface, peak
from .fusion import adjust_share, contributions, load_model, predict, tree_height, tree_probability
from .inputs import building_inputs, map_inputs, ndvi_inputs, pixel_size

__version__ = "2.0.0"
__all__ = [
    "Displacement", "adjust_share", "building_inputs", "building_surface", "contributions", "correlation", "displacement",
    "load_model", "map_inputs", "ndvi_inputs", "ndvi_surface", "peak", "pixel_size", "predict", "tree_height", "tree_probability",
]
