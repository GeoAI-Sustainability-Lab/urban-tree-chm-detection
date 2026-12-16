"""Tree-level evaluation of global 1 m canopy height maps (CHMs) against tree inventories.

The package holds the functions used in the evaluation: the window-maximum detection rule, the background
adjustment, the isotonic crown-size detection function, the airborne LiDAR presence check, interval
estimates, and the local-sample calibration of a city detection rate.
"""
from .background import abbott
from .calibrate import correct_count, local_sample_rate
from .crown import crossing, detection_function
from .detection import detected, ground_sampling_distance, window_ground_width, window_maximum
from .stats import bootstrap_ratio, wilson

__all__ = [
    "abbott",
    "bootstrap_ratio",
    "correct_count",
    "crossing",
    "detected",
    "detection_function",
    "ground_sampling_distance",
    "local_sample_rate",
    "wilson",
    "window_ground_width",
    "window_maximum",
]
__version__ = "0.1.0"
