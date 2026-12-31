"""Adjust neighborhood brightness once, leaving unlit pixels dark."""

import cv2
import numpy as np

from .optics import spread
from .settings import PARAMETERS

E = PARAMETERS["exposure"]
STEP = 4


def calibrate(luma, observed, local):
    """Bound the smoothed brightness error on a common projected grid."""
    size = luma.shape[1] // STEP, luma.shape[0] // STEP

    def reduce(a):
        return cv2.resize(a, size, interpolation=cv2.INTER_AREA)

    # Compare the square-root display targets of observed and predicted light.
    # Permit more gain in bright districts and on narrow peaks above local glow.
    sigma = E["sample_sigma_m"] / (STEP * E["filter_pixel_m"])
    predicted = 16 * np.sqrt(spread(reduce(luma), sigma))
    target = 16 * np.sqrt(spread(reduce(observed), sigma))
    residual = (target - predicted) / (predicted + 5)
    bright = np.clip((target - 64) / 64, 0, 1)  # Quarter to half display range.
    limit = E["max_gain"] + E["local_gain"] * np.maximum(bright, reduce(local))
    # Convert the display ratio back to a multiplier of linear power.
    gain = np.clip((1 + residual) ** 2, 0.2, limit)
    return cv2.resize(gain, luma.shape[::-1], interpolation=cv2.INTER_LINEAR)
