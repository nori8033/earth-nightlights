"""Spread the light of each lamp over its neighbors on the Z12 grid."""

import math

import cv2

from .settings import PARAMETERS

E = PARAMETERS["exposure"]


def spread(image, sigma):
    """Apply a Gaussian that ends at three standard deviations."""
    size = 2 * math.ceil(3 * sigma) + 1
    return cv2.GaussianBlur(image, (size, size), sigma, borderType=cv2.BORDER_REPLICATE)


def spread_native(points):
    """Split each lamp between its core and halo, including its dawn loss."""
    core = spread(points, E["core_sigma_px"])
    halo = spread(core, E["halo_sigma_px"])
    share = E["halo_share"]
    return cv2.addWeighted(core, 1 - share, halo, share, 0)
