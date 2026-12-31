"""Relate logical zoom 9 cells to Web Mercator pixel grids."""

import math

from rasterio import Affine

from .settings import SIDE, WORLD_CELLS

CRS = "EPSG:3857"
HALF_M = 20037508.342789244  # Half of the Web Mercator world in meters.
HALF_CELLS = WORLD_CELLS // 2


def pixel_m(row, side=SIDE):
    """Ground meters per pixel at the center of a Z9 row."""
    mercator_y = math.pi * (1 - (row + 0.5) / HALF_CELLS)
    return HALF_M / (HALF_CELLS * side * math.cosh(mercator_y))


def grid(footprint, pixels):
    """Return array shape and pixel-to-Mercator transform for a window of cells."""
    x, y, width, height = footprint
    step = HALF_M / (HALF_CELLS * pixels)
    return (height * pixels, width * pixels), Affine(
        step,
        0,
        (x - HALF_CELLS) * pixels * step,
        0,
        -step,
        (HALF_CELLS - y) * pixels * step,
    )
