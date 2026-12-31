"""Convert a request to whole Z9 cells and half-open XYZ tile bounds."""

import argparse
import math
import re
from dataclasses import dataclass

from .settings import RENDER_ZOOM, TILE, WORLD_CELLS

MAX_LATITUDE = math.degrees(math.atan(math.sinh(math.pi)))
# Older argparse versions only recognize negative integers and decimals.
NEGATIVE_NUMBER = re.compile(r"^-(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")


def zoom_range(value):
    if not re.fullmatch(r"(?:[0-9]|1[012])(?:-(?:[0-9]|1[012]))?", value):
        raise argparse.ArgumentTypeError(
            "Use zoom 0–12 or an inclusive range such as 8-11"
        )
    limits = list(map(int, value.split("-")))
    if limits[0] > limits[-1]:
        raise argparse.ArgumentTypeError("Use an ascending zoom range")
    return range(limits[0], limits[-1] + 1)


def cell_side(zoom):
    """Pixels spanning one logical Z9 cell, including half a tile at Z8."""
    return (TILE << zoom) // WORLD_CELLS


def add_selection(parser):
    """Only a restart can infer the area from an existing request."""
    parser._negative_number_matcher = NEGATIVE_NUMBER
    area = parser.add_mutually_exclusive_group()
    area.add_argument(
        "--world", action="store_true", help="Build a resumable world atlas"
    )
    area.add_argument(
        "--point",
        type=float,
        nargs=2,
        metavar=("LAT", "LON"),
        help="Tile containing a point in degrees",
    )
    area.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
        help="All tiles intersecting a box in degrees",
    )


@dataclass(frozen=True)
class Selection:
    zoom: int
    window: tuple[int, int, int, int]
    bounds: tuple[int, int, int, int]

    @property
    def pixel_bounds(self):
        return tuple(v * TILE for v in self.bounds)


def _row(latitude, size):
    if latitude >= MAX_LATITUDE:
        return 0
    if latitude <= -MAX_LATITUDE:
        return size
    value = (1 - math.asinh(math.tan(math.radians(latitude))) / math.pi) * size / 2
    # An inverse-projected tile boundary may round just past the integer.
    nearest = round(value)
    return nearest if abs(value - nearest) <= 8 * math.ulp(size) else value


def _bbox(values, size):
    west, south, east, north = values
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Expected finite --bbox coordinates")
    if not (-180 <= west <= 180 and -180 <= east <= 180):
        raise ValueError("Longitude must be between -180 and 180 degrees")
    if west >= east:
        raise ValueError("Require west < east. Split antimeridian crossings at ±180°.")
    if not -90 <= south < north <= 90:
        raise ValueError("Require -90 <= south < north <= 90 degrees")
    if north <= -MAX_LATITUDE or south >= MAX_LATITUDE:
        raise ValueError("Bounding box lies outside Web Mercator coverage")

    return (
        math.floor((west + 180) * size / 360),
        math.floor(_row(north, size)),
        math.ceil((east + 180) * size / 360),
        math.ceil(_row(south, size)),
    )


def select(args, zoom):
    """Select whole output tiles and the minimum Z9 window that covers them."""
    if args.world:
        return None
    if not 8 <= zoom <= RENDER_ZOOM:
        raise ValueError("Regional zoom must be between 8 and 12")
    size = 1 << zoom
    side = cell_side(zoom)
    if args.point is not None:
        lat, lon = args.point
        if not (-MAX_LATITUDE <= lat <= MAX_LATITUDE and -180 <= lon <= 180):
            raise ValueError("Point outside Web Mercator coverage")
        # Tile boundaries belong to the tile east and south of the seam.
        x = min(size - 1, math.floor((lon + 180) * size / 360))
        y = min(size - 1, math.floor(_row(lat, size)))
        bounds = x, y, x + 1, y + 1
    else:
        bounds = _bbox(args.bbox, size)
    left, top, right, bottom = bounds
    if not (0 <= left < right <= size and 0 <= top < bottom <= size):
        raise ValueError(f"Empty selection or outside the zoom {zoom} XYZ grid")
    x, y = left * TILE // side, top * TILE // side
    width = math.ceil(right * TILE / side) - x
    height = math.ceil(bottom * TILE / side) - y
    return Selection(zoom, (x, y, width, height), bounds)
