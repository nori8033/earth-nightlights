"""Read annual night light from one global raster and list the cells it lights.

Samples are 15 arcseconds apart and hold whole nW/cm2/sr. Zero means that the
producer found no light above the background. North and south of the product the
light is unknown. Columns continue across the antimeridian.
"""

import math
from contextlib import contextmanager

import numpy as np
import rasterio as rio
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt

from .grid import HALF_CELLS, grid
from .ranges import ensure_blocks, raster_ranges
from .settings import OBS, SOURCES, WORLD_CELLS

SOURCE = SOURCES["night_lights"]
STEP = SOURCE["samples_per_degree"]
WIDTH, HEIGHT = SOURCE["width"], SOURCE["height"]
FIRST_ROW = SOURCE["first_row"]
MARGIN = 3


@contextmanager
def opened(cache):
    """Check the grid and that the whole block index was fetched."""
    header = SOURCE["header_bytes"]
    with raster_ranges(cache, SOURCE["url"], header) as src:
        with rio.open(src.path) as ds:
            a, b, c, d, e, f = ds.transform[:6]
            if (
                ds.crs != rio.crs.CRS.from_epsg(4326)
                or ds.shape != (HEIGHT, WIDTH)
                or not np.allclose((a, b, d, e), (1 / STEP, 0, 0, -1 / STEP))
                or math.dist((c, f), SOURCE["origin"]) > 1 / STEP
                or ds.nodata is None
            ):
                raise ValueError(
                    f"Unexpected VIIRS grid. Expected {WIDTH} × {HEIGHT} samples"
                    " as described under [night_lights] in sources.toml"
                )
            levels = len(ds.overviews(1))
        # COG data starts with the smallest overview.
        options = {"overview_level": levels - 1} if levels else {}
        with rio.open(src.path, **options) as ds:
            start = int(ds.get_tag_item("BLOCK_OFFSET_0_0", "TIFF", bidx=1) or 0)
        if not 0 < start <= header:
            raise ValueError("Unexpected night light block index")
        yield src


def radiance(ds, window):
    """Convert to nW/cm2/sr. Samples outside the product become NaN."""
    raw = ds.read(1, window=window)
    scale = ds.scales[0] / SOURCE["units_per_radiance"]
    return np.where(raw == ds.nodata, np.nan, np.maximum(raw, 0) * np.float32(scale))


def coverage_z9(window):
    """Intersect the selected area with the usable raster in fractional Z9 units."""
    x, y, w, h = window

    def edge(row):
        latitude = SOURCE["origin"][1] - row / STEP
        return HALF_CELLS * (1 - math.asinh(math.tan(math.radians(latitude))) / math.pi)

    north = min(y + h, max(y, edge(FIRST_ROW)))
    return [x, north, x + w, max(north, min(y + h, edge(HEIGHT)))]


def sample_window(extent):
    """Cover Z9 cells with some context as left, top, right and bottom samples."""
    x, y, w, h = extent
    west, east = (360 * i / WORLD_CELLS - 180 for i in (x, x + w))
    north, south = (
        math.degrees(math.atan(math.sinh(math.pi * (1 - j / HALF_CELLS))))
        for j in (y, y + h)
    )
    lon, lat = SOURCE["origin"]
    return (
        math.floor((west - lon) * STEP) - MARGIN,
        math.floor((lat - north) * STEP) - MARGIN,
        math.ceil((east - lon) * STEP) + MARGIN,
        math.ceil((lat - south) * STEP) + MARGIN,
    )


def project(raw, source, extent, side=OBS):
    """Exclude rejected samples from the interpolation denominator. Preserve real zeros."""
    shape, transform = grid(extent, side)
    valid = np.isfinite(raw)

    def warp(data):
        result = np.zeros(shape, "f")
        reproject(
            data.astype("f"),
            result,
            src_transform=source,
            src_crs="EPSG:4326",
            dst_transform=transform,
            dst_crs="EPSG:3857",
            resampling=Resampling.bilinear,
            # Otherwise GDAL adapts these to the window and cells differ by job.
            tolerance=0,
            XSCALE=1,
            YSCALE=1,
        )
        return result

    weights = warp(valid)
    values = warp(np.where(valid, raw, 0))
    missing = weights <= 1e-6
    # A neighboring cell must never supply an entire cell of invented observations.
    w, h = extent[2:]
    absent = missing.reshape(h, side, w, side).all(axis=(1, 3))
    unsupported = absent.repeat(side, 0).repeat(side, 1)
    np.divide(values, weights, out=values, where=~missing)
    if missing.any() and not missing.all():
        nearest = distance_transform_edt(
            missing, return_distances=False, return_indices=True
        )
        values[missing] = values[tuple(nearest[:, missing])]
    values[unsupported] = np.nan
    return values


def layers(raw, source, extent):
    """Project radiance onto the observation grid and list cells without any."""
    reference = project(raw, source, extent)
    x, y = extent[:2]
    cells = []
    for j, i in np.argwhere(np.isnan(reference[::OBS, ::OBS])).tolist():
        cells.append([x + i, y + j])
        # Finite padding for the renderer only. Persist the cell status separately.
        box = np.s_[j * OBS : (j + 1) * OBS, i * OBS : (i + 1) * OBS]
        reference[box] = 0
    return {"unobserved": cells, "reference": reference}


def night_light(cache, extent):
    """Return the radiance grid for a window of Z9 cells."""
    left, top, right, bottom = sample_window(extent)
    raw = np.full((bottom - top, right - left), np.nan, "f")
    t, b = max(top, FIRST_ROW), min(bottom, HEIGHT)
    if t < b:
        with opened(cache) as src:
            for turn in range(left // WIDTH, (right - 1) // WIDTH + 1):
                l, r = max(left, turn * WIDTH), min(right, (turn + 1) * WIDTH)
                window = Window(l - turn * WIDTH, t, r - l, b - t)
                if not src.complete:
                    with rio.open(src.path) as ds:
                        ensure_blocks(src, ds, 1, window)
                with rio.open(src.path) as ds:
                    raw[t - top : b - top, l - left : r - left] = radiance(ds, window)
    lon, lat = SOURCE["origin"]
    transform = rio.Affine(
        1 / STEP, 0, lon + left / STEP, 0, -1 / STEP, lat - top / STEP
    )
    return layers(raw, transform, extent)


def lit_cells(cache, *, extent=None):
    """List Z9 cells that contain or adjoin a lit sample, in reading order.

    Scan only the requested sample window, one row of blocks at a time.
    """

    def spans(windows, side):
        # Keep one sample of context. Interpolation carries light across an edge.
        return [(w[side] + MARGIN - 1, w[side + 2] - MARGIN + 1) for w in windows]

    x0, y0, width, height = extent or (0, 0, WORLD_CELLS, WORLD_CELLS)
    rows = spans([sample_window((0, y, 1, 1)) for y in range(y0, y0 + height)], 1)
    columns = spans(
        [sample_window((x, HALF_CELLS - 1, 1, 1)) for x in range(x0, x0 + width)], 0
    )
    left, right = columns[0][0], columns[-1][1]
    top, bottom = max(FIRST_ROW, rows[0][0]), min(HEIGHT, rows[-1][1])
    if top >= bottom:
        return []
    lit = np.zeros((height, right - left), bool)
    with opened(cache) as src:
        if extent is None and not src.complete:
            src.ensure(0, src.meta["size"])
        with rio.Env(GDAL_CACHEMAX=128), rio.open(src.path) as ds:
            stored = (
                SOURCE["lit_radiance"] * SOURCE["units_per_radiance"] / ds.scales[0]
            )
            # At the date line the padding samples come from the opposite edge.
            for turn in range(left // WIDTH, (right - 1) // WIDTH + 1):
                a, b = max(left, turn * WIDTH), min(right, (turn + 1) * WIDTH)
                for start in range(top, bottom, 512):
                    stop = min(start + 512, bottom)
                    window = Window(a - turn * WIDTH, start, b - a, stop - start)
                    if extent is not None and not src.complete:
                        ensure_blocks(src, ds, 1, window)
                    bright = ds.read(1, window=window) >= stored
                    for y, (first, last) in enumerate(rows):
                        lo, hi = max(first, start), min(last, stop)
                        if lo < hi:
                            lit[y, a - left : b - left] |= bright[
                                lo - start : hi - start
                            ].any(0)
    return [
        (x0 + x, y0 + y)
        for y, row in enumerate(lit)
        for x, (a, b) in enumerate(columns)
        if row[a - left : b - left].any()
    ]
