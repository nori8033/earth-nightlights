"""Read GHSL building statistics for the zoom 11 grid from global rasters."""

import logging
import math

import numpy as np
import rasterio as rio
from rasterio.transform import array_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window

from .grid import CRS, grid
from .ranges import ensure_blocks, raster_ranges
from .settings import CELL, SOURCES

GHSL = SOURCES["ghsl"]
GHSL_GRID = rio.Affine(
    GHSL["pixel_m"], 0, GHSL["origin_m"][0], 0, -GHSL["pixel_m"], GHSL["origin_m"][1]
)


def projected_bounds(extent, crs):
    shape, transform = grid(extent, 512)
    return transform_bounds(CRS, crs, *array_bounds(*shape, transform))


def source_window(ds, extent):
    """Cover the projected extent with two samples of context for interpolation."""
    window = ds.window(*projected_bounds(extent, ds.crs))
    left, top = (
        max(0, math.floor(window.col_off) - 2),
        max(0, math.floor(window.row_off) - 2),
    )
    right = min(ds.width, math.ceil(window.col_off + window.width) + 2)
    bottom = min(ds.height, math.ceil(window.row_off + window.height) + 2)
    return Window(left, top, right - left, bottom - top)


def warp(ds, extent):
    """Interpolate linearly at a fixed scale, independent of the window size."""
    window = source_window(ds, extent)
    shape, transform = grid(extent, CELL)
    values = ds.read(1, window=window).astype("f")
    if ds.nodata is not None:
        values[values == ds.nodata] = 0
    result = np.zeros(shape, "f")
    # GDAL otherwise estimates a scale from the bounding box of the skewed source.
    # That smooths wide windows and gives one cell different values in each job.
    reproject(
        values,
        result,
        src_transform=ds.window_transform(window),
        src_crs=ds.crs,
        dst_transform=transform,
        dst_crs=CRS,
        resampling=Resampling.bilinear,
        tolerance=0,
        XSCALE=1,
        YSCALE=1,
    )
    return result


def cache_global_buildings(asset):
    """Finish all three GHSL transfers before any worker starts preparing cells."""
    for name, url in GHSL["url"].items():
        if url in asset.files:
            continue
        logging.getLogger(__name__).info("Checking complete GHSL raster %s", name)
        with raster_ranges(asset, url, 0) as src:
            src.ensure_full()


def building_statistic(asset, name, extent):
    """Read square or cubic meters per hectare for a window of Z9 cells."""
    with raster_ranges(asset, GHSL["url"][name], GHSL["index_bytes"]) as src:
        with rio.open(src.path) as ds:
            if (
                ds.crs != rio.crs.CRS.from_string(GHSL["crs"])
                or ds.transform != GHSL_GRID
                or ds.nodata is None
            ):
                raise ValueError("Unexpected building grid")
            levels = len(ds.overviews(1))
            window = source_window(ds, extent)
        # COG data starts with the smallest overview. An index reaching beyond the
        # fetched header would otherwise read as empty blocks.
        with rio.open(src.path, overview_level=levels - 1) as ds:
            start = int(ds.get_tag_item("BLOCK_OFFSET_0_0", "TIFF", bidx=1) or 0)
        if not 0 < start <= GHSL["index_bytes"]:
            raise ValueError("Unexpected built surface block index")
        if not src.complete:
            with rio.open(src.path) as ds:
                ensure_blocks(src, ds, 1, window)
    # The blocks are on disk. Reproject without making other workers wait.
    with rio.open(src.path) as ds:
        return warp(ds, extent)
