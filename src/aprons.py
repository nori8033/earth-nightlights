"""Use packaged OSM apron outlines only where Protomaps has no native coverage."""

import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .settings import SOURCES

CONFIG = SOURCES["aprons"]
ARCHIVE = Path(__file__).with_name("aprons.zip")
UNITS = CONFIG["units_per_cell"]


@lru_cache(maxsize=1)
def manifest():
    """Read the snapshot and Z9 index once per worker. Rings stay compressed."""
    with ZipFile(ARCHIVE) as archive:
        return json.loads(archive.read("manifest.json"))


def candidates(cell):
    return manifest()["cells"].get(f"{cell[0]}-{cell[1]}", ())


def supplement(cell, geometry, airports):
    """Fill missing apron polygons separately for each airport in the cell."""
    missing = []
    native = geometry.get("apron")
    if native is not None:
        points, sizes, _ = native
        starts = np.cumsum(sizes) - sizes
        low = np.minimum.reduceat(points, starts, axis=0)
        high = np.maximum.reduceat(points, starts, axis=0)
    for ident, lower, upper in airports:
        if native is not None:
            left = np.asarray(lower) / UNITS - cell
            right = np.asarray(upper) / UNITS - cell
            if np.any(np.all((high > left) & (low < right), axis=1)):
                continue
        missing.append(ident)
    if missing:
        rings = [] if native is None else [native[:2]]
        with ZipFile(ARCHIVE) as archive:
            for ident in missing:
                xy, sizes = json.loads(archive.read(ident + ".json"))
                rings.append((np.asarray(xy) / UNITS - cell, sizes))
        points, sizes = zip(*rings, strict=True)
        geometry["apron"] = np.vstack(points), np.concatenate(sizes), None
