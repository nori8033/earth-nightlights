"""Combine regional PMTiles into the world atlas without rendering them again."""

import json
import logging
import math
import mmap
from collections import deque
from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image
from pmtiles.reader import MmapSource, Reader
from pmtiles.tile import deserialize_header, zxy_to_tileid

from . import atlas
from .checksums import file_sha256
from .inputs import viirs_digest
from .night_lights import lit_cells
from .output import PMTILES, unlit
from .settings import TILE, WORLD_CELLS
from .stream import atlas_config, build_atlas
from .tiles import directory

log = logging.getLogger(__name__)


class Archive:
    """Look up the stored bytes of single tiles in a finished PMTiles file."""

    def __init__(self, path):
        self.path = path
        with path.open("rb") as file:
            self.data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        self.header = deserialize_header(self.data[:127])
        parts = self.entries(self.header["root_offset"], self.header["root_length"])
        self.ids, self.runs, self.lengths, self.offsets = map(
            np.concatenate, zip(*parts, strict=True)
        )

    def entries(self, offset, length):
        ids, runs, lengths, offsets = directory(self.data[offset : offset + length])
        if runs.all():
            yield ids, runs, lengths, offsets
            return
        # The writer stores either tiles or leaf directories at the root.
        base = self.header["leaf_directory_offset"]
        for start, size in zip(offsets.tolist(), lengths.tolist(), strict=True):
            yield from self.entries(base + start, size)

    def count(self, zoom):
        """Count the tiles of one zoom."""
        first, end = (zxy_to_tileid(z, 0, 0) for z in (zoom, zoom + 1))
        return int(self.runs[(self.ids >= first) & (self.ids < end)].sum())

    def __call__(self, zoom, x, y):
        tile = zxy_to_tileid(zoom, x, y)
        i = np.searchsorted(self.ids, tile, "right") - 1
        if i < 0 or tile >= self.ids[i] + self.runs[i]:
            raise ValueError(f"Missing tile {zoom}/{x}/{y} in {self.path}")
        start = self.header["tile_data_offset"] + int(self.offsets[i])
        return self.data[start : start + int(self.lengths[i])]


def read_region(folder):
    """Check the files of one regional build and return its description."""
    try:
        manifest = json.loads((folder / "manifest.json").read_text())
    except FileNotFoundError:
        raise ValueError(f"{folder} is not a finished regional build") from None
    if not manifest["sha256"].keys() >= set(PMTILES):
        raise ValueError(f"{folder} holds no PMTiles. Generate it with -f pmtiles")
    if "build" not in manifest:
        raise ValueError(f"{folder}/manifest.json does not record its build")
    releases = []
    for name in PMTILES:
        if file_sha256(folder / name) != manifest["sha256"][name]:
            raise ValueError(f"Changed file {folder / name}")
        with (folder / name).open("rb") as file:
            releases.append(Reader(MmapSource(file)).metadata()["release_id"])
    if releases[0] != releases[1]:
        raise ValueError(f"The night and dawn archives of {folder} do not match")
    zoom = manifest["output_zooms"][-1]
    left, top = (v // TILE for v in manifest["pixel_origin"])
    width, height = (v // TILE for v in manifest["size"])
    for name in PMTILES:
        if Archive(folder / name).count(zoom) != width * height:
            raise ValueError(f"Missing tiles in {folder / name}")
    return {
        "folder": folder,
        "zoom": zoom,
        "bounds": (left, top, left + width, top + height),
        "release": releases[0],
        "build": manifest["build"],
        "sources": manifest["sources"],
    }


def read_regions(folders):
    """Accept only regions of one build, each given once."""
    regions = []
    releases = {}
    for folder in folders:
        region = read_region(folder)
        first = regions[0] if regions else region
        if region["release"] in releases:
            raise ValueError(f"{folder} repeats {releases[region['release']]}")
        if region["zoom"] != first["zoom"]:
            raise ValueError(f"{folder} and {first['folder']} end at different zooms")
        if region["build"] != first["build"]:
            raise ValueError(
                f"{folder} and {first['folder']} differ in renderer, settings or inputs"
            )
        releases[region["release"]] = folder
        regions.append(region)
    if regions[0]["zoom"] < 11:
        raise ValueError("Merge regions whose highest zoom is 11 or 12")
    return regions


def check_coverage(regions, cells):
    """Require every tile of every lit cell."""
    zoom = regions[0]["zoom"]
    covered = np.zeros((1 << zoom, 1 << zoom), bool)
    for region in regions:
        left, top, right, bottom = region["bounds"]
        covered[top:bottom, left:right] = True
    side = (1 << zoom) // WORLD_CELLS
    whole = covered.reshape(WORLD_CELLS, side, WORLD_CELLS, side).all((1, 3))
    missing = [(x, y) for x, y in cells if not whole[y, x]]
    if missing:
        x, y = missing[0]
        lat = math.degrees(math.atan(math.sinh(math.pi * (1 - (2 * y + 1) / 512))))
        lon = 360 * (x + 0.5) / WORLD_CELLS - 180
        raise ValueError(
            f"The regions miss {len(missing)} of {len(cells)} lit cells,"
            f" for example around latitude {lat:.2f}, longitude {lon:.2f}"
        )


@lru_cache(maxsize=32)
def archive(path):
    return Archive(path)


def copy_cell(regions, cell, zoom):
    """Take the lit tiles of one cell from the regions that hold them."""
    side = (1 << zoom) // WORLD_CELLS
    found = []
    for x in range(cell[0] * side, (cell[0] + 1) * side):
        for y in range(cell[1] * side, (cell[1] + 1) * side):
            pairs = {
                tuple(archive(folder / name)(zoom, x, y) for name in PMTILES)
                for folder, (left, top, right, bottom) in regions
                if left <= x < right and top <= y < bottom
            }
            if len(pairs) != 1:
                raise ValueError(f"The regions disagree at tile {zoom}/{x}/{y}")
            (pair,) = pairs
            with Image.open(BytesIO(pair[0])) as image:
                if not unlit(image.convert("RGB")):
                    found.append((x, y, *pair))
    return {"tiles": found}


def plan(asset, regions):
    """List the lit cells of the world after checking that the regions hold them."""
    if viirs_digest(asset) != regions[0]["build"]["inputs"]["viirs"]:
        raise ValueError("The regions use another VIIRS raster. Name it with --viirs")
    cells = lit_cells(asset)
    check_coverage(regions, cells)
    return cells


def merge(root, regions, cells, workers):
    """Copy the highest level into an atlas and derive the others."""
    build, zoom = regions[0]["build"], regions[0]["zoom"]
    config = atlas_config(regions[0]["sources"], build, list(range(zoom + 1)))
    side = (1 << zoom) // WORLD_CELLS

    def holders(cell):
        x, y = (v * side for v in cell)
        for region in regions:
            left, top, right, bottom = region["bounds"]
            if left < x + side and right > x and top < y + side and bottom > y:
                yield region["folder"], region["bounds"]

    def copy(db, pool, strips):
        for strip in strips:
            for block, group in strip.items():
                jobs = deque(
                    pool.submit(copy_cell, list(holders(cell)), cell, zoom)
                    for cell in group
                )
                results = (jobs.popleft().result() for _ in group)
                atlas.write_block(db, root, zoom, block, results)
                log.info(f"Z{zoom} block {block[0]}-{block[1]}: {len(group)} cells")

    build_atlas(root, config, cells, workers, copy)
