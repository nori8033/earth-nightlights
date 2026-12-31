"""Render every lit zoom 9 cell of a region or the world into a resumable atlas.

The world and regions share cell selection, preparation, rendering and seam
checks. Small regions keep individual cells for resuming within a block.
"""

import logging
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
from functools import lru_cache
from itertools import chain, zip_longest
from multiprocessing import get_context
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory

import cv2
from PIL import Image
from threadpoolctl import threadpool_limits

from . import atlas, tiles
from .geography import cache_global_buildings
from .inputs import build_record, source_info
from .night_lights import coverage_z9, lit_cells
from .output import encode_webp, encoded_tiles
from .output import tiles as split_tiles
from .prepare import prepare
from .pyramid import reduce_tile, reduce_tiles
from .ranges import discard
from .regions import Region, ring
from .render import render_tile_area
from .selection import cell_side
from .settings import BACKGROUND, TILE, WORLD_CELLS
from .transfer import lock, require_space

log = logging.getLogger(__name__)
# Disk space for the prepared lights and masks of one cell.
CELL_BYTES = 60_000_000


def directory(root, cell):
    return root / f"{cell[0]}-{cell[1]}"


def initialize_worker():
    cv2.setNumThreads(1)
    threadpool_limits(1)


def prepare_cell(root, cell, asset, *, checkpoint=False):
    """Place the lights of one cell, from which its neighbors take their margins."""
    prepare(directory(root, cell), cell, asset, checkpoint=checkpoint)


def render_tiles(root, cell, zoom, *, regional=False, checkpoint=False):
    """Render one cell and encode its lit tiles."""
    side = cell_side(zoom)
    region = Region(directory(root, cell))
    image, mask, edges = render_tile_area(region, cell, zoom, checkpoint=checkpoint)
    found = []
    origin = cell[0] * side, cell[1] * side
    if side < TILE:
        return {"quarter": (cell, image, mask), "edges": edges}
    if regional:
        # Regional PMTiles retain dim pixels below the world atlas cutoff.
        for _, x, y, rgb, dawn in encoded_tiles([(zoom, image, mask, origin)]):
            found.append((x, y, rgb, dawn))
        return {"tiles": found, "edges": edges}
    for x, y, rgb, dawn in split_tiles(image, mask, origin):
        if pair := atlas.encoded(rgb, dawn, zoom):
            found.append((x, y, *pair))
    return {"tiles": found, "edges": edges}


def assemble_z8(results):
    """Four Z9 cells share a Z8 tile. All four belong to the same Z5 block."""
    pairs = {}
    size = (TILE, TILE)
    for result in results:
        (x, y), image, mask = result["quarter"]
        key = x // 2, y // 2
        if key not in pairs:
            pairs[key] = Image.new("RGB", size, tuple(BACKGROUND)), Image.new("L", size)
        rgb, dawn = pairs[key]
        origin = x % 2 * image.width, y % 2 * image.height
        rgb.paste(image, origin)
        dawn.paste(mask, origin)
        yield {"tiles": [], "edges": result["edges"]}
    for (x, y), (rgb, dawn) in pairs.items():
        yield {"tiles": [(x, y, encode_webp(rgb, 8), encode_webp(dawn, 8))]}


@lru_cache(maxsize=1)
def reader(root, zoom):
    return atlas.Reader(root, zoom)


def derive_tile(root, source, zoom, x, y):
    """Reduce one tile from the selected source level."""
    pair = reduce_tile(reader(root, source), x, y, 1 << (source - zoom))
    pair = pair and atlas.encoded(*pair, zoom)
    return {"tiles": [(x, y, *pair)] if pair else []}


def plan(cells, done):
    """Group unfinished blocks into strips. Neighbors are shared within a strip."""
    strips = defaultdict(lambda: defaultdict(list))
    for cell in sorted(cells, key=lambda c: (c[1], c[0])):
        block = atlas.block_of(*cell, 9)
        if block not in done:
            strips[block[0]][block].append(cell)
    return [strips[key] for key in sorted(strips)]


def rows(cells):
    grouped = defaultdict(list)
    for cell in cells:
        grouped[cell[1]].append(cell)
    return list(grouped.values())


def needed(cells):
    return set(chain.from_iterable(map(ring, cells)))


def cell_checkpoints(area):
    """Keep per-cell checkpoints for requests smaller than one Z5 block."""
    return area is not None and area.window[2] * area.window[3] < 4 ** (
        9 - atlas.BLOCK_ZOOM
    )


def render_strips(root, db, pool, asset, strips, zoom, *, area=None):
    """Cache each prepared cell for one strip and share raw inputs across strips."""
    checkpoint = cell_checkpoints(area)
    reads = (
        Counter(
            cell
            for strip in strips
            for cell in needed(chain.from_iterable(strip.values()))
        )
        if area is None
        else None
    )

    def release(cell):
        if reads is None:
            return
        reads[cell] -= 1
        if not reads[cell]:
            discard(asset, asset.protomaps, tiles.cell_name(*cell))

    for strip in strips:
        work = (
            nullcontext(root / "cells")
            if checkpoint
            else TemporaryDirectory(dir=root, prefix=".strip-")
        )
        with work as tmp:
            Path(tmp).mkdir(exist_ok=True)
            blocks = render_blocks(Path(tmp), strip, pool, asset, zoom, release, area)
            for block, results in blocks:
                if zoom == 8:
                    results = assemble_z8(results)
                atlas.write_block(db, root, zoom, block, results)
                log.info(
                    f"Z{zoom} block {block[0]}-{block[1]}: {len(strip[block])} cells"
                )


def render_blocks(root, strip, pool, asset, zoom, release, area):
    """Consume each block before advancing so neighboring rows share prepared cells."""
    checkpoint = cell_checkpoints(area)
    uses = Counter(p for cells in strip.values() for cell in cells for p in ring(cell))
    ready = set()

    def submit(row):
        new = sorted(needed(row) - ready)
        require_space(root, len(new) * CELL_BYTES, asset.reserve)
        ready.update(new)
        return [
            (c, pool.submit(prepare_cell, root, c, asset, checkpoint=checkpoint))
            for c in new
        ]

    def results(cells):
        grouped = rows(cells)
        ahead = submit(grouped[0])
        for row, following in zip_longest(grouped, grouped[1:]):
            for cell, job in ahead:
                job.result()
                release(cell)
            jobs = [
                pool.submit(
                    render_tiles,
                    root,
                    c,
                    zoom,
                    regional=area is not None,
                    checkpoint=checkpoint,
                )
                for c in row
            ]
            # Keep the workers busy while the last cells of the row finish.
            ahead = submit(following) if following else []
            for job in jobs:
                yield job.result()
            for p in chain.from_iterable(map(ring, row)):
                uses[p] -= 1
                if not uses[p] and not checkpoint:
                    rmtree(directory(root, p))

    for block, cells in strip.items():
        yield block, results(cells)


def derive_group(root, source, levels, x, y, lowest):
    """Decode each source pair once for all unfinished direct reductions."""
    scales = {1 << (source - z): z for z in levels}
    result = defaultdict(list)
    root_factor = 1 << (source - lowest)
    groups = reduce_tiles(reader(root, source), x, y, scales, root_factor)
    for factor, i, j, images in groups:
        zoom = scales[factor]
        if pair := atlas.encoded(*images, zoom):
            result[zoom].append((i, j, *pair))
    return result


def derive_direct(root, db, pool, source, levels):
    """Share work within a Z5 block, keeping independent zoom checkpoints."""
    blocks = defaultdict(list)
    lowest = min(levels)
    for tile in atlas.reduction_tiles(db, source, lowest):
        blocks[atlas.block_of(*tile, lowest)].append(tile)
    done = {z: atlas.finished(db, z) for z in levels}
    for block in sorted(blocks):
        pending = [z for z in levels if block not in done[z]]
        if not pending:
            continue
        # Include the lowest level in the traversal even if it is complete.
        jobs = [
            pool.submit(derive_group, root, source, pending, *tile, lowest)
            for tile in sorted(blocks[block])
        ]
        for zoom in reversed(pending):
            results = ({"tiles": job.result()[zoom]} for job in jobs)
            atlas.write_block(db, root, zoom, block, results)
            log.info(f"Z{zoom} block {block[0]}-{block[1]}")


def derive(root, db, pool, source, zoom):
    """Reduce the highest level through Z8, then each successive overview."""
    blocks = defaultdict(set)
    for tile in atlas.reduction_tiles(db, source, zoom):
        blocks[atlas.block_of(*tile, zoom)].add(tile)
    source = atlas.reduction_source(source, zoom)
    for block in sorted(blocks.keys() - atlas.finished(db, zoom)):
        jobs = [
            pool.submit(derive_tile, root, source, zoom, *tile)
            for tile in sorted(blocks[block])
        ]
        results = (job.result() for job in jobs)
        atlas.write_block(db, root, zoom, block, results)
        log.info(f"Z{zoom} block {block[0]}-{block[1]}: {len(jobs)} tiles")


def show(cells, strips):
    pending = [list(chain.from_iterable(strip.values())) for strip in strips]
    log.info(
        f"{len(cells)} lit cells, {sum(map(len, pending))} to render"
        f" in {sum(map(len, strips))} blocks,"
        f" {sum(len(needed(c)) for c in pending)} to prepare"
    )


def atlas_config(sources, build, zooms, window=(0, 0, WORLD_CELLS, WORLD_CELLS)):
    return {
        "sources": sources,
        "build": build,
        "zoom": zooms[-1],
        "zooms": zooms,
        "coverage_z9": coverage_z9(window),
    }


def build_atlas(root, config, cells, workers, fill):
    """Fill the highest level, then derive the others. Finished blocks are kept."""
    root.mkdir(exist_ok=True, parents=True)
    zooms = config["zooms"]
    top = zooms[-1]
    with (
        lock(root / "run.lock"),
        closing(sqlite3.connect(root / "index.sqlite")) as db,
        ProcessPoolExecutor(
            workers,
            mp_context=get_context("spawn"),
            initializer=initialize_worker,
        ) as pool,
    ):
        atlas.start(db, config, cells)
        atlas.verify(db, root)
        fill(db, pool, plan(cells, atlas.finished(db, top)))
        direct = [z for z in zooms[:-1] if z >= 8]
        if len(direct) > 1:
            derive_direct(root, db, pool, top, direct)
        for zoom in reversed(zooms[:-1]):
            if zoom < 8 or len(direct) <= 1:
                derive(root, db, pool, top, zoom)


def produce(root, asset, zooms, workers, *, area=None):
    """Render the lit cells of a region or the world."""
    asset.root.mkdir(exist_ok=True, parents=True)
    if area is None:
        cells = lit_cells(asset)
        if not cells:
            raise ValueError("No cell contains light")
        window = {}
    else:
        cells = lit_cells(asset, extent=area.window)
        window = {"window": area.window}
    config = atlas_config(source_info(asset), build_record(asset), zooms, **window)

    def render(db, pool, strips):
        show(cells, strips)
        if strips and area is None:
            cache_global_buildings(asset)
        render_strips(root, db, pool, asset, strips, zooms[-1], area=area)

    build_atlas(root, config, cells, workers, render)
    return cells
