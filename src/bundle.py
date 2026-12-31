"""Copy the tiles of a finished atlas to XYZ paths or paired PMTiles archives."""

import json
import logging
import sqlite3
from contextlib import closing
from hashlib import sha256

from PIL import Image
from pmtiles.tile import zxy_to_tileid

from . import atlas, audit
from .checksums import file_sha256
from .output import (
    ATTRIBUTION,
    encode_webp,
    export,
    image_levels,
    pm_header,
    tile_order,
    write_pmtiles,
)
from .settings import BACKGROUND, TILE

log = logging.getLogger(__name__)


def bounds(db, zoom, highest):
    # A reduced zoom can spill over the date line or into a dark neighbor.
    left, top, right, bottom = db.execute(
        "SELECT min(x),min(y),max(x),max(y) FROM tiles WHERE zoom=?", (zoom,)
    ).fetchone()
    step = TILE << (highest - zoom)
    return left * step, top * step, (right + 1) * step, (bottom + 1) * step


def records(root, db, zooms, *, xyz):
    db.create_function("tile_id", 3, zxy_to_tileid, deterministic=True)
    query = "SELECT x,y,sha256,mask_sha256 FROM tiles WHERE zoom=? ORDER BY "
    for zoom in zooms:
        reader = atlas.Reader(root, zoom)
        if xyz:
            shift = max(0, zoom - atlas.BLOCK_ZOOM)
            rows = db.execute(query + "x>>?,y>>?,x,y", (zoom, shift, shift))
        else:
            rows = db.execute(query + "tile_id(zoom,x,y)", (zoom,))
        for x, y, *digests in rows:
            rgb, mask = reader.raw(x, y, digests)
            yield zoom, x, y, rgb, mask


def provenance(config):
    return {key: config[key] for key in ("sources", "build", "coverage_z9")}


def bundle(root, output, *, xyz=False):
    """Package both layers into an empty staging directory."""
    log.info("Packaging the world atlas")
    with closing(sqlite3.connect(root / "index.sqlite")) as db:
        config = atlas.configuration(db)
        highest = config["zoom"]
        for zoom in reversed(config["zooms"]):
            if atlas.expected(db, highest, zoom) - atlas.finished(db, zoom):
                raise ValueError(f"The atlas is not finished at Z{zoom}")
        zooms = [z for (z,) in db.execute("SELECT DISTINCT zoom FROM tiles ORDER BY 1")]
        if not zooms:
            raise ValueError("The atlas has no lit tiles")
        boxes = [bounds(db, zoom, highest) for zoom in zooms]
        left, top = (min(b[i] for b in boxes) for i in (0, 1))
        size = (max(b[2] for b in boxes) - left, max(b[3] for b in boxes) - top)
        info = {
            "attribution": ATTRIBUTION,
            "encoding": "webp",
            "render_zoom": highest,
            **provenance(config),
            "output_zooms": zooms,
            "tile_size": TILE,
        }
        pairs = records(root, db, zooms, xyz=xyz)
        with (output / "SHA256SUMS").open("w", encoding="ascii", newline="\n") as sums:
            if xyz:
                # Stream entries alongside the tiles, without a second pass over the tree.
                for z, x, y, rgb, dawn in pairs:
                    tile = atlas.member(z, x, y)
                    for name, data in ((tile, rgb), ("dawn/" + tile, dawn)):
                        path = output / name
                        path.parent.mkdir(exist_ok=True, parents=True)
                        path.write_bytes(data)
                        sums.write(f"{sha256(data).hexdigest()}  {name}\n")
                (output / "index.json").write_text(json.dumps(info, indent=2) + "\n")
                files = ["index.json"]
            else:
                header = pm_header(highest, (left, top), size, "webp")
                files = write_pmtiles(output, pairs, info, header)
            for name in files:
                sums.write(f"{file_sha256(output / name)}  {name}\n")


def regional_records(reader, bounds):
    """Fill unlit cells without allocating or compressing another dark image."""
    zoom = reader.zoom
    blank = (
        encode_webp(Image.new("RGB", (TILE, TILE), tuple(BACKGROUND)), zoom),
        encode_webp(Image.new("L", (TILE, TILE)), zoom),
    )
    for x, y in tile_order(zoom, bounds):
        digests = reader.db.execute(
            "SELECT sha256,mask_sha256 FROM tiles WHERE zoom=? AND x=? AND y=?",
            (zoom, x, y),
        ).fetchone()
        pair = reader.raw(x, y, digests) if digests else blank
        yield zoom, x, y, *pair


def bundle_region(root, folder, args, asset):
    """Preserve the requested tile coverage, including completely dark boxes."""
    area = args.area
    reader = atlas.Reader(root, area.zoom)
    with closing(reader.db):
        if reader.expected - reader.finished:
            raise ValueError("Unfinished regional atlas")
        left, top, right, bottom = area.pixel_bounds
        records = levels = None
        if args.format == "pmtiles" and len(args.zoom) == 1:
            records = regional_records(reader, area.bounds)
        else:
            levels = image_levels(*reader.images(area.bounds), (left, top), args.zoom)
        export(
            folder,
            args,
            levels,
            (left, top),
            (right - left, bottom - top),
            provenance(reader.config),
            records=records,
        )
        if args.verbose:
            audit.save_region(folder, reader, area.window, asset)
