"""Write one regional pyramid as images, XYZ paths or PMTiles v3."""

import hashlib
import json
import math
import struct
from contextlib import ExitStack
from io import BytesIO

from PIL import Image
from pmtiles.tile import Compression, TileType, zxy_to_tileid
from pmtiles.writer import write

from .checksums import file_sha256
from .pyramid import reduce_images
from .settings import RENDER_ZOOM, SOURCES, TILE, UNLIT

ATTRIBUTION = SOURCES["output"]["attribution"]
PMTILES = ("night.pmtiles", "night-dawn.pmtiles")


def encode_webp(image, zoom):
    buffer = BytesIO()
    image.save(
        buffer,
        "WEBP",
        lossless=True,
        method=2 if zoom == RENDER_ZOOM else 3,
        exact=True,
    )
    return buffer.getvalue()


def unlit(image):
    """Tell whether a tile is too dim to store in an atlas."""
    return image.convert("L").getextrema()[1] <= UNLIT


def tile_order(zoom, bounds):
    """Visit a rectangle in PMTiles ID order without storing the whole grid."""
    left, top, right, bottom = bounds

    def visit(z, x, y):
        span = 1 << (zoom - z)
        if (
            x * span >= right
            or (x + 1) * span <= left
            or y * span >= bottom
            or (y + 1) * span <= top
        ):
            return
        if z == zoom:
            yield x, y
            return
        # Each quadrant occupies a contiguous interval of the Hilbert curve.
        children = [(z + 1, 2 * x + i, 2 * y + j) for i in range(2) for j in range(2)]
        for child in sorted(children, key=lambda c: zxy_to_tileid(*c)):
            yield from visit(*child)

    yield from visit(0, 0, 0)


def tiles(image, mask, origin, *, zoom=None):
    """Align partial parent tiles to the world grid, leaving unknown RGB transparent."""
    left, top = origin
    x0, y0 = left // TILE, top // TILE
    x1 = (left + image.width + TILE - 1) // TILE
    y1 = (top + image.height + TILE - 1) // TILE
    if zoom is None:
        coords = ((x, y) for y in range(y0, y1) for x in range(x0, x1))
    else:
        coords = tile_order(zoom, (x0, y0, x1, y1))
    for x, y in coords:
        u, v = x * TILE - left, y * TILE - top
        box = u, v, u + TILE, v + TILE
        tile = image.crop(box)
        if u < 0 or v < 0 or u + TILE > image.width or v + TILE > image.height:
            alpha = Image.new("L", (TILE, TILE))
            alpha.paste(
                255,
                (
                    max(0, -u),
                    max(0, -v),
                    min(TILE, image.width - u),
                    min(TILE, image.height - v),
                ),
            )
            tile.putalpha(alpha)
        yield x, y, tile, mask.crop(box)


def pm_header(zoom, origin, size, encoding):
    world = TILE << zoom

    def latitude(row):
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * row / world))))

    x, y = origin
    return {
        "tile_type": TileType[encoding.upper()],
        "tile_compression": Compression.NONE,
        "min_lon_e7": round((360 * x / world - 180) * 1e7),
        "max_lon_e7": round((360 * (x + size[0]) / world - 180) * 1e7),
        "min_lat_e7": round(latitude(y + size[1]) * 1e7),
        "max_lat_e7": round(latitude(y) * 1e7),
    }


def encoded_tiles(levels):
    # A regional PMTiles archive includes every tile, even on dark rows.
    # Keep just the last tile of each layer so identical runs cost one encode.
    previous = {}

    def encode(image, zoom):
        key = zoom, image.mode
        if key not in previous or image != previous[key][0]:
            previous[key] = image, encode_webp(image, zoom)
        return previous[key][1]

    for zoom, image, mask, origin in levels:
        for x, y, rgb, dawn in tiles(image, mask, origin, zoom=zoom):
            yield (
                zoom,
                x,
                y,
                encode(rgb, zoom),
                encode(dawn, zoom),
            )


def write_pmtiles(folder, records, info, header):
    # Bind both layers to the same grid and encoded tiles in export order.
    grid = {
        k: v for k, v in info.items() if k not in ("sources", "build", "attribution")
    }
    release = hashlib.sha256(
        json.dumps(["earth-nightlights-v1", grid], sort_keys=True).encode()
    )
    with ExitStack() as stack:
        writers = [stack.enter_context(write(folder / n)) for n in PMTILES]
        for writer in writers:
            stack.callback(writer.tile_f.close)
        for zoom, x, y, rgb, dawn in records:
            tile_id = zxy_to_tileid(zoom, x, y)
            release.update(struct.pack(">Q", tile_id))
            for writer, data in zip(writers, (rgb, dawn), strict=True):
                release.update(struct.pack(">Q", len(data)))
                release.update(data)
                writer.write_tile(tile_id, data)
        for writer, filename in zip(writers, PMTILES, strict=True):
            writer.finalize(
                header.copy(),
                dict(
                    info,
                    name=filename,
                    release_id=release.hexdigest(),
                    layer_role="night_rgb"
                    if filename == PMTILES[0]
                    else "dawn_attenuation",
                    has_dawn=True,
                    format=info["encoding"],
                    type="overlay",
                ),
            )
    return PMTILES


def write_tiles(folder, levels, info):
    entries, omitted = [], []
    for zoom, image, mask, origin in levels:
        for x, y, rgb, dawn in tiles(image, mask, origin):
            if unlit(rgb):
                omitted.append([zoom, x, y])
                continue
            entry = {}
            for prefix, layer in (("", rgb), ("dawn/", dawn)):
                name = f"{prefix}{zoom}/{x}/{y}." + info["encoding"]
                raw = encode_webp(layer, zoom)
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
                entry["mask" if prefix else "path"] = name
                key = "mask_" if prefix else ""
                entry[key + "sha256"] = hashlib.sha256(raw).hexdigest()
                entry[key + "bytes"] = len(raw)
            entries.append(entry)
    index = dict(info, entries=entries, omitted_unlit=omitted)
    if len(info["output_zooms"]) == 1:
        index.update(
            zoom=zoom,
            origin=[v // TILE for v in origin],
            columns=(origin[0] % TILE + image.width + TILE - 1) // TILE,
            rows=(origin[1] % TILE + image.height + TILE - 1) // TILE,
            omitted_unlit=[xy[1:] for xy in omitted],
        )
    (folder / "index.json").write_text(json.dumps(index, indent=2) + "\n")


def image_levels(image, mask, origin, zooms):
    highest = max(zooms)
    for zoom in zooms:
        factor = 1 << (highest - zoom)
        yield (
            zoom,
            *reduce_images(image, mask, factor),
            tuple(v // factor for v in origin),
        )


def write_images(folder, levels, multiple):
    files = []
    for zoom, rgb, dawn, _ in levels:
        suffix = f"-z{zoom}" if multiple else ""
        for base, layer in (("night", rgb), ("dawn", dawn)):
            filename = f"{base}{suffix}.png"
            layer.save(folder / filename)
            files.append(filename)
    return files


def export(folder, args, levels, origin, size, provenance, *, records=None):
    zooms = args.zoom
    highest = zooms[-1]
    encoding = "png" if args.format == "png" else "webp"
    info = {
        "render_zoom": RENDER_ZOOM,
        "output_zooms": zooms,
        "pixel_origin": origin,
        "size": size,
        "encoding": encoding,
        "scheme": "XYZ",
        "tile_size": TILE,
        "attribution": ATTRIBUTION,
        **provenance,
    }
    if args.format == "pmtiles":
        header = pm_header(highest, origin, size, encoding)
        if records is None:
            records = encoded_tiles(levels)
        files = write_pmtiles(folder, records, info, header)
    elif args.format == "png":
        files = write_images(folder, levels, len(zooms) > 1)
    else:
        write_tiles(folder, levels, info)
        files = ["index.json"]
    info["sha256"] = {n: file_sha256(folder / n) for n in files}
    (folder / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
