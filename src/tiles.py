"""Read Z12 Protomaps features in Z9 cell coordinates.

Hilbert order packs a cell's 64 tiles into one range. Keep the tile overlap
for roads and shorelines. Lower zooms can omit tunnel flags.
"""

import gzip
import json
from collections import defaultdict

import cv2
import numpy as np
from pmtiles.tile import Compression, TileType, deserialize_header, zxy_to_tileid

from .ranges import raster_ranges
from .settings import PARAMETERS, SOURCES

TILES = SOURCES["tiles"]
ZOOM = TILES["zoom"]
SPLIT = 1 << (ZOOM - 9)
HEADER = TILES["header_bytes"]
SHARED = TILES["shared_tile_bytes"]

OSM = PARAMETERS["osm"]
ROADS = frozenset(OSM["major_roads"] + OSM["local_roads"])
LAND = {kind: use for use, kinds in OSM["land_use"].items() for kind in kinds}
LAYERS = ("water", "roads", "landuse", "pois")


def varints(data):
    """Decode a packed sequence of unsigned protobuf integers."""
    raw = np.frombuffer(data, np.uint8)
    ends = np.flatnonzero(raw < 128)
    if not len(ends):
        return np.empty(0, np.int64)
    starts = np.concatenate(([0], ends[:-1] + 1))
    shifts = 7 * (np.arange(len(raw)) - np.repeat(starts, ends - starts + 1))
    return np.add.reduceat((raw & 127).astype(np.int64) << shifts, starts)


def directory(data):
    """Return tile ids, run lengths, lengths and offsets as arrays."""
    values = varints(gzip.decompress(data))
    ids, runs, lengths, offsets = values[1:].reshape(4, values[0])
    # A zero offset continues directly after the preceding entry.
    explicit = np.maximum.accumulate(np.where(offsets > 0, np.arange(len(ids)), 0))
    before = np.cumsum(lengths) - lengths
    offsets = offsets[explicit] - 1 + before - before[explicit]
    return np.cumsum(ids), runs, lengths, offsets


def read(src, start, length):
    src.ensure(start, start + length)
    src.file.seek(start)
    data = src.file.read(length)
    if len(data) != length:
        raise ValueError("Truncated Protomaps archive")
    return data


def archive_header(src):
    header = deserialize_header(read(src, 0, 127))
    if (
        header["tile_type"] != TileType.MVT
        or header["tile_compression"] != Compression.GZIP
        or header["internal_compression"] != Compression.GZIP
        or not header["min_zoom"] <= ZOOM <= header["max_zoom"]
    ):
        raise ValueError(f"Expected gzip vector tiles including zoom {ZOOM}")
    return header


def archive_sources(asset):
    """Identify the archive and its OpenStreetMap snapshot for the region record."""
    with raster_ranges(asset, asset.protomaps, HEADER) as src:
        header = archive_header(src)
        info = json.loads(
            gzip.decompress(
                read(src, header["metadata_offset"], header["metadata_length"])
            )
        )
    snapshot = info.get("planetiler:osm:osmosisreplicationtime")
    if not snapshot:
        raise ValueError("The Protomaps archive does not name its OpenStreetMap date")
    return {
        "tiles_schema": f"{info.get('name')} {info.get('version')} z{ZOOM}",
        "osm_snapshot": snapshot,
    }


def cell_name(x, y):
    """Name the cached part of an archive that holds one cell."""
    return f"z9-{x}-{y}.pmtiles"


def read_cell(asset, x, y):
    """Return the compressed tiles of one Z9 cell, normally from one data request."""
    places = {
        zxy_to_tileid(ZOOM, x * SPLIT + i, y * SPLIT + j): (i, j)
        for i in range(SPLIT)
        for j in range(SPLIT)
    }
    first, last = min(places), max(places)
    entries = {}
    with raster_ranges(asset, asset.protomaps, HEADER) as src:
        header = archive_header(src)

        def visit(offset, length):
            ids, runs, lengths, offsets = directory(read(src, offset, length))
            start = max(0, np.searchsorted(ids, first, "right") - 1)
            for i in range(start, np.searchsorted(ids, last, "right")):
                offset, length = int(offsets[i]), int(lengths[i])
                if not runs[i]:
                    visit(header["leaf_directory_offset"] + offset, length)
                for tile in range(max(first, ids[i]), min(last + 1, ids[i] + runs[i])):
                    entries[tile] = header["tile_data_offset"] + offset, length

        visit(header["root_offset"], header["root_length"])
        # The planet archive holds every tile. A gap is missing input, not empty land.
        if entries.keys() != places.keys():
            raise ValueError(f"Vector tiles do not cover {x},{y}")
        spans = []
        for offset, length in sorted(set(entries.values())):
            if spans and offset == spans[-1][1]:
                spans[-1][1] += length
            else:
                spans.append([offset, offset + length])
        data = {a: read(src, a, b - a) for a, b in spans if b - a < SHARED}
    large = [span for span in spans if span[0] not in data]
    if large:
        with raster_ranges(asset, asset.protomaps, 0, name=cell_name(x, y)) as src:
            data |= {a: read(src, a, b - a) for a, b in large}
    tiles = {}
    for tile, (offset, length) in entries.items():
        start = max(a for a in data if a <= offset)
        tiles[places[tile]] = data[start][offset - start : offset - start + length]
    return tiles


def varint(data, pos):
    """Decode one unsigned protobuf integer and return it with the next position."""
    value = shift = 0
    while True:
        byte = data[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
        shift += 7


def integers(data):
    """Decode a short packed sequence faster than numpy can."""
    if data.isascii():
        return list(data)
    values, pos = [], 0
    while pos < len(data):
        value, pos = varint(data, pos)
        values.append(value)
    return values


def fields(data):
    """Yield the field numbers and raw values of one protobuf message."""
    pos = 0
    while pos < len(data):
        key, pos = varint(data, pos)
        if key & 7 == 0:
            value, pos = varint(data, pos)
            yield key >> 3, value
            continue
        if key & 7 == 2:
            size, pos = varint(data, pos)
        else:
            size = {1: 8, 5: 4}[key & 7]
        yield key >> 3, data[pos : pos + size]
        pos += size


def classify(layer, shape, tags):
    """Name the group of one vector tile feature. Bridges form their own groups."""
    kind, detail = tags.get("kind"), tags.get("kind_detail") or ""
    if layer == "roads" and shape == 2 and not tags.get("is_tunnel"):
        road = detail.removesuffix("_link")
        if road in ROADS:
            return f"{road}/bridge" if tags.get("is_bridge") else road
    elif layer == "water" and shape == 3 and kind in OSM["water"]:
        return "water"
    elif layer == "landuse" and shape == 3:
        return "apron" if kind == "apron" else LAND.get(kind)
    elif layer == "buildings" and shape == 3:
        return "airport_building"
    elif layer == "pois" and shape == 1 and kind == "terminal":
        return "terminal"
    elif layer == "pois" and shape == 1 and kind == "station":
        return "station"
    return None


def paths(geometry):
    """Decode tile commands into vertices and the vertex count of each path."""
    # Most individual features are too short to amortize vectorized decoding.
    values = (
        np.asarray(integers(geometry), np.int64)
        if len(geometry) < 96
        else varints(geometry)
    )
    coordinates = np.ones(len(values), bool)
    sizes = []
    pos = 0
    while pos < len(values):
        command, count = int(values[pos]) & 7, int(values[pos]) >> 3
        coordinates[pos] = False
        pos += 1
        if command == 1:
            sizes.extend([1] * count)
        elif command == 2:
            sizes[-1] += count
        if command != 7:
            pos += 2 * count
    steps = values[coordinates]
    return np.cumsum(((steps >> 1) ^ -(steps & 1)).reshape(-1, 2), 0), sizes


def tile_features(data, names):
    """Yield group, vertices as tile fractions and path sizes."""
    for number, layer in fields(gzip.decompress(data)):
        if number != 3:
            continue
        parts = defaultdict(list)
        for key, value in fields(layer):
            parts[key].append(value)
        name = parts[1][0].decode()
        if name not in names:
            continue
        extent = parts[5][0] if parts[5] else 4096
        keys = [key.decode() for key in parts[3]]
        for feature in parts[2]:
            feature = dict(fields(feature))
            tags = {}
            pairs = integers(feature.get(2, b""))
            for key, value in zip(pairs[::2], pairs[1::2], strict=True):
                if keys[key] in ("kind", "kind_detail", "is_bridge", "is_tunnel"):
                    kind, value = next(fields(parts[4][value]))
                    tags[keys[key]] = value.decode() if kind == 1 else value
            if group := classify(name, feature.get(3), tags):
                points, sizes = paths(feature[4])
                yield group, points / extent, sizes


def cell_geometry(asset, x, y, *, airport=False):
    """Collect path vertices, sizes and tile corners in fractions of a Z9 cell."""
    groups = defaultdict(lambda: ([], [], []))
    for tile, data in read_cell(asset, x, y).items():
        corner = np.array(tile) / SPLIT
        features = list(tile_features(data, LAYERS))
        # Terminal frontage uses buildings in the same Protomaps payload.
        if any(key == "apron" or (airport and key == "air") for key, _, _ in features):
            features.extend(tile_features(data, ("buildings",)))
        for key, points, sizes in features:
            groups[key][0].append(corner + points / SPLIT)
            groups[key][1].extend(sizes)
            groups[key][2].extend([corner] * len(sizes))
    return {
        key: (np.concatenate(points), np.array(sizes), np.array(corners))
        for key, (points, sizes, corners) in groups.items()
    }


def fill(paths, size):
    """Fill polygons at pixel centers. Winding lets features overlap and have holes."""
    points, sizes, _ = paths
    ends = np.cumsum(sizes)
    following = np.arange(1, len(points) + 1)
    following[ends - 1] = ends - sizes
    # Shift by half a pixel so that centers fall on whole numbers.
    x, y = (points * size - 0.5).T
    top = np.ceil(np.minimum(y, y[following])).clip(0, size).astype(int)
    bottom = np.ceil(np.maximum(y, y[following])).clip(0, size).astype(int)
    edges = np.flatnonzero(bottom > top)
    count = (bottom - top)[edges]
    rows = np.arange(count.sum()) - np.repeat(
        np.cumsum(count) - count - top[edges], count
    )
    a = np.repeat(edges, count)
    b = following[a]
    cols = x[a] + (rows - y[a]) * (x[b] - x[a]) / (y[b] - y[a])
    cols = np.ceil(cols).clip(0, size).astype(int)
    winding = np.bincount(
        rows * (size + 1) + cols, np.sign(y[b] - y[a]), size * (size + 1)
    ).reshape(size, size + 1)
    return np.cumsum(winding, 1)[:, :size] != 0


def mask(geometry, key, side):
    """Fill one group of polygons, or return an empty mask."""
    if key in geometry:
        return fill(geometry[key], side)
    return np.zeros((side, side), bool)


def lines(geometry, keys, side):
    """Draw one-pixel lines for the given road groups."""
    result = np.zeros((side, side), np.uint8)
    for key in set(keys) & geometry.keys():
        points, sizes, _ = geometry[key]
        vertices = np.rint(points * side).astype(np.int32)
        ends = np.cumsum(sizes)
        parts = [vertices[a:b] for a, b in zip(ends - sizes, ends, strict=True)]
        cv2.polylines(result, parts, False, 1)
    return result > 0
