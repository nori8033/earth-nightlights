"""Read and rasterize synthetic vector tiles without any network requests.

The archive holds complete zoom 12 cells on both sides of the date line.
Coordinates in the fixtures are pixels of a 1024 px cell, 32 tile units each.
"""

import gzip
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from earth_nightlights import inputs, prepare, ranges, tiles
from earth_nightlights.regions import Region
from earth_nightlights.settings import CELL, OBS
from earth_nightlights.transfer import SourceCache
from pmtiles.tile import Compression, TileType, zxy_to_tileid
from pmtiles.writer import Writer

URL = "https://tiles.example/planet.pmtiles"
WEST, EAST = (511, 256), (0, 256)


def varint(value):
    out = bytearray()
    while value > 127:
        out.append(value & 127 | 128)
        value >>= 7
    return bytes([*out, value])


def message(*parts):
    """Encode (field, value) pairs as a protobuf message."""
    out = b""
    for field, value in parts:
        if isinstance(value, bytes):
            out += varint(field << 3 | 2) + varint(len(value)) + value
        else:
            out += varint(field << 3) + varint(value)
    return out


def geometry(paths, closed):
    """Encode paths given in cell pixels relative to the tile corner."""
    values = []
    last = np.zeros(2, int)
    for path in paths:
        points = np.array(path) * 32
        steps = np.diff(np.vstack((last, points)), axis=0)
        steps = ((steps << 1) ^ (steps >> 63)).tolist()
        values += [9, *steps[0], (len(points) - 1) << 3 | 2]
        values += [v for step in steps[1:] for v in step]
        values += [15] if closed else []
        last = points[-1]
    return b"".join(map(varint, values))


def vector_tile(features):
    """Encode (layer, shape, tags, paths) features."""
    layers = {}
    for layer, shape, tags, paths in features:
        layers.setdefault(layer, []).append((shape, tags, paths))
    out = b""
    for name, items in layers.items():
        keys, values, encoded = [], [], b""
        # Push the tag indexes beyond one byte as in dense city tiles.
        values += [message((1, b"other"))] * 150
        for shape, tags, paths in items:
            pairs = b""
            for key, value in tags.items():
                if key.encode() not in keys:
                    keys.append(key.encode())
                values.append(message((7, 1) if value is True else (1, value.encode())))
                pairs += varint(keys.index(key.encode())) + varint(len(values) - 1)
            encoded += message(
                (2, message((2, pairs), (3, shape), (4, geometry(paths, shape == 3))))
            )
        out += message(
            (
                3,
                message((15, 2), (1, name.encode()))
                + encoded
                + message(
                    *((3, k) for k in keys), *((4, v) for v in values), (5, 4096)
                ),
            )
        )
    return gzip.compress(out, mtime=0)


def box(left, top, right, bottom):
    return [(left, top), (right, top), (right, bottom), (left, bottom)]


OCEAN = [("water", 3, {"kind": "ocean"}, [box(0, 0, 128, 128)])]
CITY = [
    # A lake with an island, partly under a river polygon of a second feature.
    ("water", 3, {"kind": "water"}, [box(10, 10, 60, 60), box(20, 20, 40, 40)[::-1]]),
    ("water", 3, {"kind": "basin"}, [box(50, 10, 70, 60)]),
    ("water", 3, {"kind": "swimming_pool"}, [box(100, 100, 110, 110)]),
    ("water", 2, {"kind": "river"}, [[(0, 90), (128, 90)]]),
    ("landuse", 3, {"kind": "park"}, [box(80, 10, 90, 20)]),
    ("landuse", 3, {"kind": "forest"}, [box(100, 10, 110, 20)]),
    ("roads", 2, {"kind_detail": "motorway"}, [[(0, 70), (130, 70)]]),
    (
        "roads",
        2,
        {"kind_detail": "trunk_link", "is_bridge": True},
        [[(5, 80), (30, 80)], [(60, 80), (90, 80)]],
    ),
    (
        "roads",
        2,
        {"kind_detail": "primary", "is_tunnel": True},
        [[(0, 100), (130, 100)]],
    ),
    ("roads", 2, {"kind_detail": "residential"}, [[(0, 110), (130, 110)]]),
    ("roads", 2, {"kind_detail": "service"}, [[(0, 120), (130, 120)]]),
    ("pois", 1, {"kind": "station"}, [[(5, 5)]]),
    ("pois", 1, {"kind": "peak"}, [[(9, 9)]]),
]


def archive(cells):
    """Write a PMTiles archive. Cells map tile positions to feature lists."""
    out = io.BytesIO()
    writer = Writer(out)
    entries = {}
    for (x, y), places in cells.items():
        for i in range(8):
            for j in range(8):
                if (features := places.get((i, j), places.get("rest"))) is not None:
                    key = zxy_to_tileid(12, x * 8 + i, y * 8 + j)
                    entries[key] = vector_tile(features)
    for key, data in sorted(entries.items()):
        writer.write_tile(key, data)
    writer.finalize(
        {
            "tile_type": TileType.MVT,
            "tile_compression": Compression.GZIP,
            "min_zoom": 12,
            "max_zoom": 12,
        },
        {
            "name": "Test",
            "version": "1",
            "planetiler:osm:osmosisreplicationtime": "now",
        },
    )
    return out.getvalue() + bytes(16384)


class TilesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = SourceCache(self.root, protomaps=URL)
        # Neighboring rows are open ocean. The city touches the date line.
        cells = {
            (x, y): {"rest": OCEAN} for x in (510, 511, 0, 1) for y in (255, 256, 257)
        }
        cells[WEST] = {"rest": [], (7, 0): CITY, (6, 0): CITY}
        cells[EAST] = {"rest": OCEAN, (0, 0): CITY}
        self.serve(archive(cells))

    def serve(self, data):
        self.payload = data

        def receive(src, start, end):
            src.meta["size"] = len(data)
            self.requests.append((src.path.name, start, end))
            return data[start:end]

        self.requests = []
        patcher = patch.object(ranges.Ranges, "_receive", receive)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_groups_follow_feature_classes(self):
        groups = tiles.cell_geometry(self.cache, *WEST)
        self.assertEqual(
            set(groups),
            {"water", "green", "motorway", "trunk/bridge", "residential", "station"},
        )
        x = 7 * 128
        for s in (1, 2):
            with self.subTest(scale=s):
                side = s * CELL
                part = np.s_[: 128 * s, x * s : (x + 128) * s]
                water = np.zeros((128 * s, 128 * s), bool)
                water[10 * s : 60 * s, 10 * s : 70 * s] = True
                water[20 * s : 40 * s, 20 * s : 40 * s] = False
                np.testing.assert_array_equal(
                    tiles.mask(groups, "water", side)[part], water
                )
                green = np.zeros((128 * s, 128 * s), bool)
                green[10 * s : 20 * s, 80 * s : 90 * s] = True
                green[10 * s : 20 * s, 100 * s : 110 * s] = True
                np.testing.assert_array_equal(
                    tiles.mask(groups, "green", side)[part], green
                )
                # The road crosses the boundary between two tiles unbroken.
                road = tiles.lines(groups, ["motorway"], side)
                self.assertEqual(set(np.flatnonzero(road.any(1))), {70 * s})
                self.assertTrue(road[70 * s, 6 * 128 * s :].all())
                bridge = tiles.lines(groups, ["trunk/bridge", "absent"], side)[part][
                    80 * s
                ]
                self.assertTrue(bridge[5 * s : 30 * s].all())
                self.assertFalse(bridge[35 * s : 55 * s].any())
        points, _, corners = groups["station"]
        np.testing.assert_allclose(points * CELL, [[6 * 128 + 5, 5], [x + 5, 5]])
        np.testing.assert_allclose(corners, [[0.75, 0], [0.875, 0]])

    def test_repeated_reads_need_no_further_requests(self):
        first = tiles.read_cell(self.cache, *WEST)
        self.assertEqual(len(first), 64)
        self.assertLessEqual(len(self.requests), 3)
        count = len(self.requests)
        self.assertEqual(tiles.read_cell(self.cache, *WEST), first)
        self.assertEqual(len(self.requests), count)

    def test_same_basename_mirror_keeps_separate_ranges(self):
        mirror = SourceCache(
            self.root, protomaps="https://other.example/planet.pmtiles"
        )
        with patch.object(tiles, "SHARED", 0):
            original = tiles.read_cell(self.cache, *WEST)
            identity = tiles.archive_sources(self.cache)
            self.requests.clear()
            self.assertEqual(tiles.read_cell(mirror, *WEST), original)
            self.assertEqual(tiles.archive_sources(mirror), identity)
            self.assertTrue(self.requests)
            ranges.discard(mirror, mirror.protomaps, tiles.cell_name(*WEST))
            # Discarding the mirror's cell leaves the original cached.
            self.requests.clear()
            self.assertEqual(tiles.read_cell(self.cache, *WEST), original)
            self.assertFalse(self.requests)
            tiles.read_cell(mirror, *WEST)
            self.assertTrue(self.requests)

    def test_local_archive_needs_no_requests(self):
        remote = tiles.read_cell(self.cache, *WEST)
        path = self.root / "copy.pmtiles"
        path.write_bytes(self.payload)
        local = SourceCache(self.root / "local")
        inputs.load_inputs(local, protomaps=str(path))
        self.requests.clear()
        self.assertEqual(tiles.read_cell(local, *WEST), remote)
        self.assertEqual(
            tiles.archive_sources(local), tiles.archive_sources(self.cache)
        )
        ranges.discard(local, local.protomaps, tiles.cell_name(*WEST))
        self.assertTrue(path.exists())
        self.assertFalse(self.requests)
        path.write_bytes(self.payload[:200])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            tiles.read_cell(local, *WEST)

    def test_missing_tiles_are_not_empty_land(self):
        self.serve(archive({EAST: {(0, 0): CITY}}))
        with self.assertRaisesRegex(ValueError, "do not cover 0,256"):
            tiles.read_cell(self.cache, *EAST)

    def test_empty_cell(self):
        self.serve(archive({EAST: {"rest": []}}))
        groups = tiles.cell_geometry(self.cache, *EAST)
        self.assertEqual(groups, {})
        self.assertFalse(tiles.mask(groups, "water", CELL).any())

    def test_directory_offsets_and_leaves(self):
        # One explicit offset, two contiguous entries, then an earlier repeat.
        columns = [[5, 1, 2, 9], [1, 1, 3, 1], [10, 20, 30, 10], [101, 0, 0, 101]]
        data = varint(4) + b"".join(varint(v) for c in columns for v in c)
        ids, runs, lengths, offsets = tiles.directory(gzip.compress(data))
        self.assertEqual(ids.tolist(), [5, 6, 8, 17])
        self.assertEqual(runs.tolist(), columns[1])
        self.assertEqual(lengths.tolist(), columns[2])
        self.assertEqual(offsets.tolist(), [100, 110, 130, 100])
        self.assertEqual(tiles.varints(varint(1 << 40) + b"\3").tolist(), [1 << 40, 3])

    def test_prepared_region(self):
        light = {
            "unobserved": [],
            "reference": np.full((OBS, OBS), 20, "f"),
        }
        output = self.root / "511-256"
        statistic = patch.object(
            prepare, "building_statistic", return_value=np.full((CELL, CELL), 500, "f")
        )
        with (
            patch.object(prepare, "night_light", return_value=light),
            statistic as read,
        ):
            prepare.prepare(output, WEST, self.cache)
            self.assertEqual(
                {c.args[1] for c in read.call_args_list},
                {"built", "volume", "nonresidential"},
            )
            # A dark cell reads no geography.
            self.requests.clear()
            dark = prepare.prepare_cell(self.cache, EAST, np.zeros((OBS, OBS), "f"))
            self.assertFalse(self.requests)
            self.assertEqual(len(dark["lights"]), 0)
        region = Region(output)
        groups = tiles.cell_geometry(self.cache, *WEST)
        masks = prepare.feature_masks(groups, np.zeros((CELL, CELL)))
        lights = region.load(WEST, "lights")
        self.assertGreater(len(lights), 1000)
        np.testing.assert_array_equal(masks["water"], tiles.mask(groups, "water", CELL))
        self.assertTrue(masks["road"][70, 7 * 128 :].all())
        self.assertTrue(masks["bridge"][80, 7 * 128 + 5 : 7 * 128 + 30].all())
        self.assertEqual(tiles.archive_sources(self.cache)["osm_snapshot"], "now")
        # Source addresses stay out of the record that exports copy.
        self.assertNotIn("://", (output / "region.json").read_text())


if __name__ == "__main__":
    unittest.main()
