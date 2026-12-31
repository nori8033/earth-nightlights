"""Store, look up, derive and bundle tiles of a small synthetic atlas."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from earth_nightlights import atlas, night_lights, stream
from earth_nightlights.bundle import bundle
from PIL import Image
from pmtiles.reader import MemorySource, Reader

LIGHT = Image.new("RGB", (256, 256), (255, 255, 255))
MASK = Image.new("L", (256, 256), 85)
CORNER = (0, 0)  # Planned cell in the first block, beside the date line.


class AtlasTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = sqlite3.connect(self.root / "index.sqlite")
        self.addCleanup(self.db.close)
        self.config = {
            "zoom": 11,
            "zooms": [10, 11],
            "coverage_z9": night_lights.coverage_z9((0, 0, 512, 512)),
            "sources": {"osm_snapshot": "now", "viirs": "annual.tif"},
            "build": {"version": 1},
        }
        atlas.start(self.db, self.config, [CORNER, (20, 0)])

    def store(self, block, tiles, zoom=11, **result):
        pair = atlas.encoded(LIGHT, MASK, zoom)
        results = [{"tiles": [(x, y, *pair) for x, y in tiles], **result}]
        atlas.write_block(self.db, self.root, zoom, block, results)

    def test_dark_missing_and_changed_tiles_differ(self):
        self.store((0, 0), [(0, 0)])
        read = atlas.Reader(self.root, 11)
        image, mask = read(0, 0)
        self.assertEqual(image.tobytes(), LIGHT.tobytes())
        self.assertEqual(mask.tobytes(), MASK.tobytes())
        self.assertIsNone(read(1, 0))  # In a finished block
        self.assertIsNone(read(1000, 1000))  # Outside the lit blocks
        with self.assertRaises(KeyError):
            read(80, 0)  # In a planned block that is unfinished
        atlas.verify(self.db, self.root)
        (self.root / "11/0-0.zip").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Changed archive"):
            atlas.verify(self.db, self.root)
        (self.root / "11/0-0.zip").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing archive"):
            atlas.verify(self.db, self.root)

    def test_missing_plan_and_unfinished_source_are_unknown(self):
        with self.assertRaisesRegex(KeyError, "Unfinished source"):
            atlas.Reader(self.root, 10)(500, 500)
        with self.assertRaisesRegex(ValueError, "outside the atlas plan"):
            atlas.Reader(self.root, 9)

    def test_dark_tiles_are_not_stored(self):
        dark = Image.new("RGB", (256, 256), (3, 5, 9))
        self.assertIsNone(atlas.encoded(dark, MASK, 11))

    def test_shared_edges_must_agree(self):
        self.store((0, 0), [], edges={"x/16/0": "a"})
        with self.assertRaisesRegex(ValueError, "shared edge"):
            self.store((1, 0), [], edges={"x/16/0": "b"})
        self.assertEqual(atlas.finished(self.db, 11), {(0, 0)})
        self.store((1, 0), [], edges={"x/16/0": "a"})

    def test_plan_is_fixed(self):
        atlas.start(self.db, self.config, [(20, 0), CORNER])
        for config, cells in (
            ({"zoom": 12}, [CORNER, (20, 0)]),
            (self.config, [CORNER]),
        ):
            with self.assertRaisesRegex(ValueError, "Changed inputs"):
                atlas.start(self.db, config, cells)

    def test_reduced_light_reaches_the_bundle(self):
        self.store((0, 0), [(0, 0)])
        with self.assertRaisesRegex(ValueError, "not finished"):
            bundle(self.root, self.root / "early.pmtiles")
        self.store((1, 0), [])
        with self.assertRaisesRegex(ValueError, "not finished at Z10"):
            bundle(self.root, self.root / "missing-level.pmtiles")
        stream.reader.cache_clear()
        self.assertEqual(list(atlas.reduction_tiles(self.db, 11, 10)), [(0, 0)])
        result = stream.derive_tile(self.root, 11, 10, 0, 0)
        atlas.write_block(self.db, self.root, 10, (0, 0), [result])
        target = self.root / "night.pmtiles"
        bundle(self.root, self.root)
        for path in (target, self.root / "night-dawn.pmtiles"):
            reader = Reader(MemorySource(path.read_bytes()))
            self.assertTrue(reader.header()["clustered"])
            for credit in (
                "Earth Nightlights",
                "GHSL",
                "VIIRS",
                "OpenStreetMap",
                "Protomaps",
            ):
                self.assertIn(credit, reader.metadata()["attribution"])
            for key in ("coverage_z9", "sources", "build"):
                self.assertEqual(reader.metadata()[key], self.config[key])
            for tile in ((11, 0, 0), (10, 0, 0)):
                self.assertIsNotNone(reader.get(*tile))
            self.assertIsNone(reader.get(11, 1, 0))


if __name__ == "__main__":
    unittest.main()
