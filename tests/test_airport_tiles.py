"""Check the packaged apron archive and native Protomaps precedence offline."""

import json
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from earth_nightlights import aprons, tiles

from tests.test_tiles import box, vector_tile


class AirportTilesTest(unittest.TestCase):
    def test_archive_matches_the_settings_and_holds_all_rings(self):
        with ZipFile(aprons.ARCHIVE) as z:
            info = json.loads(z.read("manifest.json"))
            self.assertEqual(info["snapshot"], aprons.CONFIG["snapshot"])
            self.assertEqual(info["units_per_cell"], aprons.UNITS)
            mapped = set(info["polygon_counts"])
            self.assertFalse(mapped.intersection(info["missing"]))
            self.assertEqual(
                mapped,
                {key for entries in info["cells"].values() for key, _, _ in entries},
            )
            for ident in mapped:
                points, sizes = json.loads(z.read(ident + ".json"))
                self.assertEqual(len(points), sum(sizes), ident)
                self.assertGreaterEqual(min(sizes), 3, ident)

    def test_native_aprons_skip_polygon_reads(self):
        cell = (454, 201)
        raw = vector_tile([("landuse", 3, {"kind": "apron"}, [box(4, 4, 56, 56)])])
        [(key, xy, sizes)] = tiles.tile_features(raw, tiles.LAYERS)
        g = {key: (xy, np.array(sizes), None)}
        low = np.array(cell) * aprons.UNITS
        candidates = [("local", low, low + aprons.UNITS)]
        with patch.object(aprons, "ZipFile") as read:
            aprons.supplement(cell, g, candidates)
            read.assert_not_called()

    def test_other_airport_in_same_cell_does_not_block_haneda(self):
        cell = (454, 201)
        xy = np.array(box(0, 0, 1, 1)) / 100
        g = {"apron": (xy, np.array([4]), None)}
        choices = aprons.candidates(cell)
        aprons.supplement(cell, g, choices)
        self.assertGreater(
            tiles.mask(g, "apron", 2048)[1600:1900, 1500:1800].sum(), 500
        )
        np.testing.assert_array_equal(g["apron"][0][:4], xy)
        first = g["apron"]
        aprons.supplement(cell, g, choices)
        self.assertIs(g["apron"], first)

    def test_shared_polygon_has_the_same_global_coordinates(self):
        for key, entries in aprons.manifest()["cells"].items():
            x, y = map(int, key.split("-"))
            for item in entries:
                if item not in aprons.candidates((x + 1, y)):
                    continue
                a, b = {}, {}
                aprons.supplement((x, y), a, [item])
                aprons.supplement((x + 1, y), b, [item])
                np.testing.assert_array_equal(a["apron"][0], b["apron"][0] + [1, 0])
                return
        self.fail("Expected an airport spanning neighboring cells")
