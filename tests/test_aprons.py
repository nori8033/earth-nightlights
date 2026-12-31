"""Offline checks for native airport polygons and apron mast placement."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from earth_nightlights import lamps, tiles


def rectangle(left, top, right, bottom, side=1):
    points = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
    return points / side, np.array([4]), np.zeros((1, 2))


class ApronTest(unittest.TestCase):
    def test_only_apron_polygons_supply_the_perimeter(self):
        self.assertEqual(tiles.classify("landuse", 3, {"kind": "apron"}), "apron")
        for kind in ("taxiway", "runway"):
            self.assertEqual(tiles.classify("landuse", 3, {"kind": kind}), "airstrip")
        self.assertEqual(
            list(lamps.apron_lights(None, {"air": None}, None, None, None)), []
        )

    def test_perimeter_frontage_and_spill(self):
        n = 128
        water = np.zeros((n, n), bool)
        water[80:, :] = True
        place = SimpleNamespace(
            fine={"water": water, "airstrip": np.zeros_like(water)},
            colors=lambda x, y, rng, draw: np.ones((len(x), 3)),
        )
        geometry = {
            "apron": rectangle(-10, 30, 110, 90, n),
            "airport_building": rectangle(1, 20, 110, 29, n),
        }

        def draw(level):
            return list(
                lamps.apron_lights(
                    place,
                    geometry,
                    np.full((n, n), level, "f"),
                    31,
                    np.random.default_rng(7),
                )
            )

        with patch.object(lamps, "SIDE", n):
            self.assertFalse(draw(0))
            plain = draw(90)
            geometry["terminal"] = (np.array([[55, 27]]) / n, None, None)
            lit = draw(90)
            x, y = lit[0][:2]
            self.assertGreater(len(x), len(plain[0][0]))
            self.assertTrue(((y == 30.5) | (x == 109.5)).all())
            self.assertEqual(len(set(zip(x, y, strict=True))), len(x))
            for group, repeat in zip(lit, draw(90), strict=True):
                u, v, power, _, off = group
                self.assertTrue(((u >= 0) & (u < 110) & (v >= 30) & (v < 80)).all())
                self.assertTrue((power > 0).all())
                self.assertEqual(off, 0)
                for a, b in zip(group, repeat, strict=True):
                    np.testing.assert_array_equal(a, b)

    def test_another_apron_does_not_move_existing_lamps(self):
        n = 128
        empty = np.zeros((n, n), bool)
        place = SimpleNamespace(
            fine={"water": empty, "airstrip": empty},
            colors=lambda x, y, rng, draw: np.stack([draw] * 3, 1),
        )
        old = rectangle(20, 75, 85, 100, n)
        new = rectangle(10, 10, 50, 40, n)

        def lights(area):
            groups = list(
                lamps.apron_lights(
                    place,
                    {"apron": area},
                    np.full((n, n), 85, "f"),
                    31,
                    np.random.default_rng(7),
                )
            )
            return np.vstack([np.column_stack(g[:4])[g[1] > 60] for g in groups])

        with patch.object(lamps, "SIDE", n):
            both = tuple(np.concatenate((a, b)) for a, b in zip(new, old, strict=True))
            np.testing.assert_array_equal(lights(old), lights(both))

    def test_beams_face_inward_and_stop_at_gaps(self):
        dry = np.zeros((20, 20), bool)
        dry[3:15] = True
        dry[9] = False
        dry[18, 14] = True
        row, col = np.array([3, 7, 18]), np.array([10, 0, 14])
        i, x, y, w, lit = lamps.apron_beams(dry, row, col, 31, 130)
        np.testing.assert_array_equal(lit, [True, True, False])
        np.testing.assert_allclose(np.bincount(i, w), [1, 1])
        self.assertTrue(dry[y, x].all())
        self.assertTrue((y < 9).all())
        self.assertTrue((y[i == 0] > 3).all())
        self.assertAlmostEqual(np.dot(x[i == 0], w[i == 0]), 10)
        self.assertTrue((np.hypot(x - col[i], y - row[i]) * 31 < 130).all())

    def test_fixture_and_ground_preserve_flux(self):
        n = 64
        empty = np.zeros((n, n), bool)
        place = SimpleNamespace(
            fine={"water": empty, "airstrip": empty},
            colors=lambda x, y, rng, draw: np.stack([draw] * 3, 1),
        )

        def draw():
            return list(
                lamps.apron_lights(
                    place,
                    {"apron": rectangle(10, 10, 50, 50, n)},
                    np.full((n, n), 85, "f"),
                    31,
                    np.random.default_rng(2),
                )
            )

        mast = lamps.LAMPS["masts"]["apron"]
        with patch.object(lamps, "SIDE", n):
            fixture, ground = draw()
            with patch.dict(mast, reach_m=1):
                (original,) = draw()
        np.testing.assert_allclose(fixture[2], original[2] * mast["direct_share"])
        for color, flux in zip(original[3][:, 0], original[2], strict=True):
            total = sum(g[2][g[3][:, 0] == color].sum() for g in (fixture, ground))
            self.assertAlmostEqual(total, flux)
