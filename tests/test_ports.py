"""Check projected mast and ground positions after production subpixel rounding."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from earth_nightlights import lamps as e


class PortTest(unittest.TestCase):
    def setUp(self):
        self.light = np.full((12, 12), 100, "f")
        self.fine = {
            k: np.zeros_like(self.light, bool)
            for k in ("industry", "rail", "airstrip", "pier", "water")
        }
        self.place = SimpleNamespace(
            cell=(454, 201),
            fine=self.fine,
            shore=np.zeros_like(self.light),
            colors=lambda x, *_: np.ones((len(x), 3)),
        )

    def draw(self):
        rng = np.random.default_rng(self.place.cell)
        groups = []
        with patch.object(e, "SIDE", len(self.light)):
            # Coarse pixels make every eligible mast pass the sampling test.
            for x, y, flux, _, _, stream in e.floodlights(
                self.place, self.light, rng, 150
            ):
                stream.random(len(x))  # Draws consumed by place_lights.add.
                xy = np.rint(np.array([x, y], "f") * e.SUBPIXELS) / e.SUBPIXELS
                self.assertTrue(((xy >= 0) & (xy < e.SIDE)).all())
                col, row = xy.astype(int)
                unsupported = self.fine["water"] & ~self.fine["pier"]
                self.assertFalse(unsupported[row, col].any())
                groups.append((row, col, flux))
        return groups, rng.random()

    def test_wet_decks_require_radiance_and_keep_their_flux(self):
        self.fine["water"][:] = True
        self.fine["industry"][:] = True
        self.fine["pier"][:, ::2] = True
        self.light[:6] = e.LAMPS["masts"]["pier"]["light_from"]
        groups, after = self.draw()
        self.assertEqual(sum(len(g[0]) for g in groups[:-4]), 0)
        row, _, flux = groups[-4]
        self.assertEqual(len(row), 36)
        self.assertTrue((row >= 6).all())
        for y, x, part in groups[-3:]:
            self.assertTrue(self.fine["pier"][y, x].all())
            np.testing.assert_array_equal(part, flux)
        self.fine["pier"][:] = False
        empty, control = self.draw()
        self.assertEqual(sum(len(g[0]) for g in empty), 0)
        self.assertEqual(control, after)

    def test_overlapping_land_uses_do_not_stack_masts(self):
        for key in ("industry", "rail", "pier"):
            self.fine[key][:] = True
        groups, _ = self.draw()
        self.assertEqual(sum(len(g[0]) for g in groups[::4]), self.light.size)
        self.assertEqual(len(groups[12][0]), self.light.size)

    def test_shoreline_and_cell_edges_after_rounding(self):
        self.fine["water"][1::2, 1::2] = True
        for key in ("industry", "rail", "airstrip"):
            self.fine[key][:] = True
        groups, _ = self.draw()
        for row, _, _ in groups[:12]:
            self.assertEqual(len(row), 108)
