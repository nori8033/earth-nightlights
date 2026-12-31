"""Check XYZ and geographic bounds, including partial Z8 cells and polar limits."""

import argparse
import contextlib
import io
import math
import re
import unittest

from earth_nightlights.selection import add_selection, select


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser()
        # Emulate the option detection in releases predating scientific notation.
        self.parser._negative_number_matcher = re.compile(r"^-\d+$|^-\d*\.\d+$")
        add_selection(self.parser)

    def area(self, zoom, *values):
        return select(self.parser.parse_args(list(map(str, values))), zoom)

    def test_exclusive(self):
        self.assertIsNone(self.area(11, "--world"))
        for request in [
            ("--point", 1, 2, "--world"),
            ("--point", 1, 2, "--bbox", 0, 1, 2, 3),
        ]:
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.area(11, *request)

    def test_point_bounds(self):
        area = self.area(11, "--point", 35.68, 139.76)
        self.assertEqual(area.bounds, (1819, 806, 1820, 807))
        self.assertEqual(area.pixel_bounds, (465664, 206336, 465920, 206592))

    def test_exact_mercator_edges(self):
        for zoom in range(9, 13):
            size = 1 << zoom

            def latitude(y, count=size):
                return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / count))))

            for i in (0, 1, size // 2 - 1, size // 2, size - 2, size - 1):
                west = 360 * i / size - 180
                east = 360 * (i + 1) / size - 180
                box = self.area(
                    zoom, "--bbox", west, latitude(i + 1), east, latitude(i)
                )
                self.assertEqual(box.bounds, (i, i, i + 1, i + 1))
                self.assertEqual(box, self.area(zoom, "--point", latitude(i), west))
            area = self.area(zoom, "--bbox", -1e-6, -1e-6, 1e-6, 1e-6)
            middle = size // 2
            self.assertEqual(
                area.bounds, (middle - 1, middle - 1, middle + 1, middle + 1)
            )

    def test_poles_and_date_line(self):
        world = self.area(11, "--bbox", -180, -90, 180, 90)
        self.assertEqual(world.bounds, (0, 0, 2048, 2048))
        self.assertEqual(world.window, (0, 0, 512, 512))
        with self.assertRaisesRegex(ValueError, "antimeridian"):
            self.area(11, "--bbox", 175, -5, -175, 5)
        for south, north in ((86, 90), (-90, -86)):
            with self.assertRaisesRegex(ValueError, "Mercator"):
                self.area(10, "--bbox", -1, south, 1, north)

    def test_invalid_arguments(self):
        for args in (
            ("--point", -86, 0),
            ("--point", 0, 181),
            ("--point", float("nan"), 0),
            ("--bbox", 0, 1, 1, 0),
            ("--bbox", 0, 1, 0, 2),
            ("--bbox", 0, 1, 181, 2),
            ("--bbox", 0, 1, 5, 91),
            ("--bbox", 0, 1, 2, float("nan")),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.area(11, *args)
        with self.assertRaisesRegex(ValueError, "zoom"):
            self.area(7, "--point", 0, 0)

    def test_zoom_eight(self):
        tile = self.area(8, "--point", 35.68, 139.76)
        self.assertEqual(tile.window, (454, 200, 2, 2))
        self.assertEqual(tile.bounds, (227, 100, 228, 101))
