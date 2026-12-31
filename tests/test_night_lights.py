"""Check units, edges, block reads and lit cells of the annual night light raster."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rasterio as rio
from earth_nightlights import inputs, night_lights, ranges
from earth_nightlights.transfer import SourceCache
from rasterio.shutil import copy

# A coarse world with the layout of the product, empty above 75 degrees north.
STEP, WIDTH, HEIGHT, FIRST_ROW = 4, 1440, 597, 50
EMPTY = -32768


class NightLightTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = SourceCache(self.root / "cache")
        self.cache.root.mkdir()
        self.requests = []
        for patcher in (
            patch.multiple(
                night_lights, STEP=STEP, WIDTH=WIDTH, HEIGHT=HEIGHT, FIRST_ROW=FIRST_ROW
            ),
            patch.dict(night_lights.SOURCE, origin=[-180.125, 87.4]),
            patch.object(
                ranges.Ranges, "_receive", autospec=True, side_effect=self.receive
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def receive(self, source, start, end):
        source.meta["size"] = len(self.payload)
        self.requests.append((start, end))
        return self.payload[start:end]

    def publish(self, samples=(), scale=10):
        """Serve a dark world with the given (column, row, value) samples."""
        data = np.zeros((HEIGHT, WIDTH), "int16")
        data[: FIRST_ROW - 1] = EMPTY
        for column, row, value in samples:
            data[row, column] = value
        path = self.root / "source.tif"
        with rio.MemoryFile() as memory:
            with memory.open(
                driver="GTiff",
                width=WIDTH,
                height=HEIGHT,
                count=1,
                dtype="int16",
                nodata=EMPTY,
                crs="EPSG:4326",
                transform=rio.Affine(1 / STEP, 0, -180, 0, -1 / STEP, 87.5),
            ) as ds:
                ds.write(data, 1)
                ds.scales = [scale]
            with memory.open() as ds:
                copy(ds, path, driver="COG", blocksize=128, compress="NONE")
        self.payload = path.read_bytes()
        with rio.open(path) as ds:
            levels = len(ds.overviews(1))
        with rio.open(path, overview_level=levels - 1) as ds:
            start = int(ds.get_tag_item("BLOCK_OFFSET_0_0", "TIFF", bidx=1))
        self.enterContext(patch.dict(night_lights.SOURCE, header_bytes=start))

    def test_local_viirs_serves_regions_and_world(self):
        self.publish([(1278, 204, 150)])
        inputs.load_inputs(self.cache, viirs=str(self.root / "source.tif"))
        cells = night_lights.lit_cells(self.cache)
        self.assertTrue(cells)
        result = night_lights.night_light(self.cache, (*cells[0], 1, 1))
        self.assertEqual(result["unobserved"], [])
        self.assertEqual(self.requests, [])

    def test_both_published_scales_give_the_same_radiance(self):
        bright = [(c, r, 30) for c in range(1270, 1290) for r in range(195, 215)]
        self.publish(bright)
        first = night_lights.night_light(self.cache, (454, 201, 1, 1))
        np.testing.assert_allclose(first["reference"], 30, rtol=1e-6)
        self.assertEqual(first["unobserved"], [])
        self.publish([(c, r, 10 * v) for c, r, v in bright], scale=1)
        with patch.dict(night_lights.SOURCE, url="https://example.org/2021.tif"):
            second = night_lights.night_light(self.cache, (454, 201, 1, 1))
        np.testing.assert_allclose(second["reference"], 30, rtol=1e-6)
        # The two years have separate files and a small part of each was read.
        self.assertEqual(len(list((self.cache.root / "ranges").glob("*.tif"))), 2)
        self.assertLess(sum(b - a for a, b in self.requests), len(self.payload) / 4)

    def test_cells_match_a_wider_window_and_reuse_blocks_offline(self):
        random = np.random.default_rng(3)
        self.publish(
            [
                (c, r, int(random.integers(0, 90)))
                for c in range(1260, 1300)
                for r in range(190, 220)
            ]
        )
        both = night_lights.night_light(self.cache, (454, 201, 2, 1))
        count = len(self.requests)
        for i in range(2):
            cell = night_lights.night_light(self.cache, (454 + i, 201, 1, 1))
            part = both["reference"][:, i * 192 : (i + 1) * 192]
            np.testing.assert_allclose(cell["reference"], part, atol=1e-3)
        self.assertEqual(len(self.requests), count)

    def test_windowed_lights_match_global_scan_and_wrap(self):
        self.publish([(0, 300, 50), (1000, 200, 50), (1439, 300, 5)])
        windows = [(0, 230, 16, 16), (496, 230, 16, 16), (344, 190, 16, 16)]
        local = [night_lights.lit_cells(self.cache, extent=w) for w in windows]
        self.assertLess(sum(b - a for a, b in self.requests), len(self.payload))
        world = night_lights.lit_cells(self.cache)
        for (x, y, w, h), found in zip(windows, local, strict=True):
            self.assertTrue(found)
            self.assertEqual(
                found, [(i, j) for i, j in world if x <= i < x + w and y <= j < y + h]
            )

    def test_light_crosses_the_date_line(self):
        self.publish([(0, 300, 50)])
        y = 238  # Row 300 lies at 12.3 degrees north.
        west = night_lights.night_light(self.cache, (511, y, 1, 1))["reference"]
        east = night_lights.night_light(self.cache, (0, y, 1, 1))["reference"]
        self.assertGreater(west[:, -1].max(), 0)
        self.assertGreater(east[:, 0].max(), 0)
        self.assertLess(abs(west[:, -1] - east[:, 0]).max(), 1)
        self.assertEqual(west[:, 0].max(), 0)
        cells = night_lights.lit_cells(self.cache)
        self.assertLessEqual({(0, y), (511, y)}, set(cells))
        self.assertLessEqual({x for x, _ in cells}, {0, 511})

    def test_areas_outside_the_product_are_unknown(self):
        self.publish()
        for y in (10, 450):
            coverage = night_lights.coverage_z9((300, y, 1, 1))
            self.assertEqual(coverage[1], coverage[3])
            self.assertIn(coverage[1], (y, y + 1))
            result = night_lights.night_light(self.cache, (300, y, 1, 1))
            self.assertEqual(result["unobserved"], [[300, y]])
            self.assertFalse(result["reference"].any())
        self.assertFalse(self.requests)
        dark = night_lights.night_light(self.cache, (300, 255, 1, 1))
        self.assertEqual(dark["unobserved"], [])
        self.assertFalse(dark["reference"].any())

    def test_lit_cells_match_the_prepared_light(self):
        # A false line at the northern limit, a fill value and faint samples.
        self.publish(
            [(c, FIRST_ROW - 1, 9) for c in range(WIDTH)]
            + [(900, 200, EMPTY), (700, 200, 1), (703, 203, 3), (704, 340, 2)]
        )
        lit = night_lights.lit_cells(self.cache)
        self.assertLess(len(lit), 30)
        for x, y, w, h in ((246, 196, 8, 8), (246, 252, 8, 8)):
            result = night_lights.night_light(self.cache, (x, y, w, h))
            light = result["reference"].reshape(h, 192, w, 192).any((1, 3))
            self.assertTrue(light.any())
            for j, i in np.argwhere(light).tolist():
                self.assertIn((x + i, y + j), lit)
        with patch.dict(night_lights.SOURCE, lit_radiance=3):
            bright = night_lights.lit_cells(self.cache)
        self.assertTrue(bright)
        self.assertLess(set(bright), set(lit))

    def test_unexpected_index_or_grid_is_rejected(self):
        self.publish()
        start = night_lights.SOURCE["header_bytes"]
        with (
            patch.dict(night_lights.SOURCE, header_bytes=start - 1),
            self.assertRaisesRegex(ValueError, "block index"),
        ):
            night_lights.night_light(self.cache, (300, 255, 1, 1))
        with (
            patch.object(night_lights, "HEIGHT", HEIGHT - 1),
            self.assertRaisesRegex(ValueError, "grid"),
        ):
            night_lights.night_light(self.cache, (300, 255, 1, 1))


if __name__ == "__main__":
    unittest.main()
