"""Check GHSL block reads, missing samples and window independence without network."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rasterio as rio
from earth_nightlights import geography, inputs, ranges
from earth_nightlights.transfer import SourceCache

EXTENT = (454, 201, 2, 1)
# Keep the 100 m spacing but start just northwest of the test cells.
GRID = rio.Affine(100, 0, 12000000, 0, -100, 4350000)


class SettlementTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = SourceCache(self.root / "cache")
        self.cache.root.mkdir()
        grid = patch.object(geography, "GHSL_GRID", GRID)
        grid.start()
        self.addCleanup(grid.stop)

    def raster(self, values):
        """Fill the blocks under the test cells and leave the others sparse."""
        path = self.root / "source.tif"
        with rio.open(
            path,
            "w",
            driver="GTiff",
            width=6144,
            height=6144,
            count=1,
            dtype="uint16",
            nodata=65535,
            crs="ESRI:54009",
            transform=GRID,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            compress="deflate",
            SPARSE_OK=True,
        ) as ds:
            window = geography.source_window(ds, EXTENT)
            ds.write(values(int(window.height), int(window.width)), 1, window=window)
        return path

    def test_cells_match_a_wider_window_and_missing_samples_are_empty(self):
        def values(height, width):
            data = np.random.default_rng(3).integers(
                0, 10001, (height, width), "uint16"
            )
            data[:, : width // 3] = 65535
            return data

        with rio.open(self.raster(values)) as ds:
            both = geography.warp(ds, EXTENT)
            west = geography.warp(ds, (454, 201, 1, 1))
            east = geography.warp(ds, (455, 201, 1, 1))
        np.testing.assert_allclose(np.hstack([west, east]), both, atol=0.01)
        self.assertLessEqual(both.max(), 10000)
        self.assertEqual(both[-1, 0], 0)
        self.assertGreater(east.mean(), 1000)

    def test_only_needed_blocks_are_read_once_and_reused_offline(self):
        path = self.raster(lambda h, w: np.full((h, w), 4000, "uint16"))
        with rio.open(path, "r+") as ds:
            ds.build_overviews([8], rio.enums.Resampling.nearest)
        payload = path.read_bytes()
        requests = []

        def receive(source, start, end):
            source.meta["size"] = len(payload)
            requests.append((start, end))
            return payload[start:end]

        # A regular GeoTIFF keeps its index elsewhere, so fetch its header whole.
        with (
            patch.dict(geography.GHSL, index_bytes=len(payload)),
            patch.object(ranges.Ranges, "_receive", autospec=True, side_effect=receive),
        ):
            result = geography.building_statistic(self.cache, "built", EXTENT)
            self.assertEqual(len(requests), 1)
            again = geography.building_statistic(self.cache, "built", EXTENT)
            self.assertEqual(len(requests), 1)
        np.testing.assert_allclose(result, 4000)
        np.testing.assert_array_equal(result, again)
        self.assertEqual(len(list((self.cache.root / "ranges").glob("*.tif"))), 1)

    def test_local_ghsl_serves_all_building_layers_without_download(self):
        path = self.raster(lambda h, w: np.full((h, w), 4000, "uint16"))
        with rio.open(path, "r+") as ds:
            ds.build_overviews([8], rio.enums.Resampling.nearest)
        for url in geography.GHSL["url"].values():
            (self.root / Path(url).name).hardlink_to(path)
        inputs.load_inputs(self.cache, ghsl=str(self.root))
        with (
            patch.object(ranges.Ranges, "_receive", side_effect=AssertionError()),
            patch.dict(geography.GHSL, index_bytes=path.stat().st_size),
        ):
            geography.cache_global_buildings(self.cache)
            for name in geography.GHSL["url"]:
                data = geography.building_statistic(self.cache, name, EXTENT)
                np.testing.assert_allclose(data, 4000)

    def test_global_cache_supplies_all_building_windows(self):
        path = self.raster(lambda h, w: np.full((h, w), 4000, "uint16"))
        with rio.open(path, "r+") as ds:
            ds.build_overviews([8], rio.enums.Resampling.nearest)
        payload = path.read_bytes()

        def download(request, **kwargs):
            self.assertNotIn("Range", request.headers)
            response = io.BytesIO(payload)
            response.status = 200
            response.headers = {"Content-Length": str(len(payload))}
            return response

        with (
            patch.object(ranges, "urlopen", side_effect=download) as get,
            patch("earth_nightlights.transfer.sleep"),
            patch.dict(geography.GHSL, index_bytes=len(payload)),
        ):
            geography.cache_global_buildings(self.cache)
            later = SourceCache(self.cache.root)
            geography.cache_global_buildings(later)
            for name in geography.GHSL["url"]:
                result = geography.building_statistic(later, name, EXTENT)
                np.testing.assert_allclose(result, 4000)
            self.assertEqual(get.call_count, 3)

    def test_block_requests_join_neighbors_and_skip_sparse_blocks(self):
        path = self.raster(lambda h, w: np.full((h, w), 7, "uint16"))
        with rio.open(path) as ds, patch.object(ranges.Ranges, "ensure") as ensure:
            source = object.__new__(ranges.Ranges)
            source.cache = self.cache
            ranges.ensure_blocks(source, ds, 1, geography.source_window(ds, EXTENT))
            self.assertEqual(ensure.call_count, 1)
            ensure.reset_mock()
            ranges.ensure_blocks(source, ds, 1, rio.windows.Window(0, 5000, 900, 900))
            ensure.assert_not_called()

    def test_index_outside_the_header_is_rejected(self):
        path = self.raster(lambda h, w: np.full((h, w), 7, "uint16"))
        with rio.open(path, "r+") as ds:
            ds.build_overviews([8], rio.enums.Resampling.nearest)
        with (
            patch.object(geography, "raster_ranges") as source,
            patch.dict(geography.GHSL, index_bytes=16),
            self.assertRaisesRegex(ValueError, "block index"),
        ):
            source.return_value.__enter__.return_value.path = path
            geography.building_statistic(self.cache, "built", EXTENT)


if __name__ == "__main__":
    unittest.main()
