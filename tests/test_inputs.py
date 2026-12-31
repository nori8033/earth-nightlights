"""Explicit raster files are immutable and full downloads never use byte ranges."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from earth_nightlights import geography, inputs, night_lights, ranges
from earth_nightlights.transfer import SourceCache


class RasterInputs(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache = SourceCache(self.root / "cache", reserve=0)
        self.names = [
            Path(urlsplit(url).path).name for url in geography.GHSL["url"].values()
        ]
        self.viirs = night_lights.SOURCE["url"]

    def test_local_files_are_read_directly(self):
        for name in self.names + ["local.tif"]:
            (self.root / name).write_bytes(name.encode())
        with patch.object(
            ranges, "urlopen", side_effect=AssertionError("network access")
        ):
            inputs.load_inputs(
                self.cache, ghsl=str(self.root), viirs=str(self.root / "local.tif")
            )
            geography.cache_global_buildings(self.cache)
            for url in [*geography.GHSL["url"].values(), self.viirs]:
                with ranges.raster_ranges(self.cache, url, 10) as src:
                    self.assertTrue(src.complete)
                    self.assertEqual(src.path.parent, self.root)
                    self.assertEqual(src.path.read_bytes(), src.path.name.encode())
        self.assertFalse(self.cache.root.exists())

    def test_complete_get_and_reuse(self):
        self.cache.root.mkdir()

        def respond(request, **kw):
            self.assertNotIn("Range", request.headers)
            data = request.full_url.encode()
            response = io.BytesIO(data)
            response.status = 200
            response.headers = {"Content-Length": str(len(data))}
            return response

        with (
            patch.object(ranges, "urlopen", side_effect=respond) as get,
            patch("earth_nightlights.transfer.sleep"),
        ):
            for _ in range(2):
                cache = SourceCache(self.cache.root, reserve=0)
                inputs.load_inputs(
                    cache,
                    ghsl="https://example.org/files?token=secret",
                    viirs="https://example.org/night.tif?token=secret",
                )
                self.assertEqual(get.call_count, 4)
                self.assertEqual(cache.viirs, "night.tif")
                self.assertEqual(
                    cache.files[self.viirs].read_bytes(),
                    b"https://example.org/night.tif?token=secret",
                )
                for name, url in zip(
                    self.names, geography.GHSL["url"].values(), strict=True
                ):
                    self.assertEqual(
                        cache.files[url].read_text(),
                        f"https://example.org/files/{name}?token=secret",
                    )
            for path in cache.root.rglob("*.json"):
                self.assertNotIn("secret", path.read_text())

    def test_bad_source_fails_before_download(self):
        with patch.object(ranges, "urlopen") as get:
            for value in (
                "",
                "ftp://example.org/data",
                "https:///unavailable",
                str(self.root / "missing"),
            ):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    inputs.load_inputs(
                        self.cache, ghsl="https://example.org", viirs=value
                    )
            get.assert_not_called()

    def test_build_record_follows_pixels_not_paths_or_defaults(self):
        for name in [*self.names, "a.tif", "b.tif"]:
            (self.root / name).write_bytes(b"same")
        archive = {"tiles_schema": "Test 1 z12", "osm_snapshot": "now"}

        def record(viirs):
            cache = SourceCache(self.root / "cache")
            inputs.load_inputs(cache, ghsl=str(self.root), viirs=str(self.root / viirs))
            return inputs.build_record(cache)

        with patch.object(inputs.tiles, "archive_sources", return_value=archive):
            first = record("a.tif")
            self.assertEqual(record("b.tif"), first)
            with patch.dict(inputs.PARAMETERS, defaults={"zoom": 9}):
                self.assertEqual(record("a.tif"), first)
            for section, change in (("render", "version"), ("lamps", "major")):
                with patch.dict(inputs.PARAMETERS[section], {change: 9}):
                    self.assertNotEqual(record("a.tif"), first)
            (self.root / "b.tif").write_bytes(b"other")
            self.assertNotEqual(record("b.tif"), first)
