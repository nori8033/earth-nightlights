"""Read, reuse and retry byte ranges without network access."""

import io
import tempfile
import unittest
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from earth_nightlights import ranges, tiles, transfer
from earth_nightlights.transfer import SourceCache

URL = "https://example.org/product.tif"


def response(data):
    stream = io.BytesIO(data)
    stream.headers = {"Content-Range": "bytes 0-3/8"}
    stream.status = 206
    return stream


def content(src, start, end):
    src.ensure(start, end)
    src.file.seek(start)
    return src.file.read(end - start)


class RangesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = SourceCache(self.root)

    def test_merge_gaps_and_flush_verified_receipts_on_error(self):
        payload = b"0123456789"

        def receive(source, start, end):
            source.meta["size"] = len(payload)
            return payload[start:end]

        with (
            patch.object(
                ranges.Ranges, "_receive", autospec=True, side_effect=receive
            ) as get,
            patch.object(ranges, "save", wraps=ranges.save) as save,
            self.assertRaisesRegex(RuntimeError, "interrupted"),
            ranges.raster_ranges(self.cache, URL, 2) as src,
        ):
            src.ensure(6, 9)
            src.ensure(1, 10)
            src.ensure(0, 10)
            self.assertEqual(
                [(a[1], a[2]) for a, _ in get.call_args_list],
                [(0, 2), (6, 9), (2, 6), (9, 10)],
            )
            save.assert_not_called()
            raise RuntimeError("interrupted")
        save.assert_called_once()
        with (
            patch.object(ranges.Ranges, "_receive") as get,
            ranges.raster_ranges(self.cache, URL, 2) as src,
        ):
            self.assertEqual(content(src, 0, 10), payload)
            get.assert_not_called()

    def test_reuse_and_corrupt_range(self):
        with patch.object(
            ranges.Ranges, "_request", return_value=response(b"data")
        ) as send:
            with ranges.raster_ranges(self.cache, URL, 4) as src:
                self.assertEqual(content(src, 0, 4), b"data")
            with ranges.raster_ranges(self.cache, URL, 4) as src:
                self.assertEqual(content(src, 0, 4), b"data")
            send.assert_called_once()
        src.path.write_bytes(b"fail")
        with (
            self.assertRaisesRegex(ValueError, "Corrupt"),
            ranges.raster_ranges(self.cache, URL, 4),
        ):
            self.fail()

    def test_complete_download_replaces_sparse_cache(self):
        with (
            patch.object(ranges.Ranges, "_request", return_value=response(b"data")),
            ranges.raster_ranges(self.cache, URL, 4),
        ):
            pass
        body = io.BytesIO(b"datafile")
        body.status = 200
        body.headers = {"Content-Length": "8"}
        with (
            patch.object(transfer, "sleep"),
            patch.object(ranges, "urlopen", return_value=body) as get,
            ranges.raster_ranges(self.cache, URL, 0) as src,
        ):
            src.ensure_full()
            self.assertNotIn("Range", get.call_args.args[0].headers)
            self.assertEqual(content(src, 2, 6), b"tafi")
            get.assert_called_once()
        with (
            patch.object(ranges.Ranges, "_request") as get,
            ranges.raster_ranges(self.cache, URL, 0) as src,
        ):
            src.ensure_full()
            self.assertEqual(content(src, 4, 8), b"file")
            self.assertEqual(len(src.meta["ranges"]), 1)
            get.assert_not_called()
        src.path.write_bytes(b"corrupt!")
        with (
            ranges.raster_ranges(self.cache, URL, 0) as src,
            self.assertRaisesRegex(ValueError, "Corrupt"),
        ):
            src.ensure_full()

    def test_short_download_preserves_regional_cache(self):
        body = io.BytesIO(b"partial")
        body.status = 200
        body.headers = {"Content-Length": "8"}
        with (
            patch.object(transfer, "sleep"),
            patch.dict(ranges.HTTP, attempts=1),
            patch.object(
                ranges.Ranges, "_request", side_effect=[response(b"data"), body]
            ),
            ranges.raster_ranges(self.cache, URL, 4) as src,
            self.assertRaisesRegex(RuntimeError, "IncompleteRead"),
        ):
            src.ensure_full()
        with ranges.raster_ranges(self.cache, URL, 4) as src:
            self.assertFalse(src.complete)
            self.assertEqual(content(src, 0, 4), b"data")

    def test_signed_urls_stay_out_of_cache_and_errors(self):
        secret = "example-signature"
        url = f"https://tiles.example/world.pmtiles?signature={secret}"
        with patch.object(transfer, "sleep"):
            for name in (None, tiles.cell_name(12, 34)):
                with (
                    patch.object(
                        ranges, "urlopen", return_value=response(b"data")
                    ) as get,
                    ranges.raster_ranges(self.cache, url, 4, name) as src,
                ):
                    self.assertEqual(get.call_args.args[0].full_url, url)
                    self.assertNotIn(secret, src.path.name)
                self.assertNotIn(secret, src.record.read_text())
                with (
                    patch.object(
                        ranges,
                        "urlopen",
                        side_effect=HTTPError(url, 401, secret, {}, None),
                    ),
                    self.assertRaisesRegex(RuntimeError, "HTTP 401") as failure,
                    ranges.raster_ranges(self.cache, url, 8, name),
                ):
                    self.fail()
                self.assertNotIn(secret, str(failure.exception))

    def test_retry_limits_and_delays(self):
        def error(code):
            return HTTPError("private", code, "secret", {"Retry-After": "65"}, None)

        replies = [error(429), error(503), IncompleteRead(b"bad"), response(b"data")]
        with (
            patch.object(transfer, "sleep") as wait,
            patch.object(transfer, "time", return_value=1000),
        ):
            with (
                patch.object(ranges.Ranges, "_request", side_effect=replies),
                ranges.raster_ranges(self.cache, URL, 4) as src,
            ):
                self.assertEqual(content(src, 0, 4), b"data")
                self.assertEqual(len(src.meta["ranges"]), 1)
            self.assertEqual([c.args[0] for c in wait.call_args_list], [65, 65, 16])
            with (
                patch.object(
                    ranges.Ranges,
                    "_request",
                    side_effect=ConnectionResetError("secret"),
                ) as request,
                self.assertRaisesRegex(RuntimeError, "Connection failed") as failure,
                ranges.raster_ranges(self.cache, URL, 8),
            ):
                self.fail()
            self.assertEqual(request.call_count, 4)
            self.assertNotIn("secret", str(failure.exception))

    def test_refused_host_stays_blocked_for_every_download(self):
        for code, attempts in ((401, 2), (403, 1)):
            url = f"https://{code}.example.org/"
            with (
                self.subTest(code=code),
                patch.object(transfer, "sleep"),
                patch.object(
                    ranges.Ranges,
                    "_request",
                    side_effect=lambda *_, code=code: (_ for _ in ()).throw(
                        HTTPError("private", code, "secret", {}, None)
                    ),
                ) as request,
            ):
                for name in ("a.tif", "b.tif"):
                    with (
                        self.assertRaisesRegex(
                            RuntimeError,
                            "403.example.org.json" if code == 403 else "HTTP 401",
                        ),
                        ranges.raster_ranges(self.cache, url + name, 4),
                    ):
                        self.fail()
                self.assertEqual(request.call_count, attempts)


if __name__ == "__main__":
    unittest.main()
