"""Check distribution planning and staging without a remote account."""

import argparse
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from earth_nightlights import selection
from earth_nightlights.settings import PARAMETERS

from tools import distribute as dist


class DistributionTest(unittest.TestCase):
    def test_partition_and_bbox(self):
        cells = [(0, 0), (0, 1), (16, 112), (511, 511)]
        parts = dist.partition(cells, 2)
        self.assertEqual(parts, [[(0, 0)], [(1, 7), (31, 31)]])
        self.assertEqual(dist.partition(reversed(cells), 2), parts)
        for part in parts:
            for x, y in part:
                req = argparse.Namespace(world=False, point=None, bbox=dist.bbox(x, y))
                self.assertEqual(
                    selection.select(req, 12).window, (16 * x, 16 * y, 16, 16)
                )
        with self.assertRaises(ValueError):
            dist.partition(cells, 4)

    def test_reject_wrong_version_or_duplicate_before_download(self):
        with tempfile.TemporaryDirectory() as work:
            version = PARAMETERS["render"]["version"]
            for v, blocks, reason in [
                (version + 1, [[0, 0]], "renderer"),
                (version, [[0, 0], [0, 0]], "repeated"),
            ]:
                plan = {"parts": [blocks], "build": {"version": v}}
                with patch.object(
                    dist, "rclone", return_value=json.dumps(plan).encode()
                ) as transfer:
                    with self.assertRaisesRegex(ValueError, reason):
                        dist.main(["collect", "local", "--work", work])
                    transfer.assert_called_once_with("cat", "local/plan.json")

    def test_render_resumes_with_public_cli(self):
        with (
            tempfile.TemporaryDirectory() as work,
            patch.object(dist.subprocess, "run") as run,
        ):
            out = Path(work) / "world"
            state = out.parent / ".earth-nightlights/world.atlas/request.json"
            state.parent.mkdir(parents=True)
            state.touch()
            dist.generate(out, "merge", "one", "two", workers=2)
            self.assertEqual(
                run.call_args.args[0][1:],
                [
                    "-m",
                    "earth_nightlights.generate",
                    "merge",
                    "one",
                    "two",
                    "-w",
                    "2",
                    "-o",
                    str(out),
                    "--resume",
                ],
            )

    def test_upload_uses_metadata_instead_of_reading_back_data(self):
        with (
            tempfile.TemporaryDirectory() as work,
            patch.object(dist, "rclone") as transfer,
        ):
            source = Path(work) / "night.pmtiles"
            source.write_bytes(b"abc")
            digest = dist.file_sha256(source)
            target = "private:bucket/night.pmtiles"
            info = {"Size": 3, "Hashes": {"md5": "900150983cd24fb0d6963f7d28e17f72"}}
            transfer.side_effect = [b"", json.dumps(info)]
            self.assertEqual(dist.upload(source, target, digest), digest)
            put, stat = transfer.call_args_list
            self.assertEqual(put.args[0], "copyto")
            self.assertIn("--ignore-existing", put.args)
            self.assertEqual(put.args[put.args.index("--s3-chunk-size") + 1], "64Mi")
            self.assertEqual(
                stat, call("lsjson", "--stat", "--hash", "--hash-type", "md5", target)
            )
            for bad in ({"Size": 3}, {**info, "Size": 2}):
                transfer.side_effect = [b"", json.dumps(bad)]
                with self.assertRaisesRegex(ValueError, "verification failed"):
                    dist.upload(source, target, digest)
            transfer.reset_mock()
            source.write_bytes(b"xyz")
            with self.assertRaisesRegex(ValueError, "Changed local file"):
                dist.upload(source, target, digest)
            transfer.assert_not_called()

    def test_cached_input_is_checked_without_network(self):
        with (
            tempfile.TemporaryDirectory() as work,
            patch.object(dist, "rclone") as transfer,
        ):
            path = Path(work) / "annual.tif"
            path.write_bytes(b"original")
            digest = dist.file_sha256(path)
            dist.fetch("remote:annual.tif", path, digest)
            path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "Changed local file"):
                dist.fetch("remote:annual.tif", path, digest)
            transfer.assert_not_called()

    def test_failed_download_is_not_installed(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "map.pmtiles"

            def copy(command, source, staged, *options):
                self.assertEqual(command, "copyto")
                staged.write_bytes(b"damaged")

            with (
                patch.object(dist, "rclone", copy),
                self.assertRaisesRegex(ValueError, "Download verification failed"),
            ):
                dist.fetch("remote:map.pmtiles", path, "0" * 64)
            self.assertFalse(path.exists())

    @unittest.skipUnless(shutil.which("rclone"), "requires rclone")
    def test_conflicting_upload_preserves_existing_bytes(self):
        with (
            tempfile.TemporaryDirectory() as work,
            patch.dict("os.environ", RCLONE_CONFIG="/dev/null"),
        ):
            source = Path(work) / "source"
            target = Path(work) / "target"
            source.write_bytes(b"first")
            dist.upload(source, target, dist.file_sha256(source))
            source.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "verification failed"):
                dist.upload(source, target, dist.file_sha256(source))
            self.assertEqual(target.read_bytes(), b"first")
