"""Stream synthetic cells, interrupt and resume without network access."""

import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import Future
from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from earth_nightlights import atlas, geography, ranges, stream, tiles
from earth_nightlights.bundle import bundle
from earth_nightlights.generate import main
from earth_nightlights.regions import ring
from earth_nightlights.render import render_tile_area
from earth_nightlights.transfer import SourceCache
from PIL import Image
from pmtiles.reader import MemorySource, all_tiles

from tests import scene

# Two rows in one block, and one cell in the strip to the east.
CELLS = [(462, 200), (463, 201), (464, 201)]


class Inline:
    """Run submitted jobs at once in this process."""

    def __init__(self, *_, **__):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def submit(self, function, *args, **kwargs):
        job = Future()
        job.set_result(function(*args, **kwargs))
        return job


class StreamTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "cache"
        self.prepared, self.rendered = [], []
        self.fail_at = None
        self.buildings = []
        for patcher in (
            patch.multiple(
                stream,
                ProcessPoolExecutor=Inline,
                lit_cells=lambda asset: CELLS,
                prepare_cell=self.prepare,
                render_tiles=self.render,
            ),
            patch.object(stream.tiles, "archive_sources", return_value={}),
            patch("earth_nightlights.inputs.identify", return_value={}),
            patch("earth_nightlights.transfer.sleep"),
            patch.object(
                ranges.Ranges, "_request", autospec=True, side_effect=self.receive
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def receive(self, source, start, end):
        if end is None:
            self.buildings.append(source.url)
            response = BytesIO(b"building")
            response.status = 200
            response.headers = {"Content-Length": "8"}
        else:
            response = BytesIO(bytes(end - start))
            response.status = 206
            response.headers = {"Content-Range": f"bytes {start}-{end - 1}/8"}
        return response

    def prepare(self, root, cell, asset, *, checkpoint=False):
        stream.directory(root, cell).mkdir()
        with ranges.raster_ranges(asset, asset.protomaps, 4, tiles.cell_name(*cell)):
            self.prepared.append(cell)

    def render(self, root, cell, zoom, *, regional=False, checkpoint=False):
        # Every neighbor must be there while a cell is rendered.
        for neighbor in stream.ring(cell):
            if not stream.directory(root, neighbor).is_dir():
                raise AssertionError(f"{neighbor} missing for {cell}")
        if cell == self.fail_at:
            raise RuntimeError("interrupted")
        self.rendered.append(cell)
        pair = atlas.encoded(
            Image.new("RGB", (256, 256), (90, 80, 60)), Image.new("L", (256, 256)), zoom
        )
        scale = 1 << (zoom - 9)
        return {"tiles": [(cell[0] * scale, cell[1] * scale, *pair)]}

    def run_atlas(self, destination, zooms=(11,)):
        stream.produce(self.root / destination, SourceCache(self.cache), list(zooms), 1)

    def test_buildings_are_cached_once_before_preparing_cells(self):
        expected = list(geography.GHSL["url"].values())

        def checked(*args, **kwargs):
            self.assertEqual(self.buildings, expected)
            return self.prepare(*args, **kwargs)

        with patch.object(stream, "prepare_cell", checked):
            self.run_atlas("world")
        self.assertEqual(self.buildings, expected)

    def test_finished_atlas_downloads_no_buildings(self):
        self.run_atlas("world")
        with patch.object(stream, "cache_global_buildings") as preload:
            self.run_atlas("world")
            preload.assert_not_called()

    def test_ring_wraps_across_the_date_line(self):
        self.assertEqual(
            set(stream.ring((0, 0))), {(x, y) for x in (511, 0, 1) for y in (0, 1)}
        )

    def test_resume_requires_completed_archives(self):
        self.fail_at = CELLS[2]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_atlas("first")
        self.assertEqual(self.rendered, CELLS[:2])
        # Cells shared by both rows of a strip are prepared once.
        self.assertEqual(len(self.prepared), len(set(self.prepared)) + 6)
        self.prepared.clear()
        index = (self.root / "first/index.sqlite").read_bytes()
        (self.root / "second").mkdir()
        (self.root / "second/index.sqlite").write_bytes(index)
        self.fail_at = None
        with self.assertRaisesRegex(FileNotFoundError, "Missing archive"):
            self.run_atlas("second")
        self.run_atlas("first")
        self.assertEqual(self.rendered, CELLS)
        self.assertEqual(set(self.prepared), set(stream.ring(CELLS[2])))
        with closing(sqlite3.connect(self.root / "first/index.sqlite")) as db:
            self.assertEqual(len(atlas.finished(db, 11)), 2)
        self.assertFalse(list((self.root / "first").glob(".strip-*")))

    def test_reject_partial_reduction_and_resume(self):
        root = self.root / "atlas"
        target = self.root / "result"
        target.mkdir()
        write = atlas.write_block

        def stop(db, root, zoom, block, results):
            if zoom == 10 and atlas.finished(db, zoom):
                raise RuntimeError("interrupted")
            write(db, root, zoom, block, results)

        with patch.object(atlas, "write_block", stop), self.assertRaises(RuntimeError):
            self.run_atlas("atlas", (10, 11))
        with self.assertRaisesRegex(ValueError, "not finished at Z10"):
            bundle(root, target)
        self.assertFalse(list(target.iterdir()))
        with self.assertRaisesRegex(ValueError, "Changed inputs"):
            self.run_atlas("atlas", (11,))
        self.run_atlas("atlas", (10, 11))
        bundle(root, target)
        self.assertEqual(self.rendered, CELLS)
        self.run_atlas("uninterrupted", (10, 11))
        reference = self.root / "reference"
        reference.mkdir()
        bundle(self.root / "uninterrupted", reference)
        resumed = dict(all_tiles(MemorySource((target / "night.pmtiles").read_bytes())))
        self.assertIn((10, 928, 402), resumed)
        self.assertEqual(
            resumed,
            dict(all_tiles(MemorySource((reference / "night.pmtiles").read_bytes()))),
        )

    def test_resume_between_direct_levels_preserves_both_layers(self):
        zooms = (8, 9, 10, 11)
        write = atlas.write_block

        def stop(db, root, zoom, block, results):
            if zoom == 9:
                raise InterruptedError
            write(db, root, zoom, block, results)

        with patch.object(atlas, "write_block", stop), self.assertRaises(InterruptedError):
            self.run_atlas("partial", zooms)
        self.run_atlas("partial", zooms)
        self.assertEqual(self.rendered, CELLS)
        self.run_atlas("complete", zooms)

        def rows(name):
            with closing(sqlite3.connect(self.root / name / "index.sqlite")) as db:
                return set(db.execute("SELECT * FROM tiles"))

        self.assertEqual(rows("partial"), rows("complete"))

    def check_sums(self, folder):
        manifest = folder / "SHA256SUMS"
        expected = {
            f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(folder).as_posix()}"
            for path in folder.rglob("*")
            if path.is_file() and path != manifest
        }
        self.assertCountEqual(manifest.read_text().splitlines(), expected)

    def test_world_cli_resumes_only_on_request(self):
        args = ["--world", "-z11", "-o", str(self.root / "interrupted")]
        self.fail_at = CELLS[2]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            main(args)
        self.assertEqual(self.rendered, CELLS[:2])
        with self.assertRaisesRegex(ValueError, "--resume"):
            main(args)
        self.fail_at = None
        main(["--resume", "-o", str(self.root / "interrupted")])
        self.assertEqual(self.rendered, CELLS)
        self.check_sums(self.root / "interrupted")

    def test_world_cli_writes_overviews_and_both_layers(self):
        target = self.root / "result"
        # Keep a bright patch through Z0, even for this tiny fixture.
        with patch("earth_nightlights.output.UNLIT", 0):
            main(["--world", "-o", str(target)])
        self.check_sums(target)
        for name in ("night.pmtiles", "night-dawn.pmtiles"):
            levels = {
                key[0]
                for key, _ in all_tiles(MemorySource((target / name).read_bytes()))
            }
            self.assertEqual(levels, set(range(13)))
        self.assertFalse(
            list((target.parent / ".earth-nightlights/world/ranges").glob("*-z9-*"))
        )

    def test_world_xyz_matches_archive_tiles(self):
        output = self.root / "world"
        main(["--world", "-z11", "-f", "xyz", "-o", str(output)])
        self.check_sums(output)
        index = json.loads((output / "index.json").read_text())
        self.assertIn("https://www.openstreetmap.org/copyright", index["attribution"])
        for cell in CELLS:
            name = atlas.member(11, cell[0] * 4, cell[1] * 4)
            self.assertTrue((output / name).is_file())
            self.assertTrue((output / "dawn" / name).is_file())

    def test_large_bbox_uses_only_lit_cells_and_restores_tiles_in_order(self):
        out = self.root / "box"
        args = [
            "--bbox",
            "90",
            "66.51326044311186",
            "101.25",
            "70.61261423801925",
            "-z11",
            "-o",
            str(out),
        ]
        cell = (384, 112)
        with patch.object(stream, "lit_cells", return_value=[cell]) as select:
            main(args)
        self.assertEqual(select.call_args.kwargs["extent"], (384, 112, 16, 16))
        self.assertEqual(self.rendered, [cell])
        self.assertEqual(set(self.prepared), set(ring(cell)))
        self.assertFalse(self.buildings)
        manifest = json.loads((out / "manifest.json").read_text())
        for name, color, mode in [
            ("night.pmtiles", (90, 80, 60), "RGB"),
            ("night-dawn.pmtiles", 0, "L"),
        ]:
            payload = (out / name).read_bytes()
            self.assertEqual(sha256(payload).hexdigest(), manifest["sha256"][name])
            found = dict(all_tiles(MemorySource(payload)))
            self.assertEqual(len(found), 64**2)
            first = found[11, 1536, 448]
            self.assertEqual(
                Image.open(BytesIO(first)).convert(mode).getpixel((0, 0)), color
            )
            self.assertIn((11, 1599, 511), found)

    def test_empty_bbox_has_a_complete_background(self):
        out = self.root / "dark"
        with patch.object(stream, "lit_cells", return_value=[]):
            main(["--bbox", "-180", "71", "-168", "75", "-z12", "-o", str(out)])
        self.assertEqual(self.prepared, [])
        for name, color, mode in [
            ("night.pmtiles", (3, 5, 9), "RGB"),
            ("night-dawn.pmtiles", 0, "L"),
        ]:
            payload = (out / name).read_bytes()
            tiles = {data for _, data in all_tiles(MemorySource(payload))}
            self.assertEqual(len(tiles), 1)
            self.assertEqual(
                Image.open(BytesIO(tiles.pop())).convert(mode).getpixel((0, 0)), color
            )

    def test_bbox_resume_keeps_completed_block(self):
        out = self.root / "box"
        args = ["--bbox", "136", "31", "150", "44", "-z11", "-o", str(out)]
        self.fail_at = CELLS[2]
        with patch.object(stream, "lit_cells", return_value=CELLS):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                main(args)
            self.fail_at = None
            main(["--resume", "-o", str(out)])
        self.assertEqual(self.rendered, CELLS)
        self.assertTrue((out / "night.pmtiles").is_file())

    def test_dark_world(self):
        with (
            patch.object(stream, "lit_cells", lambda asset: []),
            self.assertRaisesRegex(ValueError, "No cell"),
        ):
            self.run_atlas("plan")


class NeighborhoodTest(unittest.TestCase):
    def test_cells_equal_a_region_prepared_together(self):
        extent = (454, 200, 3, 3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            region = scene.Scene(scene.prepare(root / "together", extent))
            for cell in ring((455, 201)):
                scene.prepare(stream.directory(root, cell), (*cell, 1, 1))
            result = stream.render_tiles(root, (455, 201), 11)
            self.assertEqual(len(result["tiles"]), 16)
            image, mask, _ = render_tile_area(region, (455, 201), 11)
            x, y, *pair = result["tiles"][0]
            for raw, whole in zip(pair, (image, mask), strict=True):
                with Image.open(BytesIO(raw)) as tile:
                    box = (x - 1820) * 256, (y - 804) * 256
                    part = whole.crop((*box, box[0] + 256, box[1] + 256))
                    self.assertEqual(tile.convert(part.mode).tobytes(), part.tobytes())


if __name__ == "__main__":
    unittest.main()
