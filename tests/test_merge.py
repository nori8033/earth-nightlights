"""Build a synthetic world whole and in regions, then compare every byte."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from earth_nightlights import generate, inputs, merge, render, stream
from PIL import Image
from pmtiles.reader import MemorySource, Reader
from pmtiles.tile import Compression, TileType
from pmtiles.writer import write

from tests.test_stream import Inline

# Two cells share a Z5 block and two lie on both sides of the date line.
CELLS = [(0, 200), (463, 200), (463, 201), (511, 200)]
# Split inside one cell, along a tile edge, and overlap two regions by one tile.
BOXES = {
    "east": "-180 35 -179 37",
    "west": "179 35 180 37",
    "left": "145.4 34 145.9 37",
    "right": "145.8 34 146.5 37",
}


class MergeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.painted = []
        self.fail_at = None
        self.record = {"viirs": "annual"}
        for target in (
            patch.object(stream, "ProcessPoolExecutor", Inline),
            patch.object(stream, "prepare"),
            patch.object(stream, "cache_global_buildings"),
            patch.object(stream, "require_space"),
            patch.object(stream, "rmtree"),
            patch.object(stream, "lit_cells", self.lit),
            patch.object(merge, "lit_cells", self.lit),
            patch.object(stream, "Region", lambda folder: Blank),
            patch.object(render, "render_cell", self.paint),
            patch.object(render, "cached_cell", self.paint),
            patch.object(
                inputs.tiles, "archive_sources", return_value={"osm_snapshot": "now"}
            ),
            patch.object(inputs, "identify", lambda cache: self.record),
            patch.object(merge, "viirs_digest", lambda cache: "annual"),
        ):
            self.enterContext(target)

    @staticmethod
    def lit(asset, *, extent=(0, 0, 512, 512)):
        x, y, w, h = extent
        return [(i, j) for i, j in CELLS if x <= i < x + w and y <= j < y + h]

    def paint(self, region, cell, zoom):
        """Vary light and mask over the world. One tile stays below the cutoff."""
        if cell == self.fail_at:
            raise InterruptedError
        self.painted.append(cell)
        side = 1 << (zoom - 1)
        v, u = np.mgrid[: side + 32, : side + 32] - render.EDGE
        x, y = (u + cell[0] * side) % (512 * side), v + cell[1] * side
        light = np.stack([(x * k + y * 7) % 251 for k in (3, 5, 11)], 2)
        light[(u // 256 == 1) & (v // 256 == 1)] = (3, 5, 9)
        mask = (x * 13 + y) % 256
        return tuple(Image.fromarray(a.astype("u1")) for a in (light, mask))

    def regions(self, *options, boxes=BOXES):
        folders = []
        for name, box in boxes.items():
            folders.append(str(self.root / name))
            args = ["--bbox", *box.split(), "-z11", "-o", folders[-1], *options]
            generate.main(args)
        return folders

    def same(self, first, second):
        for name in ("night.pmtiles", "night-dawn.pmtiles", "SHA256SUMS"):
            a, b = (
                (self.root / folder / name).read_bytes() for folder in (first, second)
            )
            self.assertEqual(a, b, name)

    def test_merged_regions_equal_the_whole_world(self):
        generate.main(["--world", "-z0-11", "-o", str(self.root / "whole")])
        folders = self.regions()
        self.painted.clear()
        generate.main(["merge", *folders, "-o", str(self.root / "merged")])
        self.assertFalse(self.painted)
        self.same("whole", "merged")
        # The order of the regions, progress messages and workers change nothing.
        options = ["-v", "-w", "3", "-o", str(self.root / "again")]
        generate.main(["merge", *reversed(folders), *options])
        self.same("whole", "again")
        data = (self.root / "merged/night.pmtiles").read_bytes()
        reader = Reader(MemorySource(data))
        self.assertEqual(reader.metadata()["output_zooms"], list(range(12)))
        self.assertIsNone(reader.get(11, 463 * 4 + 1, 801))
        self.assertIsNotNone(reader.get(11, 463 * 4, 800))

    def test_interrupted_merge_resumes(self):
        folders = self.regions()
        generate.main(["merge", *folders, "-o", str(self.root / "whole")])
        out = ["-o", str(self.root / "merged")]
        write = merge.atlas.write_block

        def stop(db, root, zoom, block, results):
            if zoom == 9:
                raise InterruptedError
            write(db, root, zoom, block, results)

        with (
            patch.object(merge.atlas, "write_block", stop),
            self.assertRaises(InterruptedError),
        ):
            generate.main(["merge", *folders, *out])
        with self.assertRaisesRegex(ValueError, "--resume"):
            generate.main(["merge", *folders, *out])
        with self.assertRaisesRegex(ValueError, "merge command"):
            generate.main(["--resume", *out])
        extra = self.regions(boxes={"extra": "-180 35 -178.5 37"})
        with self.assertRaisesRegex(ValueError, "request changed"):
            generate.main(["merge", *folders, *extra, "--resume", *out])
        with patch.object(merge, "copy_cell", side_effect=AssertionError):
            generate.main(["merge", *reversed(folders), "--resume", *out])
        self.same("whole", "merged")

    def test_unsuitable_regions_are_rejected(self):
        folders = self.regions()
        out = ["-o", str(self.root / "merged")]

        def fails(message, *regions):
            with self.assertRaisesRegex(ValueError, message):
                generate.main(["merge", *regions, *out])
            self.assertFalse((self.root / "merged").exists())
            # The corrected command must work without --resume.
            work = self.root / ".earth-nightlights/merged.atlas"
            self.assertFalse(work.exists())

        copy = str(self.root / "copy")
        shutil.copytree(folders[0], copy)
        fails("repeats", *folders, copy)
        fails("miss 1 of 4 lit cells", *folders[1:])
        fails("not a finished regional build", *folders, str(self.root / "absent"))
        manifest = Path(copy) / "manifest.json"
        record = json.loads(manifest.read_text())
        manifest.write_text(json.dumps({k: record[k] for k in record if k != "build"}))
        fails("does not record its build", copy)
        manifest.write_text(json.dumps(record))
        with (Path(copy) / "night-dawn.pmtiles").open("r+b") as file:
            file.seek(-1, 2)
            file.write(b"?")
        fails("Changed file", copy)
        with patch.object(merge, "viirs_digest", return_value="other"):
            fails("another VIIRS", *folders)
        low = str(self.root / "low")
        generate.main(["--bbox", *BOXES["east"].split(), "-z10", "-o", low])
        fails("different zooms", *folders, low)
        fails("11 or 12", low)
        self.record = {"viirs": "annual", "built": "other"}
        (mixed,) = self.regions(boxes={"mixed": BOXES["east"]})
        fails("differ in renderer, settings or inputs", *folders[1:], mixed)

    def test_overlapping_tiles_must_agree(self):
        folders = self.regions()
        name = self.root / "right"
        shutil.rmtree(name)
        paint = self.paint

        def brighter(region, cell, zoom):
            image, mask = paint(region, cell, zoom)
            return image.point(lambda v: min(255, v + 1)), mask

        with (
            patch.object(render, "render_cell", brighter),
            patch.object(render, "cached_cell", brighter),
        ):
            self.regions(boxes={"right": BOXES["right"]})
        with self.assertRaisesRegex(ValueError, "disagree at tile"):
            generate.main(["merge", *folders, "-o", str(self.root / "merged")])

    def test_png_regions_are_rejected(self):
        (folder,) = self.regions("-f", "png", boxes={"image": BOXES["east"]})
        with self.assertRaisesRegex(ValueError, "-f pmtiles"):
            generate.main(["merge", folder, "-o", str(self.root / "merged")])

    def test_leaf_directories(self):
        """A large archive keeps its entries in leaves."""
        path = self.root / "many.pmtiles"
        with write(path) as writer:
            sizes = np.random.default_rng(4).integers(0, 200, 20_000)
            for tile, size in enumerate(sizes.tolist()):
                writer.write_tile(tile, tile.to_bytes(4, "big") + bytes(size))
            writer.finalize(
                {"tile_type": TileType.WEBP, "tile_compression": Compression.NONE}, {}
            )
        archive = merge.Archive(path)
        self.assertGreater(archive.header["leaf_directory_length"], 0)
        reader = Reader(MemorySource(path.read_bytes()))
        for z, x, y in ((0, 0, 0), (6, 13, 41), (7, 3, 5)):
            self.assertEqual(archive(z, x, y), reader.get(z, x, y))
        self.assertEqual(archive.count(6), 4**6)
        with self.assertRaisesRegex(ValueError, "Missing tile"):
            archive(9, 0, 0)


class Blank:
    unobserved = frozenset()
