"""Decode every storage format and check the world position of partial tiles."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from earth_nightlights import pyramid
from earth_nightlights.generate import parse_args
from earth_nightlights.output import export, image_levels
from earth_nightlights.pyramid import reduce_images
from PIL import Image
from pmtiles.reader import MemorySource, Reader
from pmtiles.tile import TileType


class PyramidExport(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)
        self.args = ["--point", "0", "0", "-o", str(self.folder / "new")]
        rng = np.random.default_rng(22)
        self.image = Image.fromarray(
            rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        )
        self.mask = Image.fromarray(rng.integers(0, 256, (256, 256), dtype=np.uint8))

    def test_levels(self):
        self.assertEqual(parse_args(self.args).zoom, [10])
        args = parse_args(self.args + ["-z8-11"])
        self.assertEqual(args.zoom, [8, 9, 10, 11])
        for level in ("7", "13", "10-9", "8-99", "9,10", "8-"):
            with (
                self.subTest(level=level),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(self.args + ["-z", level])

    def test_large_png_round_trip(self):
        # Scale the safety limit and processing blocks down for this fixture.
        args = parse_args(self.args + ["-z10-11", "-f", "png"])
        origin = (256, 256)
        layers = self.image, self.mask
        with (
            patch.object(Image, "MAX_IMAGE_PIXELS", 20000),
            patch.object(pyramid, "SIDE", 128),
        ):
            rgb, mask = layers
            levels = image_levels(rgb, mask, origin, args.zoom)
            export(self.folder, args, levels, origin, rgb.size, {})
            with self.assertRaises(Image.DecompressionBombError):
                Image.open(self.folder / "night-z11.png")
        for zoom in args.zoom:
            expected = reduce_images(*layers, 1 << (11 - zoom))
            for name, layer in zip(("night", "dawn"), expected, strict=True):
                with Image.open(self.folder / f"{name}-z{zoom}.png") as im:
                    self.assertEqual(im.size, layer.size)
                    self.assertEqual(im.tobytes(), layer.tobytes())

    def test_pmtiles(self):
        args = parse_args(self.args + ["-z9-11"])
        origin = (3 * 256, 5 * 256)
        export(
            self.folder,
            args,
            image_levels(self.image, self.mask, origin, args.zoom),
            origin,
            self.image.size,
            {},
        )
        reduced = reduce_images(self.image, self.mask, 4)
        for i, suffix in enumerate(["", "-dawn"]):
            reader = Reader(
                MemorySource(
                    (self.folder / ("night" + suffix + ".pmtiles")).read_bytes()
                )
            )
            self.assertTrue(reader.header()["clustered"])
            self.assertEqual(reader.header()["tile_type"], TileType.WEBP)
            self.assertEqual(reader.metadata()["output_zooms"], [9, 10, 11])
            self.assertIn(
                "https://www.openstreetmap.org/copyright",
                reader.metadata()["attribution"],
            )
            mode = "L" if i else "RGB"
            with Image.open(io.BytesIO(reader.get(11, 3, 5))) as im:
                self.assertEqual(
                    im.convert(mode).tobytes(), [self.image, self.mask][i].tobytes()
                )
            with Image.open(io.BytesIO(reader.get(9, 0, 1))) as im:
                self.assertEqual(
                    im.convert(mode).crop((192, 64, 256, 128)).tobytes(),
                    reduced[i].tobytes(),
                )
                if not i:
                    self.assertEqual(
                        im.convert("RGBA").getchannel("A").getbbox(),
                        (192, 64, 256, 128),
                    )

    def test_release_pairing_by_metadata_ranges(self):
        def metadata(name):
            path = (
                self.folder
                / name.removesuffix("-dawn")
                / ("night-dawn.pmtiles" if name.endswith("-dawn") else "night.pmtiles")
            )
            with path.open("rb") as file:

                def read(offset, length):
                    file.seek(offset)
                    return file.read(length)

                reader = Reader(read)
                start = reader.header()["tile_data_offset"]
                info = reader.metadata()
                self.assertLessEqual(file.tell(), start)
                return info

        def matches(night, dawn):
            return (
                night["layer_role"] == "night_rgb"
                and dawn["layer_role"] == "dawn_attenuation"
                and night["has_dawn"]
                and dawn["has_dawn"]
                and night["release_id"] == dawn["release_id"]
            )

        black = Image.new("L", self.image.size)
        for name, mask in (
            ("a", black),
            ("copy", black),
            ("b", self.mask),
        ):
            args = parse_args(self.args)
            (self.folder / name).mkdir()
            export(
                self.folder / name,
                args,
                image_levels(self.image, mask, (256, 512), args.zoom),
                (256, 512),
                self.image.size,
                {},
            )
        night, dawn = metadata("a"), metadata("a-dawn")
        self.assertRegex(night["release_id"], r"^[0-9a-f]{64}$")
        self.assertTrue(matches(night, dawn))
        self.assertTrue(matches(night, metadata("copy-dawn")))
        self.assertFalse(matches(dawn, night))
        self.assertFalse(matches(night, metadata("b-dawn")))

    def test_dawn_weights(self):
        image = Image.new("RGB", (256, 256))
        image.paste("white", (0, 0, 128, 256))
        mask = Image.new("L", image.size)
        mask.paste(200, (0, 0, 128, 256))
        _, reduced = reduce_images(image, mask, 2)
        self.assertEqual(reduced.getpixel((63, 10)), 200)
        self.assertEqual(reduced.getpixel((64, 10)), 0)
