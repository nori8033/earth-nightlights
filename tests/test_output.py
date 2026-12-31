"""Exercise the public command without downloading inputs."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from earth_nightlights import (
    audit,
    generate,
    inputs,
    output,
    prepare,
    render,
    stream,
)
from earth_nightlights.checksums import file_sha256
from earth_nightlights.settings import OBS
from PIL import Image
from pmtiles.reader import MemorySource, Reader, all_tiles
from pmtiles.tile import zxy_to_tileid

from tests.test_stream import Inline


class RegionalCLI(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(stream, "ProcessPoolExecutor", Inline))
        self.enterContext(
            patch.object(prepare.tiles, "archive_sources", return_value={})
        )
        self.enterContext(patch.object(inputs, "identify", self.identify))
        self.enterContext(patch.object(stream, "require_space"))
        self.enterContext(patch.object(stream, "lit_cells", side_effect=self.cells))

    @staticmethod
    def identify(cache):
        return {str(k): file_sha256(path) for k, path in cache.files.items()}

    @staticmethod
    def cells(asset, *, extent):
        x, y, w, h = extent
        return [(i, j) for i in range(x, x + w) for j in range(y, y + h)]

    @staticmethod
    def paint(region, cell, zoom):
        size = (1 << (zoom - 1)) + 2 * render.EDGE
        return Image.new("RGB", (size, size), (18, 37, 50)), Image.new(
            "L", (size, size), 91
        )

    def synthetic_inputs(self):
        light = {"reference": np.ones((OBS, OBS), "f"), "unobserved": []}
        for mod in (prepare, audit):
            self.enterContext(patch.object(mod, "night_light", return_value=light))
        self.enterContext(patch.object(prepare.tiles, "cell_geometry", return_value={}))
        self.enterContext(
            patch.object(
                audit, "building_statistic", return_value=np.zeros((1024, 1024), "f")
            )
        )
        self.enterContext(patch.object(render, "render_cell", side_effect=self.paint))
        return self.enterContext(
            patch.object(
                prepare,
                "prepare_cell",
                return_value={
                    "lights": np.zeros((0, 6), "f"),
                    "evening": light["reference"],
                },
            )
        )

    def test_repeated_tiles_preserve_both_archives(self):
        rgb = Image.new("RGB", (1024, 256), (3, 5, 9))
        dawn = Image.new("L", rgb.size)
        rgb.putpixel((767, 255), (3, 5, 10))
        dawn.putpixel((768, 0), 1)
        levels = [(11, rgb, dawn, (0, 0)), (12, rgb, dawn, (0, 0))]
        expected = [
            (z, x, y, output.encode_webp(tile, z), output.encode_webp(mask, z))
            for z, image, layer, origin in levels
            for x, y, tile, mask in output.tiles(image, layer, origin)
        ]
        expected.sort(key=lambda record: zxy_to_tileid(*record[:3]))
        with patch.object(output, "encode_webp", wraps=output.encode_webp) as calls:
            records = list(output.encoded_tiles(levels))
            self.assertEqual(calls.call_count, 10)
        self.assertEqual(records, expected)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            header = output.pm_header(12, (0, 0), rgb.size, "webp")
            names = output.write_pmtiles(folder, expected, {"encoding": "webp"}, header)
            baseline = [(folder / name).read_bytes() for name in names]
            output.write_pmtiles(folder, records, {"encoding": "webp"}, header)
            self.assertEqual([(folder / name).read_bytes() for name in names], baseline)

    def test_failed_ghsl_download_stops_before_preparation(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                generate,
                "load_inputs",
                side_effect=OSError("download failed"),
            ),
            patch.object(stream, "prepare") as prepare,
        ):
            with self.assertRaisesRegex(OSError, "download failed"):
                generate.main(
                    ["--point", "35", "139", "--ghsl", tmp, "-o", tmp + "/out"]
                )
            prepare.assert_not_called()

    def test_invalid_requests_do_not_fetch(self):
        for request in (
            "",
            "--world --point 1 2",
            "--world -f png",
            "--point 1 2 -w0",
            "--world -z10",
            "--point 3 4 -z7",
            "--bbox -180 -90 180 90",
            "--bbox 20 4 10 7",
            "--point nan 40",
            "--point 60 4 --unknown-option",
        ):
            with (
                self.subTest(request=request),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                generate.parse_args([*request.split(), "-o", "unused"])

    def test_streamed_pmtiles_match_verbose_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            request = ["--bbox", "139.42", "35.61", "139.88", "35.74", "-o"]
            self.synthetic_inputs()
            main = base / "main"
            verbose = base / "verbose"
            generate.main([*request, str(main)])
            generate.main([*request, str(verbose), "-v"])
            self.assertFalse((main / "audit.json").exists())
            self.assertTrue((verbose / "audit.json").exists())
            for name in ("night.pmtiles", "night-dawn.pmtiles"):
                payload = (main / name).read_bytes()
                self.assertTrue(Reader(MemorySource(payload)).header()["clustered"])
                self.assertEqual(payload, (verbose / name).read_bytes())
                self.assertEqual(
                    {key for key, _ in all_tiles(MemorySource(payload))},
                    {(10, 908, 403), (10, 909, 403)},
                )

    def test_large_region_verbose_resume_preserves_both_archives(self):
        # One full Z5 block, with a lit cell right on its western edge.
        args = [
            "--bbox",
            "90",
            "66.51326044311186",
            "101.25",
            "70.61261423801925",
            "-z12",
            "-o",
        ]
        placed = self.synthetic_inputs()
        cell = (384, 112)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(stream, "lit_cells", return_value=[cell]),
        ):
            base = Path(tmp)
            normal, verbose, resumed = [
                base / name for name in ("normal", "verbose", "resumed")
            ]
            for dest, flags in [(normal, []), (verbose, ["-v"])]:
                placed.reset_mock()
                generate.main([*args, str(dest), *flags])
                self.assertEqual(
                    {c.args[1] for c in placed.call_args_list}, set(stream.ring(cell))
                )
            with (
                patch.object(generate, "bundle_region", side_effect=InterruptedError),
                self.assertRaises(InterruptedError),
            ):
                generate.main([*args, str(resumed)])
            placed.reset_mock()
            generate.main(["--resume", "-v", "-o", str(resumed)])
            placed.assert_not_called()
            self.assertFalse((normal / "audit.json").exists())
            for name in ("night.pmtiles", "night-dawn.pmtiles"):
                header = Reader(MemorySource((normal / name).read_bytes())).header()
                self.assertTrue(header["clustered"])
                self.assertEqual(header["addressed_tiles_count"], 128 * 128)
            for dest in (verbose, resumed):
                report = json.loads((dest / "audit.json").read_text())
                self.assertEqual(len(report["cells"]), 256)
                self.assertIn("open_water", report["cells"][0]["checks"])
                for name in ("night.pmtiles", "night-dawn.pmtiles", "manifest.json"):
                    self.assertEqual(
                        (normal / name).read_bytes(), (dest / name).read_bytes()
                    )

    def test_z8_quarters_and_unlit_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.synthetic_inputs()
            out = Path(tmp) / "quarters"
            with patch.object(stream, "lit_cells", return_value=[(455, 200)]):
                generate.main(
                    [
                        "--point",
                        "35.68",
                        "139.76",
                        "-z8",
                        "-f",
                        "png",
                        "-v",
                        "-o",
                        str(out),
                    ]
                )
            for name, expected, blank in [
                ("night", (18, 37, 50), (3, 5, 9)),
                ("dawn", 91, 0),
            ]:
                with Image.open(out / f"{name}.png") as tile:
                    self.assertEqual(tile.size, (256, 256))
                    self.assertEqual(tile.getpixel((128, 0)), expected)
                    for xy in ((127, 127), (128, 128), (0, 255)):
                        self.assertEqual(tile.getpixel(xy), blank)

    def test_point_and_range_share_the_highest_level(self):
        self.synthetic_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            for fmt, levels in [("png", "11"), ("xyz", "9-11"), ("pmtiles", "11")]:
                out = Path(tmp) / fmt
                generate.main(
                    [
                        "--point",
                        "35.68",
                        "139.76",
                        "-z",
                        levels,
                        "-f",
                        fmt,
                        "-o",
                        str(out),
                    ]
                )
            for name, prefix, mode in [("night", "", "RGB"), ("dawn", "dawn/", "L")]:
                root = Path(tmp)
                archive = "night.pmtiles" if not prefix else "night-dawn.pmtiles"
                tiles = dict(
                    all_tiles(MemorySource((root / "pmtiles" / archive).read_bytes()))
                )
                with Image.open(root / "png" / f"{name}.png") as pixels:
                    for source in (
                        io.BytesIO(tiles[11, 1819, 806]),
                        root / "xyz" / f"{prefix}11/1819/806.webp",
                    ):
                        with Image.open(source) as tile:
                            self.assertEqual(
                                tile.convert(mode).tobytes(), pixels.tobytes()
                            )

    def test_regional_resume_skips_prepared_and_rendered_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            viirs = base / "observations.tif"
            viirs.write_bytes(b"first")
            args = [
                "--bbox",
                "-0.3",
                "-0.4",
                "0.3",
                "-0.1",
                "-z9",
                "--viirs",
                str(viirs),
                "-o",
            ]
            request = [*args, str(base / "interrupted")]
            window = generate.parse_args(request).area.window
            self.assertEqual(window[2:], (2, 1))
            light = {
                "reference": np.ones((OBS, OBS), "f"),
                "unobserved": [],
            }
            calls = []

            def prepare_one(asset, cell, samples, **kw):
                calls.append(cell)
                if len(calls) == 2:
                    raise InterruptedError()
                return {"lights": np.zeros((0, 6), "f"), "evening": samples}

            def paint(region, cell, zoom):
                # Include non-black colors under a zero mask.
                return Image.new("RGB", (288, 288), (11, 15, 90)), Image.new(
                    "L", (288, 288), 0
                )

            with (
                patch.object(prepare, "night_light", return_value=light),
                patch.object(prepare.tiles, "archive_sources", return_value={}),
                patch.object(prepare, "prepare_cell", side_effect=prepare_one),
                patch.object(
                    render,
                    "render_cell",
                    side_effect=[paint(None, None, None), InterruptedError()],
                ),
            ):
                with self.assertRaises(InterruptedError):
                    generate.main(request)
                with self.assertRaisesRegex(ValueError, "--resume"):
                    generate.main(request)
                with self.assertRaisesRegex(ValueError, "changed"):
                    generate.main([*request, "--resume", "-z10"])
                viirs.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "inputs changed"):
                    generate.main([*request, "--resume"])
                viirs.write_bytes(b"first")
                with self.assertRaises(InterruptedError):
                    generate.main([*request, "--resume"])
                # The two cells share six of their nine input cells.
                self.assertEqual(len(calls), 13)
                self.assertEqual(calls.count(calls[1]), 2)
            with (
                patch.object(
                    prepare,
                    "prepare_cell",
                    side_effect=AssertionError("repeated preparation"),
                ),
                patch.object(render, "render_cell", side_effect=paint) as draw,
            ):
                generate.main(["--resume", "-o", request[-1], "--viirs", str(viirs)])
                draw.assert_called_once()
                self.assertEqual(draw.call_args.args[1], (256, 256))
            with (
                patch.object(prepare, "night_light", return_value=light),
                patch.object(prepare.tiles, "archive_sources", return_value={}),
                patch.object(prepare, "prepare_cell", side_effect=prepare_one),
                patch.object(render, "render_cell", side_effect=paint),
            ):
                generate.main([*args, str(base / "fresh")])
            for name in ("night.pmtiles", "night-dawn.pmtiles"):
                self.assertEqual(
                    (base / "interrupted" / name).read_bytes(),
                    (base / "fresh" / name).read_bytes(),
                )
            self.assertFalse((base / ".earth-nightlights/interrupted.atlas").exists())

    def test_resume_restores_point_and_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = tmp + "/point"
            with (
                patch.object(stream, "prepare", side_effect=InterruptedError),
                self.assertRaises(InterruptedError),
            ):
                generate.main(["--point", "35", "139", "-f", "png", "-z12", "-o", out])
            args = generate.parse_args(["--resume", "-o", out])
            self.assertEqual(
                (args.point, args.zoom, args.format), ([35, 139], [12], "png")
            )
            with self.assertRaisesRegex(ValueError, "changed"):
                generate.main(["--resume", "-o", out, "--point", "36", "139"])

    def test_protomaps_file_is_bound_to_the_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "basemap.pmtiles"
            source.write_bytes(b"map")
            request = ["--point", "35", "139", "-z12", "-o", tmp + "/new"]
            option = ["--protomaps", str(source)]
            with patch.object(stream, "prepare", side_effect=InterruptedError):
                with self.assertRaisesRegex(ValueError, "Missing input file"):
                    generate.main([*request, "--protomaps", tmp + "/absent"])
                with self.assertRaises(InterruptedError):
                    generate.main([*request, *option])
                with self.assertRaisesRegex(ValueError, "inputs changed"):
                    generate.main(["--resume", "-o", tmp + "/new"])
                with self.assertRaises(InterruptedError):
                    generate.main(["--resume", "-o", tmp + "/new", *option])

    def test_resume_needs_a_checkpoint(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "No checkpoint"),
        ):
            generate.main(["--point", "35", "139", "--resume", "-o", tmp + "/missing"])

    def test_point_xyz(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            argv = ["--point", "35.68", "139.76", "-o", str(out), "-z11", "-f", "xyz"]
            placed = self.synthetic_inputs()
            generate.main(argv)
            self.assertEqual(
                {call.args[1] for call in placed.call_args_list},
                set(stream.ring((454, 201))),
            )
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                generate.main(argv)
            self.assertEqual(placed.call_count, 9)
            index = json.loads((out / "index.json").read_text())
            self.assertEqual(index["origin"], [1819, 806])
            self.assertEqual(len(index["entries"]), 1)
            for prefix in ("", "dawn/"):
                with Image.open(out / (prefix + "11/1819/806.webp")) as tile:
                    self.assertEqual(tile.size, (256, 256))
