"""Render synthetic cells and check seams, brightness, water and dawn masks."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
from earth_nightlights import lamps, render
from earth_nightlights.generate import parse_args
from earth_nightlights.settings import BACKGROUND, OBS, SIDE
from threadpoolctl import threadpool_limits

from tests import scene
from tests.image_reference import assert_matches

EXTENT = (454, 201, 2, 1)


class OpticsTest(unittest.TestCase):
    def test_compact_lamp_conserves_color_and_dawn_loss(self):
        points = np.zeros((33, 33, 4), "f")
        points[16, 16] = [1, 2, 3, 0.5]
        image = render.spread_native(points)
        np.testing.assert_allclose(image.sum(axis=(0, 1)), points[16, 16], rtol=1e-5)
        self.assertGreater(image[15:18, 15:18, 0].sum(), 0.85)
        self.assertGreater(image[16, 18, 0], 0)

    def test_center_metering_spares_dim_blocks_and_isolated_peaks(self):
        light = np.array([[20, 100, 100]], "f")
        urban = np.array([[1, 0, 1]], "f")
        flux = np.full((1, 3, 3), 150, "f")
        with mock.patch.dict(render.E, center_reduction=0):
            before = render.expose(flux, light, urban)
        after = render.expose(flux, light, urban)
        np.testing.assert_array_equal(before[:, :2], after[:, :2])
        self.assertTrue(np.all(after[:, 2] < before[:, 2]))

    def test_local_contrast_separates_blocks_and_downtown_lamps(self):
        urban = np.ones((96, 96), "f")
        for step, level in [(16, 0.16), (2, 0.65)]:
            with self.subTest(step=step):
                bands = np.indices(urban.shape)[1] // step % 2
                luma = (level + 0.04 * bands).astype("f")
                rgb = luma[..., None] * np.array([1, 0.9, 0.7], "f")
                after = render.local_contrast(rgb, urban)
                self.assertGreater(after[..., 0].std(), luma.std())
                np.testing.assert_allclose(
                    after[..., 2], 0.7 * after[..., 0], atol=1e-6
                )
                np.testing.assert_array_equal(
                    render.local_contrast(rgb, 0 * urban), rgb
                )

    def test_local_contrast_preserves_dark_gaps_and_limits_peaks(self):
        urban = np.ones((64, 64), "f")
        rgb = np.full((64, 64, 3), 0.7, "f")
        np.testing.assert_allclose(render.local_contrast(rgb, urban), rgb, atol=1e-6)
        rgb[:, 7] = 0.035
        rgb[:, 8] = 0
        rgb[:, 9] = [1, 0.9, 0.7]
        rgb[:, 10] = 0.98
        after = render.local_contrast(rgb, urban)
        np.testing.assert_array_equal(after[:, 7:10], rgb[:, 7:10])
        self.assertTrue(np.all(after[:, 10] < 1))
        np.testing.assert_array_equal(after > 0, rgb > 0)

    def test_highlights_retain_order_and_leave_midtones_alone(self):
        x = np.array([[0, 1, 2, 3, 4, 6, 8, 12]], "f")
        flux = x[..., None] * np.array([1, 0.8, 0.5], "f")
        flux *= render.E["unit_radiance"] / render.E["response"]
        light = np.ones_like(x)
        rgb = render.expose(flux, light, light * 0)
        with mock.patch.dict(render.E, highlight_start=20):
            plain = render.expose(flux, light, light * 0)
        np.testing.assert_array_equal(rgb[:, :3], plain[:, :3])
        self.assertTrue(np.all(np.diff(rgb[0, :, 0]) > 0))
        self.assertTrue(np.all(rgb[0, 3:, 0] < plain[0, 3:, 0]))
        self.assertTrue(np.all(rgb[0, 1:, 0] > rgb[0, 1:, 1]))

    def test_finish_preserves_shadows_and_separates_bright_points(self):
        rgb = np.full((32, 32, 3), 0.88, "f")
        rgb[:, :4] = 0
        rgb[:, 4:6] = [0.04, 0.03, 0.02]
        power = np.full((32, 32), 4 * render.E["unit_radiance"], "f")
        power[16, 16] *= 8
        result = render.finish_light(rgb, power)
        np.testing.assert_array_equal(result[:, :6], rgb[:, :6])
        np.testing.assert_array_equal(result[16, 16], np.ones(3))
        self.assertEqual(np.count_nonzero(np.all(result == 1, axis=2)), 1)
        self.assertLess(result[16, 15, 0], rgb[16, 15, 0])
        self.assertEqual(result.dtype, np.float32)

    def test_chroma_stays_in_gamut_before_linearization(self):
        rng = np.random.default_rng(71)
        rgb = rng.random((128, 128, 3), dtype="f")
        rgb[..., 2] *= 0.05
        result = render.finish_light(rgb, np.ones(rgb.shape[:2], "f"))
        self.assertTrue(np.all((result >= 0) & (result <= 1)))
        with np.errstate(invalid="raise"):
            render.linear_light(result, result[..., 0])

    def test_finish_retains_warm_and_cool_hues(self):
        for color in ([0.42, 0.35, 0.28], [0.28, 0.35, 0.42]):
            rgb = np.full((16, 16, 3), color, "f")
            result = render.finish_light(rgb, np.ones((16, 16), "f"))
            self.assertGreater(np.ptp(result[8, 8]), np.ptp(rgb[8, 8]))
            self.assertEqual(result[8, 8].argmax(), rgb[8, 8].argmax())
            self.assertLess(result[8, 8] @ render.WEIGHTS, rgb[8, 8] @ render.WEIGHTS)

    @mock.patch.dict(render.E, preclip_gain=1)
    def test_sparse_lights_keep_more_of_their_midtones(self):
        levels = np.array([0, 12, 50, 400], "f")
        flux = np.broadcast_to(levels[None, :, None], (2, 4, 3))
        urban = np.array([[0] * 4, [1] * 4], "f")
        rgb = render.expose(flux, np.ones_like(urban), urban)
        self.assertTrue(np.all(rgb[:, 0] == 0))
        self.assertTrue(np.all(rgb[0, 1:3] > rgb[1, 1:3]))
        self.assertTrue(np.all((rgb[:, -1] > 0.90) & (rgb[:, -1] < 0.99)))
        self.assertTrue(np.all(np.diff(rgb, axis=1) > 0))


class DawnTest(unittest.TestCase):
    def test_only_the_shop_share_leaves_a_street_light(self):
        samples = np.full((18, 18), 20, "f")
        with mock.patch.multiple(render, SIDE=64, OBS=6):
            for flux in (0.2, 200):
                previous = None
                for share in (0, 0.01, 0.25, 1):
                    light = np.array(
                        [[32.5, 32.5, flux, flux / 2, flux / 4, share]], "f"
                    )
                    rgb, off = render.render_patch(light, samples, samples * 0, 0)
                    if previous is not None:
                        np.testing.assert_array_equal(rgb, previous)
                    previous = rgb
                    lit = rgb.max(axis=2) > 0
                    self.assertTrue(lit[32, 32])
                    if flux == 200:
                        self.assertTrue(lit[32, 34])
                    np.testing.assert_allclose(off[lit], share, atol=1e-5)
                    self.assertFalse(off[~lit].any())

    def test_two_street_lights_share_a_pixel(self):
        samples = np.full((18, 18), 20, "f")
        pair = np.array([[32.5, 32.5, 1, 2, 3, 0.5], [32.5, 32.5, 3, 2, 1, 0]], "f")
        luma = pair[:, 2:5] @ render.WEIGHTS
        with mock.patch.multiple(render, SIDE=64, OBS=6):
            _, off = render.render_patch(pair, samples, samples * 0, 0)
        self.assertAlmostEqual(
            float(off[32, 32]), float(0.5 * luma[0] / luma.sum()), places=5
        )


class SparseRegion:
    """Lamps all over the patch and observed light in one small place."""

    unobserved = frozenset()

    def __init__(self, rows, cols):
        self.reference = np.zeros((3 * OBS, 3 * OBS), "f")
        self.reference[rows, cols] = 30
        rng = np.random.default_rng(8)
        self.lights = rng.random((300_000, lamps.COLUMNS), "f")
        xy = self.lights[:, :2] * (SIDE + 1024) - 512
        self.lights[:, :2] = np.floor(xy * 64) / 64

    def lights_around(self, cell, pad):
        lights = self.lights.copy()
        lights[:, :2] += pad
        inside = (lights[:, :2] >= 0) & (lights[:, :2] < SIDE + 2 * pad)
        return lights[inside.all(axis=1)]

    def samples_around(self, cell, name):
        return self.reference if name == "reference" else 0.2 * self.reference


class LitBoxTest(unittest.TestCase):
    def test_rendering_only_the_lit_box_changes_no_pixel(self):
        widest = render.margin(8)
        # Light inside the cell, and light of the eastern neighbor that reaches it.
        places = {
            "inside": (slice(250, 253), slice(300, 306)),
            "beside": (slice(200, 202), slice(2 * OBS, 2 * OBS + 1)),
        }
        for name, place in places.items():
            region = SparseRegion(*place)
            for zoom in (9, 11, 12):
                with self.subTest(name=name, zoom=zoom):
                    part = render.render_cell(region, (0, 0), zoom)
                    with mock.patch.multiple(
                        render,
                        lit_box=lambda reference, keep: (0, 0, SIDE, SIDE),
                        margin=lambda zoom: widest,
                    ):
                        whole = render.render_cell(region, (0, 0), zoom)
                    self.assertIsNotNone(whole[1].getbbox())
                    for a, b in zip(part, whole, strict=True):
                        np.testing.assert_array_equal(a, b)

    def test_distant_light_leaves_the_cell_dark(self):
        region = SparseRegion(slice(200, 202), slice(2 * OBS + 8, 2 * OBS + 9))
        self.assertIsNone(render.lit_box(region.reference, render.EDGE))


class RenderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.region = scene.Scene(scene.prepare(cls.root / "region", EXTENT))

    def test_neighbor_hashes_match(self):
        left, right = [
            render.render_tile_area(self.region, (x, 201), 11)[2] for x in (454, 455)
        ]
        for key in ("x/455/201", "dawn/x/455/201"):
            self.assertEqual(left[key], right[key])

    def test_cells_above_and_beside_each_other_share_their_edges(self):
        # Rows 162 and 163 lie where filter sizes that follow the latitude change.
        # The columns lie on both sides of the date line.
        folder = scene.prepare(self.root / "square", (511, 162, 2, 2))
        region = scene.Scene(folder)
        for zoom in (8, 12):
            side = 1 << (zoom - 1)
            cells = {
                (i, j): [
                    np.asarray(a, "i2")
                    for a in render.render_cell(
                        region, ((511 + i) % 512, 162 + j), zoom
                    )
                ]
                for i in (0, 1)
                for j in (0, 1)
            }
            # The audit and the atlas compare 8 pixels on each side of an edge.
            # A cell image starts EDGE pixels before the corner of its cell.
            end = render.EDGE + side
            near, far = slice(end - 8, end + 8), slice(render.EDGE - 8, render.EDGE + 8)
            for k in (0, 1):  # Image and dawn mask.
                for i in (0, 1):
                    np.testing.assert_array_equal(
                        cells[i, 0][k][near], cells[i, 1][k][far]
                    )
                for j in (0, 1):
                    np.testing.assert_array_equal(
                        cells[0, j][k][:, near], cells[1, j][k][:, far]
                    )
                corner = cells[0, 0][k][near, near]
                for other in (cells[1, 0][k][near, far], cells[0, 1][k][far, near]):
                    np.testing.assert_array_equal(corner, other)
                np.testing.assert_array_equal(corner, cells[1, 1][k][far, far])

    def test_light_follows_the_satellite(self):
        cell = (454, 201)
        pad = render.margin(8)
        rgb, off = render.render_patch(
            self.region.lights_around(cell, pad),
            *(self.region.samples_around(cell, k) for k in ("reference", "evening")),
            pad,
        )
        inner = rgb[pad:-pad, pad:-pad].max(axis=2)
        # The peak lies at 0.3, 0.3 of the cell.
        peak = inner[500:720, 500:720].mean()
        self.assertGreater(peak, 2 * inner[1500:1720, 1500:1720].mean())
        water = inner[int(0.430 * SIDE) : int(0.445 * SIDE)]
        self.assertGreater(water[:, 1023:1026].mean(), 20 * water[:, 200:800].mean())
        share = off[pad:-pad, pad:-pad]
        self.assertTrue(share.min() >= 0 and 0.1 < share[inner > 0.2].mean() < 0.6)

    def test_lone_road_reaches_its_radiance_but_not_a_distant_glow(self):
        x = np.arange(0, SIDE + 512, 2, "f")
        lights = np.zeros((len(x), lamps.COLUMNS), "f")
        lights[:, 0], lights[:, 1], lights[:, 2:5] = x, SIDE + 256.5, 0.01
        # The road follows the southern edge of the cell.
        south = (np.arange(3 * OBS) + 0.5) / OBS - 2
        line = np.repeat(10 * np.exp(-(south**2) / 0.0002)[:, None], 3 * OBS, 1).astype(
            "f"
        )
        flat = np.full_like(line, 10)
        levels = [
            render.render_patch(lights, light, 0 * light, 256)[0][SIDE + 256].mean()
            for light in (line, flat)
        ]
        self.assertGreater(levels[0], 3 * levels[1])

    def test_reduction_keeps_light(self):
        rng = np.random.default_rng(5)
        rgb, off = rng.random((64, 64, 3), "f"), rng.random((64, 64), "f")
        small, share = render.reduce_light(rgb, off, 4)
        self.assertAlmostEqual(
            float((small**2.2).mean()), float((rgb**2.2).mean()), places=4
        )
        weights = rgb**2.2 @ render.WEIGHTS
        lost = (small**2.2 @ render.WEIGHTS * share).mean()
        self.assertAlmostEqual(float(lost), float((weights * off).mean()), places=4)

    @mock.patch.dict(render.E, highlight_start=10, preclip_gain=1)
    def test_shoulder_lowers_only_tones_below_the_peak(self):
        flux = np.repeat(np.linspace(0, 400, 4000, dtype="f")[None, :, None], 3, 2)
        light = np.full(flux.shape[:2], 30, "f")
        urban = np.ones_like(light)
        with mock.patch.dict(render.E, toe=0, shoulder_depth=0):
            plain = render.expose(flux, light, urban).max(axis=2)[0]
        with mock.patch.dict(render.E, toe=0):
            shaped = render.expose(flux, light, urban).max(axis=2)[0]
        low, peak = plain <= render.E["shoulder_from"], plain >= 1 - 1e-6
        self.assertTrue(low.any() and peak.any())
        np.testing.assert_allclose(shaped[low], plain[low], atol=1e-6)
        np.testing.assert_allclose(shaped[peak], 1, atol=1e-5)
        self.assertAlmostEqual(
            float((plain - shaped).max()), render.E["shoulder_depth"], delta=0.002
        )
        self.assertTrue((np.diff(shaped) >= -1e-6).all())

    def test_stored_pixels_return_the_same_light(self):
        rng = np.random.default_rng(6)
        rgb = rng.random((32, 32, 3), "f") * rng.random((32, 32, 1), "f")
        image, mask = render.to_images(rgb, np.zeros((32, 32), "f"))
        again, _ = render.from_images(image, mask)
        np.testing.assert_allclose(again, rgb, atol=0.004)
        dark, _ = render.to_images(np.zeros((1, 1, 3), "f"), np.zeros((1, 1), "f"))
        self.assertEqual(dark.getpixel((0, 0)), tuple(BACKGROUND))
        self.assertFalse(render.from_images(dark, dark.convert("L"))[0].any())

    def test_dark_and_unobserved_cells(self):
        root = scene.prepare(self.root / "dark", (454, 201, 1, 1), dark={(454, 201)})
        region = scene.Scene(root)
        self.assertEqual(region.load((454, 201), "lights").shape, (0, lamps.COLUMNS))
        for unobserved in (set(), {(454, 201)}):
            region.unobserved = unobserved
            image, mask = render.render_cell(region, (454, 201), 9)
            self.assertEqual(image.getextrema(), tuple((v, v) for v in BACKGROUND))
            self.assertIsNone(mask.getbbox())

    @threadpool_limits.wrap(limits=1)
    def test_reference_tile(self):
        args = parse_args(
            [
                "--point",
                "35.8",
                "139.45",
                "-z11",
                "-f",
                "png",
                "-o",
                str(self.root / "new"),
            ]
        )
        self.assertEqual(args.area.bounds[:2], (1817, 805))
        image, mask, _ = render.render_tile_area(self.region, args.area.window[:2], 11)
        for name, layer in (("night", image), ("dawn", mask)):
            assert_matches(
                layer.crop((256, 256, 512, 512)),
                f"{name}-z11.png",
                max_delta=2,
                max_changed_fraction=0.001,
            )


class EmitterTest(unittest.TestCase):
    @staticmethod
    def lights(cell, geometry, stats, reference):
        place = lamps.Surroundings(cell, geometry, stats)
        return lamps.place_lights(place, geometry, reference)

    def test_lights_belong_to_one_cell_and_repeat(self):
        cell = (454, 201)
        light = scene.reference(cell)
        first = self.lights(cell, scene.geometry(), scene.statistics(), light)
        second = self.lights(cell, scene.geometry(), scene.statistics(), light)
        np.testing.assert_array_equal(first, second)
        self.assertTrue((first[:, 2:5] >= 0).all())
        # Ground pools and shops may spill over the edge by a few pixels only.
        self.assertGreater(first[:, :2].min(), -20)
        self.assertLess(first[:, :2].max(), SIDE + 20)
        self.assertTrue(first[:, 5].min() >= 0 and first[:, 5].max() <= 1)
        np.testing.assert_array_equal(first[:, :2] * 64 % 1, 0)

    def test_main_road_spacing_moves_no_other_light(self):
        cell = (454, 201)
        street_lights = lamps.street_lights
        split = lamps.split_shop_light

        def place(step):
            groups = []
            fronts = []

            def record_fronts(*args):
                rows = split(*args)
                fronts.append(rows)
                return rows

            def record(*args):
                for group in street_lights(*args):
                    groups.append(group)
                    yield group

            with (
                mock.patch.dict(lamps.LAMPS, main_step_m=step),
                mock.patch.object(lamps, "street_lights", record),
                mock.patch.object(lamps, "split_shop_light", record_fronts),
            ):
                lights = self.lights(
                    cell, scene.geometry(), scene.statistics(), scene.reference(cell)
                )
            # Layers come in order of their names: bridge, primary, residential.
            count = sum(len(g[0]) for g in groups) + sum(map(len, fronts))
            return lights[count:], groups, fronts[-1]

        others, near, local = place(48)
        moved_others, far, moved_local = place(72)
        np.testing.assert_array_equal(local, moved_local)
        self.assertLess(len(far[1][0]), len(near[1][0]))
        for before, after in zip(near[2][:5], far[2][:5], strict=True):
            np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(others, moved_others)

    def test_facility_colors_take_nothing_extra_from_the_cell_stream(self):
        place = lamps.Surroundings((454, 201), scene.geometry(), scene.statistics())
        x = y = np.linspace(0, SIDE - 1, 500)
        first, second = np.random.default_rng(7), np.random.default_rng(7)
        lamps.facility_colors(place, x, y, first)
        place.colors(x, y, second)
        self.assertEqual(first.random(), second.random())

    def test_a_pixel_holds_every_light_of_its_poisson_draw(self):
        expected = np.zeros((4, 4))
        expected[1, 2] = 40
        row, col = lamps.poisson_pixels(expected, np.random.default_rng(3))
        row, col = list(row), list(col)
        self.assertGreater(len(row), 20)
        self.assertEqual((set(row), set(col)), ({1}, {2}))

    def test_tall_buildings_can_hold_several_lights_per_pixel(self):
        cell, place = (454, 201), scene.statistics()
        towers = place | {"volume": place["built"] * 40}
        surroundings = lamps.Surroundings(cell, {}, towers)
        with mock.patch.dict(lamps.LAMPS, single_flux=0.05):
            *_, singles = lamps.buildings(surroundings, np.random.default_rng(cell))
        x, y = singles[:2]
        pixels = np.unique(np.floor(np.stack([x, y]) / 2), axis=1).shape[1]
        self.assertGreater(len(x), 1.5 * pixels)

    def test_building_lights_stay_on_land_on_either_bank(self):
        cell = (454, 201)
        built = np.zeros_like(scene.statistics()["built"])
        built[512:544, 512:544] = 6000
        stats = {"built": built, "volume": built * 40, "nonresidential": built}
        place = lamps.Surroundings(cell, scene.geometry(), stats)
        water = place.fine["water"]
        for axis in (water, water.T):
            for dry in (0, 1, None):
                # Only one column or row of each 2×2 block is dry, or neither.
                water.fill(True)
                if dry is not None:
                    axis[:, dry::2] = False
                groups = list(lamps.buildings(place, np.random.default_rng(cell)))
                for x, y, *_ in groups:
                    xy = np.column_stack((x, y)).astype("f")
                    stored = np.rint(xy * 64) / 64
                    self.assertFalse(lamps.sample(water, *stored.T).any())
                # About half of the strong points survive on either bank.
                strong = groups[-1][0]
                if dry is not None:
                    self.assertTrue(400 < len(strong) < 600)

    def test_lights_where_main_road_pieces_meet(self):
        # Two pieces that share a vertex, and one that stands alone.
        ends = [
            [0.01, 0.05],
            [0.05, 0.05],
            [0.05, 0.05],
            [0.09, 0.05],
            [0.01, 0.09],
            [0.09, 0.09],
        ]
        roads = {"primary": (np.array(ends), np.array([2, 2, 2]), np.zeros((3, 2)))}
        place = lamps.Surroundings((454, 201), {}, scene.statistics())
        light = np.full((1024, 1024), 30, "f")
        x, y, flux, _, _ = lamps.junction_lights(
            place, roads, light, np.random.default_rng(4)
        )
        np.testing.assert_allclose(np.column_stack([x, y]), [[0.05 * SIDE] * 2], atol=2)
        self.assertGreater(flux[0], 0)

    def test_junctions_on_water_or_outside_after_rounding_are_removed(self):
        cell = (454, 201)
        place = lamps.Surroundings(cell, {}, scene.statistics())
        place.fine["water"][44, 42] = True
        joins = (
            np.array([40, 42, SIDE]),
            np.full(3, 44),
            np.ones(3),
            np.ones((3, 3)),
            0,
        )
        with mock.patch.object(lamps, "junction_lights", return_value=joins):
            lights = lamps.place_lights(place, {}, scene.reference(cell))
        points = set(map(tuple, lights[:, :2]))
        self.assertIn((40, 44), points)
        self.assertNotIn((42, 44), points)
        self.assertNotIn((SIDE, 44), points)

    def test_noise_continues_across_cells_and_the_date_line(self):
        for west, east in (((454, 201), (455, 201)), ((511, 201), (0, 201))):
            a, b = (lamps.noise(c, 67, 1) for c in (west, east))
            step = np.abs(np.diff(a, axis=1)).max()
            self.assertLess(np.abs(a[:, -1] - b[:, 0]).max(), 2 * step)
            self.assertAlmostEqual(float(a.std()), 1, delta=0.35)

    def test_walk_skips_gaps_and_tile_margins(self):
        rng = np.random.default_rng(1)
        # Two separate lines. The first continues into the margin of its tile.
        points = np.array([[0, 0.05], [0.13, 0.05], [0.5, 0.51], [0.6, 0.51]])
        corners = np.array([[0, 0], [0.5, 0.5]])
        x, y = lamps.along((points, np.array([2, 2]), corners), 4, rng)
        self.assertLess(x[y < 200].max(), SIDE / 8)
        self.assertTrue(((x < SIDE / 8) | (x >= SIDE / 2)).all())
        self.assertAlmostEqual(len(x), (0.125 + 0.1) * SIDE / 4, delta=3)

    def test_short_paths_can_stay_dark_and_disconnected_lines_do_not_join(self):
        points = np.array([[1, 1], [1.5, 1], [32, 1], [32, 1]]) / SIDE
        paths = points, np.array([2, 2]), np.zeros((2, 2))
        x, y = lamps.along(paths, 8, np.random.default_rng(1))
        self.assertEqual(len(x), 0)
        self.assertEqual(len(y), 0)

    def test_bridge_is_not_a_shop_and_only_mapped_crossings_light_water(self):
        cell = (454, 201)
        span = scene.geometry()["motorway/bridge"]
        surface = {"water": scene.polygon(0, 0, 1, 1)}
        place = lamps.Surroundings(cell, surface, scene.statistics())
        light = np.ones_like(place.built)
        roads = {"primary": span, "primary/bridge": span}
        street, crossing = lamps.street_lights(place, roads, light, place.px / 2)
        self.assertEqual(len(street[0]), 0)
        self.assertTrue(len(crossing[0]) and np.all(crossing[2] > 0))
        np.testing.assert_array_equal(crossing[4], 0)

    def test_road_dimming_preserves_shop_light(self):
        place = lamps.Surroundings((454, 201), {}, scene.statistics())
        span = scene.geometry()["motorway/bridge"]
        roads = {"primary": span, "primary/bridge": span}
        light = np.full_like(place.built, 20)

        def draw():
            return tuple(lamps.street_lights(place, roads, light, place.px / 2))

        street, bridge = draw()
        with mock.patch.dict(lamps.LAMPS, open_road=0, frontage=0):
            shops, unlit_bridge = draw()
        self.assertGreater(shops[2].sum(), 0)
        self.assertLess(shops[2].sum(), street[2].sum())
        # The shop fraction of each lamp is the part eligible to switch off.
        np.testing.assert_allclose(street[2] * street[4], shops[2], atol=1e-6)
        self.assertGreater(bridge[2].sum(), 0)
        np.testing.assert_array_equal(unlit_bridge[2], 0)

    def test_bridges_and_expressways_use_open_road_power(self):
        span = scene.geometry()["motorway/bridge"]
        roads = {key: span for key in ("motorway", "primary", "primary/bridge")}
        stats = {k: np.zeros_like(v) for k, v in scene.statistics().items()}
        place = lamps.Surroundings((454, 201), {}, stats)
        light = np.full_like(place.built, 12)
        with mock.patch.dict(lamps.LAMPS, variation=0):
            highway, road, bridge = lamps.street_lights(
                place, roads, light, place.px / 2
            )
            place.built.fill(4000)
            busy = tuple(lamps.street_lights(place, roads, light, place.px / 2))
        for group in (highway, bridge, busy[0], busy[2]):
            np.testing.assert_allclose(group[2], road[2][0], rtol=1e-6)
            np.testing.assert_array_equal(group[4], 0)
        self.assertGreater(busy[1][2].mean(), road[2].mean())

    def test_shop_color_changes_only_bright_streets_with_shops(self):
        place = lamps.Surroundings((454, 201), {}, scene.statistics())
        span = scene.geometry()["motorway/bridge"]
        roads = {"primary": span, "primary/bridge": span}

        def draw(level):
            light = np.full_like(place.built, level)
            return tuple(lamps.street_lights(place, roads, light, place.px / 2))

        bright, bridge = draw(60)
        dim, _ = draw(10)
        with mock.patch.dict(lamps.COLOR, shop_warm=0):
            old_bright, old_bridge = draw(60)
            old_dim, _ = draw(10)
        np.testing.assert_array_equal(bridge[3], old_bridge[3])
        np.testing.assert_array_equal(dim[3], old_dim[3])
        np.testing.assert_array_equal(bright[2], old_bright[2])
        np.testing.assert_array_equal(bright[4], old_bright[4])
        self.assertGreater(bright[3][:, 0].mean(), old_bright[3][:, 0].mean())

    def test_shop_transfer_conserves_color_and_dawn_loss(self):
        rows = np.array([[3, 3, 2, 4, 1, share] for share in (0, 0.75)], "f")
        original = rows.copy()
        receivers = np.ones((9, 9), "f")
        fronts = lamps.split_shop_light(
            rows, np.array([0.75, 0.75]), receivers, np.random.default_rng(1)
        )
        self.assertEqual(len(fronts), 2)
        share = 0.75 * lamps.LAMPS["shop_building_share"]
        np.testing.assert_allclose(fronts[:, 2:5], original[:, 2:5] * share)
        distance = np.abs(np.floor(fronts[:, :2]) - rows[:, :2]).sum(axis=1)
        np.testing.assert_array_equal(distance, 1)
        np.testing.assert_allclose(rows[:, 2:5] + fronts[:, 2:5], original[:, 2:5])

        def lost(a):
            return a[:, 2:5] * a[:, 5, None]

        np.testing.assert_allclose(lost(rows) + lost(fronts), lost(original))
        np.testing.assert_array_equal(fronts[:, 5], [0, 1])

    def test_unavailable_frontage_keeps_shop_light_on_the_street(self):
        place = lamps.Surroundings((454, 201), scene.geometry(), scene.statistics())
        light = np.ones_like(place.built)
        light[:16] = 0
        place.built[-16:] = 0
        mask = lamps.shop_receivers(place, scene.geometry(), light)
        inside = mask[1:-1, 1:-1]
        self.assertGreater(inside.sum(), 0)
        for key in ("green", "water"):
            self.assertFalse(inside[place.fine[key]].any())
        self.assertFalse(inside[:32].any() or inside[-32:].any())
        self.assertFalse(inside[lamps.lines(scene.geometry(), ["primary"], SIDE)].any())
        rows = np.array([[0, 0, 1, 1, 1, 0.5]], "f")
        original = rows.copy()
        moved = lamps.split_shop_light(rows, rows[:, 5], mask, np.random.default_rng(3))
        self.assertEqual(len(moved), 0)
        np.testing.assert_array_equal(rows, original)

    def test_height_makes_a_center_white(self):
        cell, place = (454, 201), scene.statistics()
        low = lamps.Surroundings(cell, {}, place)
        high = lamps.Surroundings(cell, {}, place | {"volume": place["built"] * 60})
        shares = [np.clip(p.warm, 0, 1).mean() for p in (low, high)]
        self.assertGreater(shares[0], shares[1] + 0.15)
        cool = (1 - np.clip(high.warm, 0, 1)) * np.clip(high.cool, 0, 1)
        self.assertGreater((1 - np.clip(high.warm, 0, 1) - cool).mean(), 0.5)

    @np.errstate(over="raise")
    def test_even_ground_has_no_specks(self):
        side = 1024
        flat = {
            "built": np.full((side, side), 4000, "f"),
            "volume": np.full((side, side), 28_000, "f"),
            "nonresidential": np.zeros((side, side), "f"),
        }
        lights = self.lights(
            (454, 201),
            scene.streets("residential", 1 / 1024, True),
            flat,
            np.full((OBS, OBS), 20, "f"),
        )
        x, y = (lights[:, :2] / 2).astype(int).clip(0, side - 1).T
        total = np.bincount(y * side + x, lights[:, 2:5] @ render.WEIGHTS, side**2)
        inner = total.reshape(side, side)[100:300, 100:300]
        self.assertLess(inner.std() / inner.mean(), 0.35)
        self.assertGreater(inner.min(), 0.2 * inner.mean())

    def test_evening_light_away_from_stations_needs_height_and_stays_bounded(self):
        stats, light = scene.statistics(), np.full((OBS, OBS), 40, "f")
        place = lamps.Surroundings((454, 201), {}, stats)
        self.assertFalse(lamps.evening_light(place, light).any())
        towers = stats | {"volume": stats["built"] * 40}
        extra = lamps.evening_light(lamps.Surroundings((454, 201), {}, towers), light)
        self.assertGreater(extra.mean(), 5)
        self.assertLessEqual(extra.max(), 20)

    def test_station_supports_low_shops_only_on_built_land(self):
        stats = scene.statistics()
        stats["volume"] = stats["built"] * 5
        point = [0.5, 0.5]
        geometry = {"station": (np.array([point, point]),)}
        place = lamps.Surroundings((454, 201), geometry, stats)
        light = np.full((OBS, OBS), 40, "f")
        self.assertAlmostEqual(float(place.station.max()), 1, places=3)
        extra = lamps.evening_light(place, light)
        self.assertGreater(extra.max(), 0)
        self.assertLessEqual(extra.max(), 20)
        self.assertEqual(extra[0, 0], 0)
        place.built.fill(0)
        self.assertFalse(lamps.evening_light(place, light).any())
        self.assertFalse(lamps.shop_density(place).any())

    def test_isolated_peaks_get_lights(self):
        light = np.zeros((OBS, OBS), "f")
        light[60, 80] = 50
        light[100, 120] = 4
        light[0, 20] = 50  # The neighbor may hold the real peak.
        empty = {
            k: np.zeros((1024, 1024), "f")
            for k in ("built", "volume", "nonresidential")
        }
        lights = self.lights((454, 201), {}, empty, light)
        self.assertEqual(len(lights), lamps.LAMPS["isolated"]["lamps"])
        x, y = lights[:, :2].mean(axis=0) * OBS / SIDE
        self.assertLess(np.hypot(x - 80.5, y - 60.5), 1)

    def test_flat_isolated_patch_supplies_one_site(self):
        light = np.zeros((OBS, OBS), "f")
        light[60:63, 80:83] = 50
        lights = np.empty((0, lamps.COLUMNS), "f")
        x, y, power = lamps.isolated_sites(lights, light, 31)
        np.testing.assert_array_equal(power, [50])
        self.assertEqual(len(x), len(y))

    def test_water_peak_does_not_create_lamps_or_remove_a_bridge(self):
        cell = (454, 201)
        light = np.full((OBS, OBS), 8, "f")
        light[60, 80] = 50
        empty = {k: np.zeros_like(v) for k, v in scene.statistics().items()}
        water = {"water": scene.polygon(0, 0, 1, 1)}
        self.assertEqual(len(self.lights(cell, water, empty, light)), 0)
        water["motorway/bridge"] = scene.geometry()["motorway/bridge"]
        bridge = self.lights(cell, water, empty, light)
        self.assertGreater(len(bridge), 0)
        light[60, 80] = 8
        np.testing.assert_array_equal(bridge, self.lights(cell, water, empty, light))

    def test_isolated_lamps_respect_the_peak_and_rounded_position(self):
        # The first peak is on water but scatters onto land. The second is on
        # land and one of its lamps rounds into the first water pixel.
        place = mock.Mock()
        place.fine = {"water": np.zeros((12, 12), bool)}
        place.colors.side_effect = lambda x, y, rng, warm: rng.random((len(x), 3))
        sites = (np.array([6.5, 5.5]), np.array([4.0, 8.0]), np.array([20.0, 30.0]))

        def draw():
            rng = mock.Mock(wraps=np.random.default_rng(42))
            rng.normal.side_effect = [np.array([-1, -1, 0.499, -1]), np.zeros(4)]
            return lamps.site_lights(place, sites, rng, 30)[:4]

        with (
            mock.patch.object(lamps, "SIDE", 12),
            mock.patch.dict(lamps.LAMPS["isolated"], lamps=2),
        ):
            before = draw()
            place.fine["water"][:, 6:] = True
            after = draw()
        for original, kept in zip(before, after, strict=True):
            np.testing.assert_array_equal(kept, original[-1:])

    def test_mapped_parks_reduce_light(self):
        parks = lamps.Surroundings((454, 201), scene.geometry(), scene.statistics())
        self.assertAlmostEqual(float(parks.open[770, 770]), 0.1, places=5)


if __name__ == "__main__":
    unittest.main()
