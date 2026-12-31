"""Average tiles of finished levels without reading neighbors."""

import unittest

import numpy as np
from earth_nightlights.pyramid import reduce_images, reduce_tile, reduce_tiles
from earth_nightlights.settings import BACKGROUND
from PIL import Image

MASK = Image.new("L", (256, 256))


class PyramidTest(unittest.TestCase):
    def test_tiles_match_the_whole_image(self):
        rng = np.random.default_rng(13)
        source = Image.fromarray(rng.integers(20, 256, (1024, 1024, 3), "uint8"))
        dawn = Image.fromarray(rng.integers(0, 256, (1024, 1024), "uint8"))
        whole = reduce_images(source, dawn, 4)

        def read(x, y):
            box = x * 256 - 1024, y * 256 - 2048, x * 256 - 768, y * 256 - 1792
            return source.crop(box), dawn.crop(box)

        for tile, expected in zip(reduce_tile(read, 1, 2, 4), whole, strict=True):
            np.testing.assert_array_equal(tile, expected)

    def test_direct_levels_share_reads_and_match_separate_reductions(self):
        rng = np.random.default_rng(42)
        tile = tuple(
            Image.fromarray(rng.integers(0, 256, shape, "uint8"))
            for shape in ((256, 256, 3), (256, 256))
        )

        def source(x, y):
            return tile if (x + y) % 5 == 0 else None

        for factors in ((2, 4, 8, 16), (2, 8)):
            seen = set()

            def read(x, y):
                self.assertNotIn((x, y), seen)
                seen.add((x, y))
                return source(x, y)

            got = list(reduce_tiles(read, 1, 2, factors, 16))
            self.assertEqual(len(seen), 256)
            self.assertEqual({f for f, *_ in got}, set(factors))
            for f, x, y, pair in got:
                expected = reduce_tile(source, x, y, f)
                for image, ref in zip(pair, expected, strict=True):
                    np.testing.assert_array_equal(image, ref)

    def test_constant_light_keeps_its_color(self):
        tile = Image.new("RGB", (256, 256), (130, 129, 114))
        for factor in (2, 4, 8):
            reduced, _ = reduce_tile(lambda x, y: (tile, MASK), 0, 0, factor)
            self.assertEqual(reduced.tobytes(), tile.tobytes())

    def test_points_keep_their_light_instead_of_fading(self):
        pixels = np.full((256, 256, 3), BACKGROUND, "uint8")
        pixels[::4, ::4] = 255
        tile = Image.fromarray(pixels)
        reduced, _ = reduce_tile(lambda x, y: (tile, MASK), 0, 0, 4)
        self.assertGreater(np.asarray(reduced).mean(), 60)

    def test_absent_tiles_are_dark_and_errors_pass_through(self):
        tile = Image.new("RGB", (256, 256), "white"), MASK
        image, _ = reduce_tile(lambda x, y: tile if x % 2 else None, 0, 1, 2)
        pixels = np.asarray(image)
        self.assertTrue((pixels[:, :128] == BACKGROUND).all())
        self.assertTrue((pixels[:, 128:] == 255).all())
        self.assertIsNone(reduce_tile(lambda x, y: None, 0, 0, 2))

        def missing(x, y):
            raise KeyError("unfinished")

        with self.assertRaisesRegex(KeyError, "unfinished"):
            reduce_tile(missing, 0, 0, 2)

    def test_dawn_follows_the_light(self):
        levels = np.tile(np.array([180, 60], "uint8"), (256, 128))
        tile = Image.fromarray(levels).convert("RGB")
        mask = Image.fromarray(np.where(levels == 180, 200, 0).astype("uint8"))
        _, share = reduce_tile(lambda x, y: (tile, mask), 0, 0, 2)
        low, high = share.getextrema()
        self.assertEqual(low, high)
        self.assertTrue(175 < low < 200)


if __name__ == "__main__":
    unittest.main()
