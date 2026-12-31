# Check the regional audit with small deterministic, offline scenes.
# Inject missing samples, lost roads, coastal light and a broken edge.
# Verify that false positives remain separate from unobserved blocks.

import unittest

import numpy as np
from earth_nightlights.audit import inspect_blocks, visual_edges
from earth_nightlights.render import boundary_hashes
from PIL import Image


class AuditTests(unittest.TestCase):
    def test_streamed_dawn_seam_wraps(self):
        patch = Image.new("L", (288, 288))
        left = boundary_hashes(patch, (511, 1), 256, 16)
        key = "x/0/1"
        self.assertEqual(left[key], boundary_hashes(patch, (0, 1), 256, 16)[key])
        patch.putpixel((15, 125), 1)
        self.assertNotEqual(left[key], boundary_hashes(patch, (0, 1), 256, 16)[key])

    def test_discontinuity(self):
        rgb = np.full((256, 512, 3), 30, np.uint8)
        self.assertEqual(list(visual_edges(rgb, (0, 0), 11)), [])
        rgb[:, 256:] += 15
        self.assertEqual(next(visual_edges(rgb, (0, 0), 11))["xy"], [256, 0])

    def test_coastal_blocks(self):
        # Ocean, bridge, inhabited island, empty land, missing observation.
        water = np.zeros((16, 80), bool)
        water[:, :32] = True
        bridge = np.zeros_like(water)
        bridge[:, 16:32] = True
        built = np.zeros_like(water)
        built[:, 32:48] = True
        rgb = np.zeros((16, 80, 3), np.uint8)

        def run():
            return inspect_blocks(
                rgb,
                water,
                bridge,
                bridge,
                built,
                np.array([[0, 10, 10, 0, np.nan]]),
                0,
                0,
                12,
            )

        rgb[:, 16:48] = 60
        rgb[:, 64:] = 60
        good = run()
        self.assertEqual(sum(v["count"] for v in good.values()), 1)
        self.assertEqual(good["unverified"]["count"], 1)
        rgb[:, :64] = 60 - rgb[:, :64]
        bad = run()
        for i, key in enumerate(
            (
                "open_water",
                "dark_bridge",
                "missing_settlement",
                "unsupported_land",
                "unverified",
            )
        ):
            self.assertEqual(bad[key]["examples_xy"], [[16 * i, 0]])
