"""Compare synthetic renderer output with a decoded reference image."""

from pathlib import Path

import numpy as np
from PIL import Image


def assert_matches(image, filename, *, max_delta, max_changed_fraction):
    path = Path(__file__).with_name("fixtures") / filename
    with Image.open(path) as reference:
        if (image.mode, image.size) != (reference.mode, reference.size):
            raise AssertionError(f"Unexpected {image.mode} image at {image.size}")
        delta = np.abs(np.asarray(image, dtype=np.int16) - np.asarray(reference))
    by_pixel = delta.max(axis=2) if delta.ndim == 3 else delta
    changed = np.count_nonzero(by_pixel) / by_pixel.size
    maximum = int(by_pixel.max())
    if maximum > max_delta or changed > max_changed_fraction:
        raise AssertionError(
            f"{filename}: {changed:.6%} of pixels changed; "
            f"maximum channel error {maximum}"
        )
