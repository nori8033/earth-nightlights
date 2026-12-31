"""Average finished tiles to a lower zoom without reading their neighbors."""

import numpy as np
from PIL import Image

from .render import from_images, reduce_light, to_images
from .settings import SIDE, TILE


def reduce_images(image, mask, factor):
    """Average the light of an image and its dawn mask."""
    if factor == 1:
        return image, mask
    if image.width <= SIDE and image.height <= SIDE:
        return to_images(*reduce_light(*from_images(image, mask), factor))

    # Keep float arrays within one rendering cell. Every zoom factor divides SIDE,
    # so no averaging footprint straddles a block boundary.
    size = image.width // factor, image.height // factor
    result = Image.new("RGB", size), Image.new("L", size)
    for y in range(0, image.height, SIDE):
        for x in range(0, image.width, SIDE):
            box = x, y, min(x + SIDE, image.width), min(y + SIDE, image.height)
            pair = reduce_images(image.crop(box), mask.crop(box), factor)
            for target, part in zip(result, pair, strict=True):
                target.paste(part, (x // factor, y // factor))
    return result


def reduce_tile(read, x, y, factor):
    """Combine the tiles below one parent. An absent tile holds no light.

    Each read returns an (RGB, L) pair, None for darkness, or raises for missing
    data. Four levels need no more memory than one row of tiles.
    """
    size = TILE // factor
    light, off = np.zeros((TILE, TILE, 3), "f"), np.zeros((TILE, TILE), "f")
    for j in range(factor):
        for i in range(factor):
            pair = read(x * factor + i, y * factor + j)
            if pair is None:
                continue
            box = np.s_[j * size : (j + 1) * size, i * size : (i + 1) * size]
            light[box], off[box] = reduce_light(*from_images(*pair), factor)
    return to_images(light, off) if light.any() else None
