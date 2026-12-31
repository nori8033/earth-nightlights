"""Average finished tiles to a lower zoom without reading their neighbors."""

import numpy as np
from PIL import Image

from .render import from_images, linear_light, reduce_light, reduce_linear, to_images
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


def reduce_tiles(read, x, y, factors, root_factor):
    """Yield direct reductions below one parent, root_factor source tiles per side.

    Visit the quadtree depth first. Only one destination per requested level
    is live. An absent source contributes zero to every ancestor.
    """
    active = {}

    def visit(i, j, factor):
        if factor == 1:
            pair = read(i, j)
            if pair is None:
                return
            samples = linear_light(*from_images(*pair))
            for scale in factors:
                # A sparse parent often has many empty subtrees.
                if scale not in active:
                    active[scale] = (
                        np.zeros((TILE, TILE, 3), "f"),
                        np.zeros((TILE, TILE), "f"),
                    )
                light, off = active[scale]
                size = TILE // scale
                u, v = i % scale * size, j % scale * size
                box = np.s_[v : v + size, u : u + size]
                light[box], off[box] = reduce_linear(*samples, scale)
            return

        for dy in (0, 1):
            for dx in (0, 1):
                yield from visit(2 * i + dx, 2 * j + dy, factor // 2)
        if factor in active:
            light, off = active.pop(factor)
            if light.any():
                yield factor, i, j, to_images(light, off)

    yield from visit(x, y, root_factor)


def reduce_tile(read, x, y, factor):
    """Combine the source tiles of one parent."""
    if factor == 1:
        return read(x, y)
    for _, _, _, pair in reduce_tiles(read, x, y, (factor,), factor):
        return pair
    return None
