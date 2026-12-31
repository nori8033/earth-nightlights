"""Read prepared zoom 9 cells and their neighbors across the date line."""

import json
from pathlib import Path

import numpy as np

from .settings import OBS, SIDE, WORLD_CELLS

OFFSETS = [(i, j) for j in (-1, 0, 1) for i in (-1, 0, 1)]


def ring(cell):
    """Return a cell and the neighbors that supply its margins."""
    x, y = cell
    return [
        ((x + i) % WORLD_CELLS, y + j) for i, j in OFFSETS if 0 <= y + j < WORLD_CELLS
    ]


class Region:
    def __init__(self, folder: Path):
        self.folder = folder
        metadata = json.loads((folder / "region.json").read_text())
        self.unobserved = {tuple(p) for p in metadata["unobserved"]}

    def load(self, cell, name):
        x, y = cell
        return np.load(
            self.folder.parent / f"{x}-{y}" / f"{x}-{y}-{name}.npy", mmap_mode="r"
        )

    def lights_around(self, cell, pad):
        """Collect lights within a margin, relative to the corner of the patch."""
        found = []
        size = SIDE + 2 * pad
        for i, j in OFFSETS:
            lights = self.load(((cell[0] + i) % WORLD_CELLS, cell[1] + j), "lights")
            x = pad + i * SIDE + lights[:, 0]
            y = pad + j * SIDE + lights[:, 1]
            inside = (x >= 0) & (x < size) & (y >= 0) & (y < size)
            lights = np.array(lights[inside])
            lights[:, 0], lights[:, 1] = x[inside], y[inside]
            found.append(lights)
        return np.concatenate(found)

    def samples_around(self, cell, name):
        """Join one layer of samples of three by three cells."""
        result = np.empty((3 * OBS, 3 * OBS), "f")
        for i, j in OFFSETS:
            part = self.load(((cell[0] + i) % WORLD_CELLS, cell[1] + j), name)
            top, left = (j + 1) * OBS, (i + 1) * OBS
            result[top : top + OBS, left : left + OBS] = part
        return result
