"""Build a small synthetic region of prepared cells for renderer tests."""

import json

import numpy as np
from earth_nightlights.lamps import Surroundings, evening_light, place_lights
from earth_nightlights.regions import Region
from earth_nightlights.settings import CELL, OBS, SIDE, WORLD_CELLS

TILES = [(i / 8, j / 8) for i in range(8) for j in range(8)]


def streets(kind, spacing, horizontal):
    """Draw parallel lines through every tile, in cell fractions."""
    points, sizes, corners = [], [], []
    for left, top in TILES:
        for offset in np.arange(spacing / 2, 1 / 8, spacing):
            line = np.array([[0, offset], [1 / 8, offset]])
            points.append((line if horizontal else line[:, ::-1]) + (left, top))
            sizes.append(2)
            corners.append((left, top))
    return {kind: (np.concatenate(points), np.array(sizes), np.array(corners))}


def polygon(*box):
    left, top, right, bottom = box
    points = np.array([(left, top), (right, top), (right, bottom), (left, bottom)])
    return points, np.array([4]), np.zeros((1, 2))


def geometry():
    """A grid of streets, a river with one bridge and a park."""
    y = 0.4375
    bridge = np.array([[0.5, y - 0.02], [0.5, y + 0.02]])
    return {
        **streets("primary", 1 / 16, True),
        **streets("residential", 1 / 64, False),
        "water": polygon(0, y - 0.015, 1, y + 0.015),
        "green": polygon(0.7, 0.7, 0.8, 0.8),
        "motorway/bridge": (bridge, np.array([2]), np.array([[0.5, 0.375]])),
    }


def reference(cell):
    """Vary radiance smoothly over cells, with a bright center in each."""
    v, u = (np.mgrid[:OBS, :OBS] + 0.5) / OBS
    level = 12 + 6 * np.sin(3 * (cell[0] + u)) * np.cos(2 * (cell[1] + v))
    peak = 60 * np.exp(-((u - 0.3) ** 2 + (v - 0.3) ** 2) / 0.01)
    return (level + peak).astype("f")


def statistics():
    v, u = np.mgrid[:CELL, :CELL]
    built = 2000 + 1500 * np.sin(u / 40) * np.cos(v / 30)
    return {
        "built": built.astype("f"),
        "volume": (built * 12).astype("f"),
        "nonresidential": (built * 0.2).astype("f"),
    }


def prepare(folder, extent, dark=()):
    folder.mkdir(exist_ok=True)
    x, y, w, h = extent
    record = {"extent": extent, "unobserved": []}
    for cell in [((x + i) % 512, y + j) for i in range(w) for j in range(h)]:
        light = reference(cell) * (cell not in dark)
        shapes = geometry()
        place = Surroundings(cell, shapes, statistics())
        layers = {
            "lights": place_lights(place, shapes, light),
            "reference": light,
            "evening": evening_light(place, light),
        }
        for name, values in layers.items():
            np.save(folder / f"{cell[0]}-{cell[1]}-{name}.npy", values)
    (folder / "region.json").write_text(json.dumps(record))
    return folder


class Scene(Region):
    """Mirror the edges of small synthetic fixtures for filter padding."""

    def __init__(self, folder):
        super().__init__(folder)
        self.extent = json.loads((folder / "region.json").read_text())["extent"]

    def load(self, cell, name):
        x, y, w, h = self.extent
        col = (cell[0] - x) % WORLD_CELLS
        flip_x = col >= w
        flip_y = not y <= cell[1] < y + h
        if flip_x:
            col = 0 if col == WORLD_CELLS - 1 else w - 1
        i, j = (x + col) % WORLD_CELLS, min(max(cell[1], y), y + h - 1)
        data = np.load(self.folder / f"{i}-{j}-{name}.npy", mmap_mode="r")
        if name != "lights":
            return data[:: -1 if flip_y else 1, :: -1 if flip_x else 1]
        if flip_x or flip_y:
            data = data.copy()
            for axis, flip in enumerate((flip_x, flip_y)):
                if flip:
                    data[:, axis] = SIDE - data[:, axis]
        return data
