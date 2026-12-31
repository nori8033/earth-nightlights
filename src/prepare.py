"""Prepare lights and radiance samples for one Z9 cell."""

import json

import numpy as np

from . import aprons, tiles
from .checksums import file_sha256
from .geography import building_statistic
from .lamps import COLUMNS, Surroundings, evening_light, place_lights
from .night_lights import night_light
from .settings import CELL, SOURCES
from .transfer import save

STATISTICS = tuple(SOURCES["ghsl"]["url"])


def prepare_cell(asset, cell, reference):
    """Return the lights of one Z9 cell."""
    x, y = cell
    if not reference.any():
        return {"lights": np.zeros((0, COLUMNS), "f"), "evening": reference}
    candidates = aprons.candidates(cell)
    geometry = tiles.cell_geometry(asset, x, y, airport=bool(candidates))
    if candidates:
        aprons.supplement(cell, geometry, candidates)
    statistics = {
        name: building_statistic(asset, name, (x, y, 1, 1)) for name in STATISTICS
    }
    place = Surroundings(cell, geometry, statistics)
    return {
        "lights": place_lights(place, geometry, reference),
        "evening": evening_light(place, reference),
    }


def feature_masks(geometry, built):
    """Rasterize just the features needed for a regional audit."""
    roads = {key for key in geometry if key.split("/")[0] in tiles.ROADS}
    bridges = {key for key in roads if key.endswith("/bridge")}
    return {
        "water": tiles.mask(geometry, "water", CELL),
        "road": tiles.lines(geometry, roads, CELL),
        "bridge": tiles.lines(geometry, bridges, CELL),
        "built": built > 0,
    }


def prepare(output, cell, asset, *, checkpoint=False):
    """Publish the checkpoint only after all arrays for this cell are durable."""
    prefix = f"{cell[0]}-{cell[1]}"
    marker = output / "region.json"
    if checkpoint and marker.is_file():
        record = json.loads(marker.read_text())
        for name, digest in record["arrays"].items():
            if file_sha256(output / f"{prefix}-{name}.npy") != digest:
                raise ValueError(f"Changed prepared cell {prefix}")
        return

    light = night_light(asset, (*cell, 1, 1))
    samples = light["reference"]
    output.mkdir(parents=True, exist_ok=checkpoint)
    layers = prepare_cell(asset, cell, samples)
    record = {"unobserved": light["unobserved"]}
    for name, values in (layers | {"reference": samples}).items():
        path = output / f"{prefix}-{name}.npy"
        np.save(path, values)
        if checkpoint:
            record.setdefault("arrays", {})[name] = file_sha256(path)
    save(marker, record)
