"""Load the source catalogue and shared parameters from the packaged TOML files."""

import tomllib
from pathlib import Path


def _load(name):
    return tomllib.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))


SOURCES = _load("sources.toml")
PARAMETERS = _load("parameters.toml")

WORLD_CELLS = 1 << 9  # Width of the XYZ grid at the preparation zoom.
SIDE, CELL, OBS, TILE = (
    PARAMETERS["grid"][key] for key in ("side", "cell", "observation", "tile")
)
RENDER_ZOOM = PARAMETERS["grid"]["render_zoom"]
BACKGROUND = PARAMETERS["color"]["background"]
LUMA = PARAMETERS["color"]["luma_weights"]
UNLIT = PARAMETERS["color"]["unlit_luma"]
