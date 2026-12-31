"""Flag lighting anomalies in global XYZ coordinates."""

import json

import cv2
import numpy as np

from . import atlas, tiles
from .geography import building_statistic
from .night_lights import night_light
from .prepare import feature_masks
from .selection import cell_side
from .settings import LUMA, TILE


def inspect_blocks(rgb, water, bridge, road, built, radiance, x, y, zoom):
    """Screen 128 by 128 blocks per z9 cell. Flags need geographic review."""
    side = 1 << (zoom - 9 + 1)
    height, width = rgb.shape[:2]
    shape = (width // side, height // side)

    def mean(a):
        return cv2.resize(a.astype("f"), shape, interpolation=cv2.INTER_AREA)

    luma = mean(np.asarray(rgb) @ np.array(LUMA, "f"))
    wet = mean(water & ~bridge)
    crossing = mean(bridge) > 0
    infrastructure = (mean(road) > 0) | (mean(built) > 0)
    valid = mean(np.isfinite(radiance)) > 0.9999
    bright = mean(radiance) > 4
    lit = luma > 8
    flags = {
        "open_water": (wet > 0.99) & ~crossing & lit,
        "unsupported_land": (wet < 0.4) & ~infrastructure & ~crossing & ~bright & lit,
        "missing_settlement": (wet < 0.4) & infrastructure & bright & ~lit & ~crossing,
        "dark_bridge": crossing & bright & ~lit,
    }

    def summarize(mask):
        rows, cols = np.nonzero(mask)
        return {
            "count": len(rows),
            "examples_xy": [
                [int((x + i * side) % (TILE << zoom)), int(y + j * side)]
                for j, i in zip(rows[:10], cols[:10], strict=True)
            ],
        }

    return {
        "unverified": summarize(~valid),
        **{k: summarize(v & valid) for k, v in flags.items()},
    }


def visual_edges(image, origin, zoom):
    """Screen 64-pixel segments at stored tile edges against nearby lines."""
    rgb = np.asarray(image)
    for axis, view in enumerate((rgb, rgb.swapaxes(0, 1))):
        for edge in range(TILE, view.shape[1], TILE):
            band = view[:, edge - 9 : edge + 9].astype("f")
            y = band @ np.array(LUMA, "f")
            dy = np.diff(y, axis=1)
            dc = np.abs(np.diff(band[:, :, (0, 2)] - y[:, :, None], axis=1)).max(axis=2)
            for start in range(0, len(view) - 63, 32):
                rows = slice(start, start + 64)

                def unusual(values, minimum):
                    line = values.mean(axis=0)
                    neighbors = np.r_[line[:7], line[10:]]
                    median = np.median(neighbors)
                    deviation = max(1, 1.4826 * np.median(abs(neighbors - median)))
                    return line[8] - median > max(minimum, 4 * deviation)

                jump = dy[rows, 8]
                signed = (
                    abs(jump.mean()) > 5
                    and max((jump > 0).mean(), (jump < 0).mean()) >= 0.75
                )
                if signed or unusual(abs(dy[rows]), 3) or unusual(dc[rows], 4):
                    u, v = (start, edge) if axis else (edge, start)
                    yield {
                        "axis": "y" if axis else "x",
                        "xy": [(origin[0] + u) % (TILE << zoom), origin[1] + v],
                    }


def chunk_edges(image, origin, zoom, left, top):
    """Keep each crossing segment in the chunk containing its last pixel."""
    if all(a == b for a, b in image.getextrema()):
        return
    for edge in visual_edges(image, origin, zoom):
        # Count a segment only where its last pixel belongs.
        a, b = edge["xy"]
        if edge["axis"] == "x":
            b += 63
        else:
            a += 63
        if a >= left * TILE and b >= top * TILE:
            yield edge


def cell_report(asset, cell, image, origin, zoom, lit, coverage):
    col, row = cell
    side = cell_side(zoom)
    entry = {"z9": cell, "checks": []}
    if cell not in lit:
        _, north, _, south = coverage
        entry["unobserved" if row + 1 <= north or row >= south else "unlit"] = True
        return entry
    extent = (*cell, 1, 1)
    reference = night_light(asset, extent)
    if reference["unobserved"]:
        entry["unobserved"] = True
        return entry
    geometry = tiles.cell_geometry(asset, *cell)
    built = building_statistic(asset, "built", extent)
    a, b = col * side - origin[0], row * side - origin[1]
    entry["checks"] = inspect_blocks(
        np.asarray(image.crop((a, b, a + side, b + side))),
        **feature_masks(geometry, built),
        radiance=reference["reference"],
        x=col * side,
        y=row * side,
        zoom=zoom,
    )
    return entry


def save_region(folder, reader, window, asset):
    """Inspect completed output in bounded chunks, independent of render workers."""
    x, y, w, h = window
    zoom = reader.zoom
    side = cell_side(zoom)
    lit = atlas.planned(reader.db)
    cells = []
    review = []
    # Read one Z9 cell (four at Z8), with the preceding tile for seam checks.
    step = max(1, TILE // side)
    active = {(i // step * step, j // step * step) for i, j in lit}
    for j in range(y, y + h, step):
        for i in range(x, x + w, step):
            left, top = i * side // TILE, j * side // TILE
            right, bottom = (i + step) * side // TILE, (j + step) * side // TILE
            u = left - int(i > x)
            v = top - int(j > y)
            origin = u * TILE, v * TILE
            image = None
            if any((a, b) in active for a in (i - step, i) for b in (j - step, j)):
                image, _ = reader.images((u, v, right, bottom))
                review.extend(chunk_edges(image, origin, zoom, left, top))
            for row in range(j, j + step):
                for col in range(i, i + step):
                    cell = col, row
                    cells.append(
                        cell_report(
                            asset,
                            cell,
                            image,
                            origin,
                            zoom,
                            lit,
                            reader.config["coverage_z9"],
                        )
                    )
    report = {
        "zoom": zoom,
        "window": window,
        "cells": cells,
        "edge_review": review,
        "boundaries": dict(
            reader.db.execute("SELECT edge,digest FROM edges ORDER BY edge")
        ),
    }
    (folder / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
