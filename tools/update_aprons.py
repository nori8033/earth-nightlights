"""Build the bundled apron archive from a dated Overpass response.

Needs Shapely. Keep full outlines at search-window edges. Store signed global
coordinates so neighbors see exactly the same vertices.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import shapely as sh
from earth_nightlights.checksums import file_sha256
from earth_nightlights.selection import MAX_LATITUDE
from earth_nightlights.settings import SOURCES

CONFIG = SOURCES["aprons"]


def shape(element):
    """Join split relation members and remove holes without closing open ways."""

    def xy(way):
        return [(p["lon"], p["lat"]) for p in way["geometry"]]

    if element["tags"].get("area") == "no":
        return
    if element["type"] == "way":
        points = xy(element)
        if len(points) >= 4 and points[0] == points[-1]:
            return sh.make_valid(sh.Polygon(points))
    elif element["tags"].get("type") == "multipolygon":
        lines = [sh.LineString(xy(m)) for m in element["members"] if m["type"] == "way"]
        return sh.build_area(sh.MultiLineString(lines))


def encode(polygons):
    """Dissolve overlaps, orient holes opposite shells and drop repeated endpoints."""
    area = sh.orient_polygons(sh.union_all(polygons), exterior_cw=True)
    rings = [
        r
        for p in sh.get_parts(area)
        if p.geom_type == "Polygon"
        for r in (p.exterior, *p.interiors)
    ]
    lon, lat = np.vstack([np.asarray(r.coords)[:-1] for r in rings]).T
    x = (lon + 180) * 512 / 360
    y = 256 * (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi)
    points = np.rint(np.column_stack((x, y)) * CONFIG["units_per_cell"]).astype(
        np.int64
    )
    return points, [len(r.coords) - 1 for r in rings]


def large_airports(index):
    with index.open(encoding="utf-8") as f:
        return {
            row["ident"]: (float(row["longitude_deg"]), float(row["latitude_deg"]))
            for row in csv.DictReader(f)
            if row["type"] == "large_airport"
            and abs(float(row["latitude_deg"])) < MAX_LATITUDE
        }


def build(source, index, output):
    data = json.loads(source.read_bytes())
    if "remark" in data or not data["elements"]:
        raise ValueError("Incomplete Overpass response")
    elements = data["elements"]
    tree = sh.STRtree(
        [
            sh.box(b["minlon"], b["minlat"], b["maxlon"], b["maxlat"])
            for b in (e["bounds"] for e in elements)
        ]
    )
    airports = large_airports(index)
    cells = defaultdict(list)
    missing = []
    counts = {}
    dy = CONFIG["half_width_km"] / 111.195
    with ZipFile(output, "x") as archive:

        def write(name, value):
            archive.writestr(
                ZipInfo(name),
                json.dumps(value, sort_keys=True, separators=(",", ":")),
                compress_type=ZIP_DEFLATED,
                compresslevel=9,
            )

        for ident, (lon, lat) in sorted(airports.items()):
            dx = dy / math.cos(math.radians(lat))
            window = sh.box(lon - dx, lat - dy, lon + dx, lat + dy)
            selected = []
            for i in sorted(tree.query(window)):
                geom = shape(elements[i])
                if geom is not None and geom.area and window.intersects(geom):
                    selected.extend(
                        p for p in sh.get_parts(geom) if p.geom_type == "Polygon"
                    )
            if not selected:
                missing.append(ident)
                continue
            points, sizes = encode(selected)
            write(ident + ".json", [points.tolist(), sizes])
            counts[ident] = len(selected)
            low = points.min(axis=0)
            high = points.max(axis=0)
            x0, y0 = low // CONFIG["units_per_cell"]
            x1, y1 = high // CONFIG["units_per_cell"]
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    cells[f"{x}-{y}"].append([ident, low.tolist(), high.tolist()])
        write(
            "manifest.json",
            dict(
                **CONFIG,
                attribution="© OpenStreetMap contributors, ODbL 1.0. Extracted and dissolved by Earth Nightlights.",
                grid="Web Mercator XYZ Z9 units, integer vertices and ring lengths, implicit closure",
                airports_date=SOURCES["airports"]["date"],
                index_sha256=file_sha256(index),
                response_sha256=file_sha256(source),
                missing=missing,
                polygon_counts=counts,
                cells=cells,
            ),
        )
    print(f"{len(counts)} airports with aprons, {len(missing)} without")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("response", type=Path)
    parser.add_argument("airports", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.response, args.airports, args.output)
