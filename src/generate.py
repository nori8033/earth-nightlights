"""Build paired night and dawn outputs from one request, or merge finished regions."""

import argparse
import json
import logging
import sys
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory

from . import merge, stream, tiles
from .bundle import bundle, bundle_region
from .inputs import build_record, load_inputs
from .ranges import discard
from .selection import add_selection, select, zoom_range
from .settings import PARAMETERS, WORLD_CELLS
from .transfer import SourceCache, lock, save

log = logging.getLogger(__name__)


def add_viirs(parser):
    parser.add_argument(
        "--viirs",
        metavar="FILE_OR_URL",
        help="VIIRS raster file or URL (download the entire file)",
    )


def add_build(parser):
    """Add the options that every build shares."""
    parser.add_argument(
        "-o", "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument(
        "-w", "--workers", type=int, default=1, help="Parallel workers (default 1)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue the interrupted build of the same output directory",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show progress. Regional builds also save diagnostics",
    )


def check_build(parser, args):
    """Locate the work directory. Return the saved request of an interrupted build."""
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.root = (
        args.output.parent / ".earth-nightlights" / (args.output.name + ".atlas")
    )
    state = args.root / "request.json"
    if args.resume:
        if not state.is_file():
            raise ValueError("No checkpoint for this output directory")
        return json.loads(state.read_text())
    if args.root.exists():
        raise ValueError("Work already exists. Use --resume or a new output directory.")
    return {}


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="earth-nightlights",
        allow_abbrev=False,
        description="Generate night tiles and their dawn masks.",
        epilog="Combine finished regions with: earth-nightlights merge --help",
    )
    add_selection(parser)
    defaults = PARAMETERS["defaults"]
    low, high = defaults["world_zoom"]
    parser.add_argument(
        "-z",
        "--zoom",
        type=zoom_range,
        metavar="Z",
        help=f"Zoom or range (region: 8–12, default {defaults['zoom']}; world: default {low}-{high})",
    )
    parser.add_argument(
        "-f",
        "--format",
        choices=("pmtiles", "xyz", "png"),
        help="Output format (default pmtiles, png for regions only)",
    )
    parser.add_argument(
        "--protomaps",
        metavar="FILE_OR_URL",
        help="Protomaps basemap file or URL (default: the build in sources.toml)",
    )
    parser.add_argument(
        "--ghsl",
        metavar="DIR_OR_URL",
        help="GHSL directory or base URL (download all three files)",
    )
    add_viirs(parser)
    add_build(parser)
    args = parser.parse_args(argv)
    saved = check_build(parser, args)
    if "regions" in saved:
        raise ValueError("Resume this output with the merge command")
    selected = args.world or args.point is not None or args.bbox is not None
    if args.resume:
        if not selected:
            args.point = saved["point"]
            args.bbox = saved["bbox"]
            args.world = saved["world"]
        args.zoom = args.zoom or saved["zooms"]
        args.format = args.format or saved["format"]
    elif not selected:
        parser.error("Choose --point, --bbox or --world, or use --resume")
    args.format = args.format or "pmtiles"
    if args.world:
        args.zoom = list(args.zoom or range(low, high + 1))
        if args.format == "png":
            parser.error("Use pmtiles or xyz for the world")
        if args.zoom[-1] < 11:
            parser.error("World zoom must end at 11 or 12")
    else:
        args.zoom = list(args.zoom or [defaults["zoom"]])
        if args.zoom[0] < 8:
            parser.error("Regional zoom must be between 8 and 12")
    try:
        args.area = select(args, args.zoom[-1])
    except ValueError as exc:
        parser.error(str(exc))
    if args.area and args.area.window[2:] == (WORLD_CELLS, WORLD_CELLS):
        parser.error("Use --world for the full globe")
    return args


def parse_merge(argv):
    parser = argparse.ArgumentParser(
        prog="earth-nightlights merge",
        allow_abbrev=False,
        description="Combine regional PMTiles builds into the world atlas.",
    )
    parser.add_argument(
        "regions", type=Path, nargs="+", help="Output directories of regional builds"
    )
    add_viirs(parser)
    add_build(parser)
    args = parser.parse_args(argv)
    check_build(parser, args)
    return args


def checkpoint(args, request, build):
    """Bind an interrupted build to its request, renderer, settings and inputs."""
    state = args.root / "request.json"
    if not args.resume:
        args.root.mkdir()
        save(state, {**request, "build": build})
        return
    prior = json.loads(state.read_text())
    if prior.pop("build") != build:
        raise ValueError(
            "Renderer, settings or inputs changed. Repeat the original input options"
            " or use a new output directory."
        )
    if prior != request:
        raise ValueError("The request changed. Use a new output directory.")


def run_build(args, cache, folder):
    asset = SourceCache(cache / ("world" if args.world else "regional"))
    asset.root.mkdir(exist_ok=True)
    load_inputs(asset, args.protomaps, args.ghsl, args.viirs)
    request = {
        "world": args.world,
        "point": args.point,
        "bbox": args.bbox,
        "zooms": args.zoom,
        "format": args.format,
    }
    checkpoint(args, request, build_record(asset))
    # Regional lower levels are cropped to the requested footprint.
    levels = args.zoom if args.world else [args.zoom[-1]]
    cells = stream.produce(args.root, asset, levels, args.workers, area=args.area)
    if args.world:
        bundle(args.root, folder, xyz=args.format == "xyz")
        return
    bundle_region(args.root, folder, args, asset)
    if not stream.cell_checkpoints(args.area):
        for cell in stream.needed(cells):
            discard(asset, asset.protomaps, tiles.cell_name(*cell))


def run_merge(args, cache, folder):
    asset = SourceCache(cache / "world")
    asset.root.mkdir(exist_ok=True)
    load_inputs(asset, viirs=args.viirs)
    # Check the regions first, so that a rejected request leaves no checkpoint.
    regions = merge.read_regions(args.regions)
    cells = merge.plan(asset, regions)
    request = {"regions": sorted(region["release"] for region in regions)}
    checkpoint(args, request, regions[0]["build"])
    merge.merge(args.root, regions, cells, args.workers)
    bundle(args.root, folder)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    merging = argv[:1] == ["merge"]
    args = parse_merge(argv[1:]) if merging else parse_args(argv)
    if args.verbose:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    output = args.output
    cache = args.root.parent
    cache.mkdir(exist_ok=True, parents=True)
    with (
        lock(cache / (output.name + ".lock")),
        TemporaryDirectory(dir=output.parent) as tmp,
    ):
        if output.exists():
            raise ValueError("Choose a new output directory")
        folder = Path(tmp) / "result"
        folder.mkdir()
        (run_merge if merging else run_build)(args, cache, folder)
        folder.rename(output)
        if not merging and not args.world:
            rmtree(args.root)
    log.info("Wrote %s", output)


def cli():
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"earth-nightlights: {exc}") from exc


if __name__ == "__main__":
    cli()
