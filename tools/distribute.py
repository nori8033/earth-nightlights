"""Share a world build through a private rclone prefix, then stage the release."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

from earth_nightlights import atlas, inputs, night_lights
from earth_nightlights.checksums import file_sha256
from earth_nightlights.output import PMTILES
from earth_nightlights.settings import PARAMETERS, RENDER_ZOOM, SOURCES, TILE
from earth_nightlights.transfer import SourceCache, save
from pmtiles.reader import MmapSource, Reader

GHSL = [Path(url).name for url in SOURCES["ghsl"]["url"].values()]
RELEASE = ("earth.pmtiles", "earth-dawn.pmtiles")


def rclone(*args):
    return subprocess.check_output(["rclone", *args, "--s3-no-check-bucket"])


def upload(path, target, digest=None):
    """Check the transfer using rclone's stored checksum, without downloading the object."""
    # Multipart ETags are not file digests. rclone stores a separate MD5 for
    # multipart uploads. SHA-256 remains the end-to-end check on consumption.
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            md5.update(chunk)
            sha.update(chunk)
    if digest is not None and sha.hexdigest() != digest:
        raise ValueError(f"Changed local file {path.name}")
    rclone(
        "copyto",
        "--ignore-existing",
        "--s3-disable-checksum=false",
        "--s3-chunk-size",
        "64Mi",
        "--s3-upload-concurrency",
        "2",
        path,
        target,
    )
    info = json.loads(
        rclone("lsjson", "--stat", "--hash", "--hash-type", "md5", target)
    )
    if (
        info["Size"] != path.stat().st_size
        or info.get("Hashes", {}).get("md5") != md5.hexdigest()
    ):
        raise ValueError(f"Upload verification failed for {path.name}")
    return sha.hexdigest()


def fetch(source, path, digest):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_suffix(".partial")
        rclone(
            "copyto", source, staged, "--ignore-times", "--multi-thread-streams", "0"
        )
        if file_sha256(staged) != digest:
            raise ValueError(f"Download verification failed for {path.name}")
        staged.replace(path)
    elif file_sha256(path) != digest:
        raise ValueError(f"Changed local file {path}")


def partition(cells, count):
    """Assign the heaviest Z5 blocks first, using lit Z9 cell counts as cost."""
    weights = Counter(atlas.block_of(x, y, 9) for x, y in cells)
    if not 1 <= count <= len(weights):
        raise ValueError(f"Choose between 1 and {len(weights)} parts")
    parts = [[] for _ in range(count)]
    loads = [0] * count
    for block, weight in sorted(weights.items(), key=lambda item: (-item[1], item[0])):
        i = loads.index(min(loads))
        parts[i].append(block)
        loads[i] += weight
    return parts


def bbox(x, y):
    n = 1 << atlas.BLOCK_ZOOM

    def latitude(row):
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * row / n))))

    return [360 * x / n - 180, latitude(y + 1), 360 * (x + 1) / n - 180, latitude(y)]


def input_files(vector, ghsl, viirs):
    return {
        "map.pmtiles": vector,
        **{f"ghsl/{name}": ghsl / name for name in GHSL},
        f"viirs/{viirs.name}": viirs,
    }


def cache(work, vector, ghsl, viirs):
    asset = SourceCache(work)
    inputs.load_inputs(asset, str(vector), str(ghsl), str(viirs))
    return asset


def plan(args):
    asset = cache(args.work, args.protomaps, args.ghsl, args.viirs)
    parts = partition(night_lights.lit_cells(asset), args.parts)
    files = input_files(args.protomaps, args.ghsl, args.viirs)
    record = {
        "parts": parts,
        "build": inputs.build_record(asset),
        "viirs": args.viirs.name,
        "sha256": {
            name: upload(path, f"{args.store}/inputs/{name}")
            for name, path in files.items()
        },
    }
    # Only make the plan available after all five inputs are verified.
    path = args.work / "plan.json"
    save(path, record)
    upload(path, f"{args.store}/plan.json")
    for i, part in enumerate(parts, 1):
        print(f"Part {i}: {len(part)} blocks")


def generate(output, *options, workers):
    """The installed generator owns all rendering, checkpointing and packaging."""
    if output.is_dir():
        return
    args = [
        sys.executable,
        "-m",
        "earth_nightlights.generate",
        *options,
        "-w",
        workers,
        "-o",
        output,
    ]
    if (
        output.parent / ".earth-nightlights" / (output.name + ".atlas") / "request.json"
    ).is_file():
        args.append("--resume")
    subprocess.run(list(map(str, args)), check=True)


def check_pair(folder, build, block=None):
    releases = set()
    for name, role in zip(PMTILES, ("night_rgb", "dawn_attenuation"), strict=True):
        with (folder / name).open("rb") as file:
            meta = Reader(MmapSource(file)).metadata()
        if meta.get("build") != build or meta["layer_role"] != role:
            raise ValueError(f"Unexpected build or layer in {folder / name}")
        if block is not None:
            side = TILE << (RENDER_ZOOM - atlas.BLOCK_ZOOM)
            if (
                meta["output_zooms"] != [RENDER_ZOOM]
                or meta["pixel_origin"] != [i * side for i in block]
                or meta["size"] != [side, side]
            ):
                raise ValueError(f"Wrong region in {folder / name}")
        releases.add(meta["release_id"])
    if len(releases) != 1:
        raise ValueError(f"Mismatched pair in {folder}")
    return releases.pop()


def render(args, record, work, viirs):
    if not 1 <= args.part <= len(record["parts"]):
        raise ValueError("Part number outside this plan")
    blocks = record["parts"][args.part - 1]
    done = set(
        rclone("lsf", args.store, "--recursive", "--files-only", "--fast-list")
        .decode()
        .splitlines()
    )
    pending = [
        (x, y) for x, y in blocks if f"regions/{x}-{y}/manifest.json" not in done
    ]
    if not pending:
        print("All blocks in this part have been uploaded.")
        return
    vector, ghsl = work / "map.pmtiles", work / "ghsl"
    for name, path in input_files(vector, ghsl, viirs).items():
        fetch(f"{args.store}/inputs/{name}", path, record["sha256"][name])
    if inputs.build_record(cache(work, vector, ghsl, viirs)) != record["build"]:
        raise ValueError("Worker settings or inputs do not match this plan")
    for i, (x, y) in enumerate(pending, 1):
        print(f"Block {x}-{y} ({i}/{len(pending)} pending)", flush=True)
        out = work / "regions" / f"{x}-{y}"
        generate(
            out,
            "--bbox",
            *bbox(x, y),
            "-z",
            RENDER_ZOOM,
            "--protomaps",
            vector,
            "--ghsl",
            ghsl,
            "--viirs",
            viirs,
            workers=args.workers,
        )
        check_pair(out, record["build"], (x, y))
        target = f"{args.store}/regions/{out.name}"
        manifest = out / "manifest.json"
        sums = json.loads(manifest.read_text())["sha256"]
        for name in PMTILES:
            upload(out / name, f"{target}/{name}", sums[name])
        upload(manifest, f"{target}/manifest.json")


def collect(args, record, work, viirs):
    regions = [
        work / "regions" / f"{x}-{y}" for part in record["parts"] for x, y in part
    ]
    # Fetch only completed outputs, never the vector or building inputs.
    remote = f"{args.store}/regions"
    done = set(
        rclone("lsf", remote, "--recursive", "--files-only", "--fast-list")
        .decode()
        .splitlines()
    )
    missing = [p.name for p in regions if f"{p.name}/manifest.json" not in done]
    if missing:
        raise ValueError(f"Missing {len(missing)} regions, starting with {missing[0]}")
    fetch(
        f"{args.store}/inputs/viirs/{viirs.name}",
        viirs,
        record["sha256"][f"viirs/{viirs.name}"],
    )
    rclone(
        "copy",
        remote,
        work / "regions",
        "--fast-list",
        "--ignore-existing",
        "--multi-thread-streams",
        "0",
        "--include",
        "/*/night.pmtiles",
        "--include",
        "/*/night-dawn.pmtiles",
        "--include",
        "/*/manifest.json",
    )
    for region in regions:
        check_pair(region, record["build"], tuple(map(int, region.name.split("-"))))
    world = work / "world"
    generate(world, "merge", *regions, "--viirs", viirs, workers=args.workers)
    release = check_pair(world, record["build"])
    sums = {
        line[66:]: line[:64] for line in (world / "SHA256SUMS").read_text().splitlines()
    }
    target = f"{args.store}/final/v1"
    lines = []
    for name, published in zip(PMTILES, RELEASE, strict=True):
        upload(world / name, f"{target}/{published}", sums[name])
        lines.append(f"{sums[name]}  {published}\n")
    path = work / "SHA256SUMS"
    path.write_text("".join(lines))
    upload(path, f"{target}/SHA256SUMS")
    print(f"Staged release {release}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for command in (plan, render, collect):
        sub = actions.add_parser(command.__name__)
        sub.add_argument("store", help="Private rclone remote and unique run prefix")
        sub.add_argument("--work", type=Path, default=Path("dist"))
        if command is plan:
            sub.add_argument("--parts", type=int, required=True)
            for name in ("--protomaps", "--ghsl", "--viirs"):
                sub.add_argument(name, type=Path, required=True)
        else:
            if command is render:
                sub.add_argument("part", type=int, help="One-based part number")
            sub.add_argument("-w", "--workers", type=int, default=1)
    args = parser.parse_args(argv)
    args.store = args.store.rstrip("/")
    if not args.store or args.store.startswith(("-", ":")) or "://" in args.store:
        parser.error("Use a named rclone remote or a local directory")
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be positive")
    args.work.mkdir(parents=True, exist_ok=True)
    if args.action == "plan":
        return plan(args)
    raw = rclone("cat", f"{args.store}/plan.json")
    record = json.loads(raw)
    if record["build"]["version"] != PARAMETERS["render"]["version"]:
        raise ValueError("Use the renderer version that created the plan")
    blocks = [tuple(block) for part in record["parts"] for block in part]
    if (
        not blocks
        or any(
            len(block) != 2
            or any(
                type(v) is not int or not 0 <= v < 1 << atlas.BLOCK_ZOOM for v in block
            )
            for block in blocks
        )
        or len(set(blocks)) != len(blocks)
    ):
        raise ValueError("Invalid or repeated block in plan")
    work = args.work / hashlib.sha256(raw).hexdigest()
    work.mkdir(exist_ok=True)
    if Path(record["viirs"]).name != record["viirs"] or record["viirs"] in ("", ".."):
        raise ValueError("Invalid VIIRS filename")
    viirs = work / "viirs" / record["viirs"]
    if args.action == "render":
        render(args, record, work, viirs)
    else:
        collect(args, record, work, viirs)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
