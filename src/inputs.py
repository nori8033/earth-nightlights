"""Resolve the inputs once, before starting any workers, and identify them."""

import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from . import aprons, tiles
from .checksums import file_sha256
from .ranges import raster_ranges
from .settings import PARAMETERS, SOURCES


def location(value, filename=None):
    """Append a GHSL product name before any query string on a mirror URL."""
    if not value.strip():
        raise ValueError("Expected a local path or an HTTP(S) URL")
    if not urlsplit(value).scheme:
        path = Path(value).expanduser()
        if filename:
            path /= filename
        if not path.is_file():
            raise ValueError(f"Missing input file: {path.name}")
        return path.resolve()
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.fragment:
        raise ValueError("Expected a local path or an HTTP(S) URL")
    if filename:
        parts = parts._replace(path=parts.path.rstrip("/") + "/" + filename)
    return parts.geturl()


def load_inputs(cache, protomaps=None, ghsl=None, viirs=None):
    """Point the cache at explicit inputs. Rasters from a URL are downloaded whole."""
    rasters = {}
    if ghsl is not None:
        for url in SOURCES["ghsl"]["url"].values():
            filename = PurePosixPath(urlsplit(url).path).name
            rasters[url] = location(ghsl, filename)
    if viirs is not None:
        source = location(viirs)
        rasters[SOURCES["night_lights"]["url"]] = source
        address = source.name if isinstance(source, Path) else urlsplit(source).path
        cache.viirs = PurePosixPath(address).name
    if protomaps is not None:
        source = location(protomaps)
        cache.protomaps = str(source)
        if isinstance(source, Path):
            cache.files[cache.protomaps] = source

    for original, path in rasters.items():
        if not isinstance(path, Path):
            with raster_ranges(cache, path, 0) as download:
                download.ensure_full()
                path = download.path
        cache.files[original] = path


def index_digest(cache, url, length):
    """Hash the block index of a raster, which gives the size of every block."""
    with raster_ranges(cache, url, length) as src, src.path.open("rb") as file:
        return hashlib.sha256(file.read(length)).hexdigest()


def viirs_digest(cache):
    source = SOURCES["night_lights"]
    return index_digest(cache, source["url"], source["header_bytes"])


def identify(cache):
    """Identify the input data, wherever a copy is stored."""
    ghsl = SOURCES["ghsl"]
    return {
        "protomaps": " ".join(tiles.archive_sources(cache).values()),
        **{
            name: index_digest(cache, url, ghsl["index_bytes"])
            for name, url in ghsl["url"].items()
        },
        "viirs": viirs_digest(cache),
        "aprons": file_sha256(aprons.ARCHIVE),
    }


def build_record(cache):
    """Identify everything that decides the output pixels."""
    settings = {
        "parameters": {
            k: v for k, v in PARAMETERS.items() if k not in ("defaults", "limits")
        },
        "ghsl": {k: SOURCES["ghsl"][k] for k in ("crs", "origin_m", "pixel_m")},
        "night_lights": {
            k: v
            for k, v in SOURCES["night_lights"].items()
            if k not in ("url", "header_bytes")
        },
    }
    text = json.dumps(settings, sort_keys=True)
    return {
        "version": PARAMETERS["render"]["version"],
        "settings": hashlib.sha256(text.encode()).hexdigest(),
        "inputs": identify(cache),
    }


def source_info(cache):
    """Name the input versions for the output metadata."""
    # Record file names, never addresses: a mirror URL can carry credentials.
    return {
        **tiles.archive_sources(cache),
        "ghsl": {
            name: PurePosixPath(urlsplit(url).path).name
            for name, url in SOURCES["ghsl"]["url"].items()
        },
        "viirs": cache.viirs,
        "aprons": aprons.manifest()["snapshot"],
    }
