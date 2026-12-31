"""Coordinate source access between processes that share a cache.

Requests to one host take turns. Pauses and blocks persist.
"""

import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from functools import lru_cache
from pathlib import Path, PurePosixPath
from shutil import disk_usage
from time import sleep, time

from .checksums import file_sha256
from .settings import PARAMETERS, SOURCES

HTTP = SOURCES["http"]


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, sort_keys=True) + "\n")
    temp.replace(path)


@contextmanager
def lock(path):
    import fcntl

    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def retry_delay(value, minimum):
    if not value:
        return minimum
    try:
        return max(minimum, int(value))
    except ValueError:
        try:
            return max(minimum, parsedate_to_datetime(value).timestamp() - time())
        except (TypeError, ValueError, OverflowError):
            return minimum


def require_space(folder, extra=0, reserve=0):
    if disk_usage(folder).free < extra + reserve:
        raise RuntimeError(f"Insufficient disk space in {folder}")


@contextmanager
def turn(folder, host):
    """Wait for this host, then keep its pause and block for later runs.

    Hold the host lock around each call. The caller sets a longer pause after
    a failure and reports a refusal with blocked.
    """
    path = folder / f"{host}.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    if state.get("blocked"):
        raise RuntimeError(
            f"{host} refused access earlier. Check your access, then delete {path} to retry."
        )
    delay = state.get("next", 0) - time()
    if delay > 0:
        sleep(delay)
    pause = HTTP["interval_s"].get(host, HTTP["default_interval_s"])
    result = {"pause": pause, "blocked": False, "path": path}
    try:
        yield result
    finally:
        save(path, {"next": time() + result["pause"], "blocked": result["blocked"]})


@dataclass
class SourceCache:
    """Locate the shared cache, the selected inputs and the disk space to leave free.

    Files maps the address of an input to a local copy.
    """

    root: Path
    files: dict[str, Path] = field(default_factory=dict, kw_only=True)
    protomaps: str = SOURCES["tiles"]["url"]
    viirs: str = PurePosixPath(SOURCES["night_lights"]["url"]).name
    reserve: int = PARAMETERS["limits"]["reserve_gib"] * 1024**3


@lru_cache(maxsize=2048)
def file_digest(path, inode, size, modified, changed):
    """Reuse verified local files while their filesystem identity is unchanged."""
    return file_sha256(path)
