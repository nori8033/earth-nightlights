"""Read immutable remote raster ranges once, including across worker processes."""

import hashlib
import json
import math
from bisect import bisect_left, insort
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from http.client import HTTPException, IncompleteRead
from pathlib import Path
from shutil import COPY_BUFSIZE
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .settings import SOURCES
from .transfer import file_digest, lock, require_space, retry_delay, save, turn

HTTP = SOURCES["http"]


class Ranges:
    """Keep verified byte spans of one remote file in a sparse local copy."""

    def __init__(self, cache, path, url):
        self.cache = cache
        self.path = path
        self.url = url
        self.record = path.with_suffix(".ranges.json")
        self.meta = {"ranges": []}
        if self.record.exists():
            self.meta = json.loads(self.record.read_text())
        self.file = path.open("r+b" if path.exists() else "w+b")
        self.meta["ranges"].sort()
        self.verified = set()
        self.dirty = False

    def close(self):
        self.file.close()
        if self.dirty:
            save(self.record, self.meta)

    def _request(self, start, end):
        headers = {"User-Agent": HTTP["user_agent"]}
        if end is not None:
            headers["Range"] = f"bytes={start}-{end - 1}"
        return urlopen(Request(self.url, headers=headers), timeout=HTTP["timeout_s"])

    def _receive(self, start, end):
        # Never include HTTP exception strings, URLs or response bodies in errors.
        host = urlsplit(self.url).hostname
        for attempt in range(HTTP["attempts"]):
            delay = 2 ** (attempt + 2)
            with turn(self.cache.root / ".transfers", host) as usage:
                try:
                    with self._request(start, end) as response:
                        if end is None:
                            return self._store_file(response)
                        data = self._payload(response, start, end)
                    if len(data) == end - start:
                        return data
                    message = "Truncated response"
                except HTTPError as exc:
                    exc.close()
                    message = f"HTTP {exc.code} reading {self.path.name}"
                    if exc.code in (401, 403):
                        usage["blocked"] = exc.code == 403
                        reason = (
                            "authentication required"
                            if exc.code == 401
                            else f"access denied. Check your access, then delete {usage['path']} to retry"
                        )
                        raise RuntimeError(f"{message} ({reason})") from None
                    if exc.code != 429 and not 500 <= exc.code < 600:
                        raise RuntimeError(message) from None
                    delay = retry_delay(
                        exc.headers.get("Retry-After"),
                        max(delay, 60 if exc.code == 429 else 0),
                    )
                except (HTTPException, OSError) as exc:
                    message = (
                        f"Connection failed reading {self.path.name}"
                        f" ({type(exc).__name__})"
                    )
                except ValueError:
                    raise RuntimeError(f"Invalid range for {self.path.name}") from None
                usage["pause"] = delay
        raise RuntimeError(message)

    @property
    def complete(self):
        records = self.meta["ranges"]
        return len(records) == 1 and records[0][:2] == [0, self.meta.get("size")]

    def ensure_full(self):
        """Use one ordinary GET even when a regional run left many small gaps."""
        if self.complete:
            self.ensure(0, self.meta["size"])
        else:
            self._receive(0, None)

    def _store_file(self, response):
        """Stream to a sibling so a failed transfer preserves the regional cache."""
        size = int(response.headers.get("Content-Length", 0))
        if response.status != 200 or size <= 0 or size != self.meta.get("size", size):
            raise ValueError("Unexpected file response")
        require_space(self.path.parent, size, self.cache.reserve)
        digest = hashlib.sha256()
        with TemporaryDirectory(dir=self.path.parent) as tmp:
            staged = Path(tmp) / self.path.name
            with staged.open("wb") as out:
                while chunk := response.read(COPY_BUFSIZE):
                    if out.tell() + len(chunk) > size:
                        raise ValueError("Oversized file")
                    out.write(chunk)
                    digest.update(chunk)
                if out.tell() != size:
                    raise IncompleteRead(b"")
            staged.replace(self.path)
        self.file.close()
        self.file = self.path.open("r+b")
        record = [0, size, digest.hexdigest(), datetime.now(UTC).isoformat()]
        self.meta.update(size=size, ranges=[record])
        self.verified = {0}
        self.dirty = True

    def _payload(self, response, start, end):
        span, _, total = response.headers.get("Content-Range", "").partition("/")
        if (
            response.status != 206
            or span != f"bytes {start}-{end - 1}"
            or not total.isdigit()
        ):
            raise ValueError("Invalid range response")
        size = int(total)
        if size != self.meta.setdefault("size", size) or size < end:
            raise ValueError("Inconsistent source length")
        data = response.read(end - start + 1)
        if len(data) > end - start:
            raise ValueError("Oversized range response")
        return data

    def _fetch(self, start, end):
        require_space(self.path.parent, end - start, self.cache.reserve)
        data = self._receive(start, end)
        self.file.seek(start)
        self.file.write(data)
        self.file.flush()
        insort(
            self.meta["ranges"],
            [
                start,
                end,
                hashlib.sha256(data).hexdigest(),
                datetime.now(UTC).isoformat(),
            ],
        )
        self.verified.add(start)
        self.dirty = True

    def ensure(self, start, end):
        if end > self.meta.get("size", end):
            raise ValueError("Range exceeds source size")
        records = self.meta["ranges"]
        first = max(0, bisect_left(records, [start]) - 1)
        # Snapshot the overlapping spans before inserting any gaps.
        for left, right, digest, _ in records[first : bisect_left(records, [end])]:
            if right <= start:
                continue
            if left >= end:
                break
            if start < left:
                self._fetch(start, left)
            if left not in self.verified:
                if left == 0 and right == self.meta.get("size"):
                    stat = self.path.stat()
                    actual = file_digest(
                        self.path,
                        stat.st_ino,
                        stat.st_size,
                        stat.st_mtime_ns,
                        stat.st_ctime_ns,
                    )
                else:
                    self.file.seek(left)
                    actual = hashlib.sha256(self.file.read(right - left)).hexdigest()
                if actual != digest:
                    raise ValueError(f"Corrupt range of {self.path.name}")
                self.verified.add(left)
            start = right
        if start < end:
            self._fetch(start, end)


def ensure_blocks(src, ds, band, window):
    """Fetch the stored TIFF blocks under a window, joining nearby requests."""
    height, width = ds.block_shapes[band - 1]
    gap = HTTP["range_gap_bytes"]
    spans = []
    for row in range(
        int(window.row_off // height),
        math.ceil((window.row_off + window.height) / height),
    ):
        for col in range(
            int(window.col_off // width),
            math.ceil((window.col_off + window.width) / width),
        ):
            offset, length = [
                int(ds.get_tag_item(f"BLOCK_{key}_{col}_{row}", "TIFF", bidx=band) or 0)
                for key in ("OFFSET", "SIZE")
            ]
            if not length and not offset:
                continue  # TIFF sparse tile, decoded as nodata by GDAL.
            if not length or not offset:
                raise ValueError("Incomplete block metadata")
            if spans and 0 <= offset - spans[-1][1] <= gap:
                spans[-1][1] = offset + length
            else:
                spans.append([offset, offset + length])
    for start, end in spans:
        src.ensure(start, end)


def cache_path(folder, url, name=None):
    """Identify the full request without persisting credentials or signed URLs."""
    key = hashlib.sha256(url.encode()).hexdigest()
    if name:
        return folder / f"{key}-{name}"
    suffix = ".tif" if urlsplit(url).path.endswith(".tif") else ".pmtiles"
    return folder / (key + suffix)


def discard(cache, url, name):
    """Remove one named part. The lock keeps it whole for a concurrent reader."""
    if url in cache.files or not (cache.root / ".transfers").is_dir():
        return
    with lock(cache.root / ".transfers" / (urlsplit(url).hostname + ".lock")):
        path = cache_path(cache.root / "ranges", url, name)
        path.with_suffix(".ranges.json").unlink(missing_ok=True)
        path.unlink(missing_ok=True)


@contextmanager
def raster_ranges(cache, url, header, name=None):
    """Open a source file. A name stores one part of it separately."""
    if url in cache.files:
        path = cache.files[url]
        with path.open("rb") as file:
            yield SimpleNamespace(
                path=path, file=file, complete=True, ensure=lambda start, end: None
            )
        return
    folder = cache.root / "ranges"
    control = cache.root / ".transfers"
    for path in (folder, control):
        path.mkdir(exist_ok=True)
    with (
        lock(control / (urlsplit(url).hostname + ".lock")),
        closing(Ranges(cache, cache_path(folder, url, name), url)) as src,
    ):
        src.ensure(0, header)
        yield src
