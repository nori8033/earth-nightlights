"""Store finished tiles in one archive per block and describe them in one index.

A block is a zoom 5 tile, or 16 × 16 logical zoom 9 cells, at Z5 and above.
Below Z5 each tile forms its own block.
The index lists the planned cells, the finished blocks and their lit tiles. A
missing tile is dark unless its block is unfinished.
"""

import json
import sqlite3
from functools import cached_property, lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from PIL import Image

from .checksums import file_sha256
from .output import encode_webp, unlit
from .settings import BACKGROUND, TILE

BLOCK_ZOOM = 5
SCHEMA = """
CREATE TABLE IF NOT EXISTS run(config TEXT);
CREATE TABLE IF NOT EXISTS cells(x INTEGER, y INTEGER, PRIMARY KEY(x,y)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS blocks(zoom INTEGER, x INTEGER, y INTEGER, sha256 TEXT,
    bytes INTEGER, PRIMARY KEY(zoom,x,y)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS tiles(zoom INTEGER, x INTEGER, y INTEGER, sha256 TEXT,
    mask_sha256 TEXT, bytes INTEGER, mask_bytes INTEGER,
    PRIMARY KEY(zoom,x,y)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS edges(edge TEXT PRIMARY KEY, digest TEXT) WITHOUT ROWID;
"""


def block_of(x, y, zoom):
    shift = max(0, zoom - BLOCK_ZOOM)
    return x >> shift, y >> shift


def block_path(root, zoom, block):
    return root / str(zoom) / f"{block[0]}-{block[1]}.zip"


def member(zoom, x, y):
    return f"{zoom}/{x}/{y}.webp"


def start(db, config, cells):
    """Record the plan of a new atlas, or check that an old one matches."""
    db.executescript(SCHEMA)
    config = json.loads(json.dumps(config))
    prior = db.execute("SELECT config FROM run").fetchone()
    if prior is None:
        with db:
            db.execute("INSERT INTO run VALUES(?)", (json.dumps(config),))
            db.executemany("INSERT INTO cells VALUES(?,?)", cells)
        return
    # File names under sources can differ between copies of the same input.
    old, new = ({**c, "sources": None} for c in (json.loads(prior[0]), config))
    if old != new or planned(db) != set(cells):
        raise ValueError("Changed inputs, settings or area. Use a new directory.")


def planned(db):
    return set(db.execute("SELECT x,y FROM cells"))


def configuration(db):
    return json.loads(db.execute("SELECT config FROM run").fetchone()[0])


def reduction_source(highest, zoom):
    return highest if zoom >= 8 else zoom + 1


def reduction_tiles(db, source, zoom):
    """List the tiles of a lower zoom that contain light."""
    # Z8–11 come from the highest level, then each overview combines
    # the four children of its own tile.
    source = reduction_source(source, zoom)
    shift = source - zoom
    query = "SELECT DISTINCT x>>?,y>>? FROM tiles WHERE zoom=?"
    yield from db.execute(query, (shift, shift, source))


def expected(db, source, zoom):
    if zoom == source:
        return {block_of(x, y, 9) for x, y in planned(db)}
    return {block_of(x, y, zoom) for x, y in reduction_tiles(db, source, zoom)}


def finished(db, zoom):
    return set(db.execute("SELECT x,y FROM blocks WHERE zoom=?", (zoom,)))


def verify(db, root):
    """Verify every completed block before resuming."""
    for zoom, x, y, digest in db.execute("SELECT zoom,x,y,sha256 FROM blocks"):
        path = block_path(root, zoom, (x, y))
        if not path.exists():
            raise FileNotFoundError(
                f"Missing archive {path}. Restore it before resuming."
            )
        if file_sha256(path) != digest:
            raise ValueError(f"Changed archive {path}")


def encoded(image, mask, zoom):
    """Return the lossless pair of one tile, or nothing below the light cutoff."""
    if unlit(image):
        return None
    return encode_webp(image, zoom), encode_webp(mask, zoom)


def write_block(db, root, zoom, block, results):
    """Collect the results of one block, then install its archive and rows together.

    Each result has encoded tiles and may have digests of shared edges.
    """
    path = block_path(root, zoom, block)
    path.parent.mkdir(exist_ok=True)
    rows, edges = [], []
    with TemporaryDirectory(dir=path.parent, prefix=".block-") as tmp:
        staged = Path(tmp) / path.name
        with ZipFile(staged, "x") as archive:
            for result in results:
                for x, y, *pair in result["tiles"]:
                    for prefix, raw in zip(("", "dawn/"), pair, strict=True):
                        archive.writestr(ZipInfo(prefix + member(zoom, x, y)), raw)
                    digests = [sha256(raw).hexdigest() for raw in pair]
                    rows.append((zoom, x, y, *digests, *map(len, pair)))
                edges.extend(result.get("edges", {}).items())
        size, digest = staged.stat().st_size, file_sha256(staged)
        staged.replace(path)
    with db:
        for edge, value in edges:
            db.execute("INSERT OR IGNORE INTO edges VALUES(?,?)", (edge, value))
            stored = db.execute("SELECT digest FROM edges WHERE edge=?", (edge,))
            if stored.fetchone()[0] != value:
                raise ValueError(f"Cells differ at their shared edge {edge}")
        db.executemany("INSERT INTO tiles VALUES(?,?,?,?,?,?,?)", rows)
        row = zoom, *block, digest, size
        db.execute("INSERT INTO blocks VALUES(?,?,?,?,?)", row)


class Reader:
    """Look up tiles of one zoom. Raise for unfinished blocks and absent archives."""

    def __init__(self, root, zoom):
        self.root = root
        self.zoom = zoom
        uri = (root / "index.sqlite").resolve().as_uri() + "?mode=ro"
        self.db = sqlite3.connect(uri, uri=True)
        self.finished = finished(self.db, zoom)
        self.config = configuration(self.db)
        if zoom not in self.config["zooms"]:
            raise ValueError(f"Z{zoom} is outside the atlas plan")
        self.archive = lru_cache(maxsize=9)(self._archive)

    @cached_property
    def expected(self):
        source = self.config["zoom"]
        # Lower-level coverage cannot be inferred from a partial source index.
        if self.zoom != source and (
            expected(self.db, source, source) - finished(self.db, source)
        ):
            raise KeyError(f"Unfinished source level Z{source}")
        return expected(self.db, source, self.zoom)

    def _archive(self, block):
        return ZipFile(block_path(self.root, self.zoom, block))

    def raw(self, x, y, digests):
        """Read one stored pair and check it against the index."""
        archive = self.archive(block_of(x, y, self.zoom))
        name = member(self.zoom, x, y)
        pair = [archive.read(prefix + name) for prefix in ("", "dawn/")]
        if [sha256(raw).hexdigest() for raw in pair] != list(digests):
            raise ValueError(f"Changed tile {name}")
        return pair

    def __call__(self, x, y):
        """Return the images of a tile, or None for a dark one."""
        row = self.db.execute(
            "SELECT sha256,mask_sha256 FROM tiles WHERE zoom=? AND x=? AND y=?",
            (self.zoom, x, y),
        ).fetchone()
        if row is None:
            block = block_of(x, y, self.zoom)
            if block not in self.finished and block in self.expected:
                raise KeyError((self.zoom, x, y))
            return None
        images = [Image.open(BytesIO(raw)) for raw in self.raw(x, y, row)]
        return images[0].convert("RGB"), images[1].convert("L")

    def images(self, bounds):
        """Assemble only the requested tiles for image and multi-level exports."""
        left, top, right, bottom = bounds
        size = (right - left) * TILE, (bottom - top) * TILE
        rgb = Image.new("RGB", size, tuple(BACKGROUND))
        dawn = Image.new("L", size)
        for x, y in self.db.execute(
            "SELECT x,y FROM tiles WHERE zoom=? AND x>=? AND x<? AND y>=? AND y<?",
            (self.zoom, left, right, top, bottom),
        ):
            image, mask = self(x, y)
            origin = (x - left) * TILE, (y - top) * TILE
            rgb.paste(image, origin)
            dawn.paste(mask, origin)
        return rgb, dawn
