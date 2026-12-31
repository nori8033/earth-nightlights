"""Place lamps at Z12 pixel coordinates within a Z9 cell.

Each row holds x, y, linear RGB flux and the fraction lost at dawn. Road
layers, apron lights and facility colors have independent random streams.
Other lamps share the cell stream in place_lights order. District noise
uses world coordinates so it continues across cell boundaries.
"""

import math

import cv2
import numpy as np

from .grid import pixel_m
from .settings import CELL, OBS, PARAMETERS, SIDE, WORLD_CELLS
from .tiles import ROADS, SPLIT, lines, mask

LAMPS = PARAMETERS["lamps"]
COLOR = PARAMETERS["lamp_color"]
EXPOSURE = PARAMETERS["exposure"]
UNIT_RADIANCE = EXPOSURE["unit_radiance"]
PALETTE = np.array([COLOR["warm"], COLOR["cool"], COLOR["neutral"]], "f")
# Relative strength of the light where pieces of these roads meet.
JUNCTIONS = {
    "motorway": 1,
    "trunk": 1,
    "primary": 1,
    "secondary": 0.7,
    "tertiary": 0.45,
}
COLUMNS = 6  # x, y, red, green, blue, share that goes out before dawn
SUBPIXELS = 64  # Coordinate steps per zoom 12 pixel.
UNIT = 900  # Fluxes are relative to one emitter per 30 m square.


def smoothstep(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def clip(x):
    return np.clip(x, 0, 1)


def blur(image, sigma):
    return cv2.GaussianBlur(
        np.asarray(image, "f"), (0, 0), sigma, borderType=cv2.BORDER_REPLICATE
    )


def lattice(i, j, seed):
    """Hash whole lattice coordinates to uniform numbers from -1 to 1."""
    h = i.astype(np.uint64) * np.uint64(0x9E3779B185EBCA87)
    h ^= j.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
    h ^= np.uint64(seed * 0x165667B19E3779F9 % 2**64)
    for shift, factor in ((33, 0xFF51AFD7ED558CCD), (33, 0xC4CEB9FE1A85EC53)):
        h ^= h >> np.uint64(shift)
        h *= np.uint64(factor)
    h ^= h >> np.uint64(33)
    return (h >> np.uint64(40)).astype("f") / 2**23 - 1


def noise(cell, spacing, seed):
    """Interpolate smooth noise of unit variance on the zoom 11 grid of a cell.

    The lattice has a whole number of steps around the world.
    """
    count = round(WORLD_CELLS * CELL / spacing)
    step = WORLD_CELLS / count
    axes = []
    for origin in cell:
        position = (origin + (np.arange(CELL) + 0.5) / CELL) / step
        low = np.floor(position).astype(int)
        axes.append((low - low[0], low[0], smoothstep(position - low).astype("f")))
    (col, west, u), (row, north, v) = axes
    j, i = np.mgrid[: row[-1] + 2, : col[-1] + 2]
    grid = lattice((i + west) % count, j + north, seed)
    along = grid[:, col] * (1 - u) + grid[:, col + 1] * u
    values = along[row] * (1 - v[:, None]) + along[row + 1] * v[:, None]
    # Uniform nodes have variance 1/3. Smoothstep weights keep (26/35)² of it.
    return values * (math.sqrt(3) * 35 / 26)


def sample(field, x, y):
    """Read the pixel under each light."""
    scale = len(field) / SIDE
    limit = len(field) - 1
    return field[
        np.minimum((y * scale).astype(int), limit),
        np.minimum((x * scale).astype(int), limit),
    ]


def along(paths, spacing, rng):
    """Interpolate lamp positions in arc length, stopping at each tile boundary."""
    points, sizes, corners = paths
    if not len(sizes):
        return np.empty(0), np.empty(0)
    vertices = np.asarray(points, dtype=float) * SIDE
    ends = np.cumsum(sizes)
    delta = np.diff(vertices, axis=0, prepend=vertices[:1])
    delta[ends[:-1]] = 0  # Never cross the gap between two polylines.
    lengths = np.hypot(*delta.T)
    cumulative = lengths.cumsum()
    start = np.r_[0, cumulative[ends[:-1] - 1]]
    span = cumulative[ends - 1] - start
    # Randomized rounding avoids over-lighting roads split into short pieces.
    count = np.floor(span / spacing + rng.random(len(span))).astype(int)
    path = np.repeat(np.arange(len(span)), count)
    ordinal = np.arange(len(path)) - np.repeat(count.cumsum() - count, count)
    at = start[path] + (ordinal + 0.5) * span[path] / count[path]
    edge = np.searchsorted(cumulative, at, side="right")
    remaining = (cumulative[edge] - at) / lengths[edge]
    lamps = vertices[edge] - remaining[:, None] * delta[edge]
    offset = lamps - SIDE * corners[path]
    owned = ((offset >= 0) & (offset < SIDE / SPLIT)).all(axis=1)
    return lamps[owned].T


class Surroundings:
    """Fields on the zoom 11 grid of a cell that decide density and color."""

    def __init__(self, cell, geometry, statistics):
        self.built, self.volume, other = (
            statistics[k] for k in ("built", "volume", "nonresidential")
        )
        self.fine = {"water": mask(geometry, "water", SIDE)}
        self.use = {}
        for key in PARAMETERS["osm"]["land_use"]:
            pixels = mask(geometry, key, SIDE)
            self.use[key] = cv2.resize(
                pixels.astype("f"), (CELL, CELL), interpolation=cv2.INTER_AREA
            )
            # Keep Z12 detail for facility lights and street frontage.
            if key in ("industry", "rail", "airstrip", "pier", "green"):
                self.fine[key] = pixels
        area = np.maximum(self.built, 300)
        self.height = self.volume / area
        self.other = clip(other / area)
        self.open = 1 - LAMPS["green_reduction"] * self.use["green"]
        self.cell = cell
        self.px = pixel_m(cell[1], CELL)
        self.station = None
        if "station" in geometry:
            # One peak per station area, even at multi-line interchanges.
            hub = np.zeros((CELL, CELL), "f")
            for x, y in geometry["station"][0]:
                if 0 <= x < 1 and 0 <= y < 1:
                    hub[int(y * CELL), int(x * CELL)] = 1
            sigma = LAMPS["station_m"] / self.px
            self.station = clip(blur(hub, sigma) * 2 * math.pi * sigma**2)
        water = self.fine["water"][::2, ::2]
        # Without a water pixel OpenCV returns the float maximum as a distance.
        self.shore = None
        if water.any() and self.fine["industry"].any():
            distance = cv2.distanceTransform((~water).astype("u1"), cv2.DIST_L2, 5)
            self.shore = distance * self.px
        self._color(geometry, other)

    def _color(self, geometry, other):
        """Estimate the shares of warm and cool lamps from the use of the land."""
        major = lines(
            geometry,
            [
                k
                for k in geometry
                if k.split("/")[0] in PARAMETERS["osm"]["major_roads"]
            ],
            CELL,
        )
        local = lines(
            geometry, set(ROADS) - set(PARAMETERS["osm"]["major_roads"]), CELL
        )
        use, built = self.use, self.built / 1e4
        air = np.maximum(use["air"], use["airstrip"])
        # These weights are visual estimates. GHSL volume is in cubic metres
        # per hectare, and the blur radii are in grid pixels.
        high_rise = smoothstep((blur(self.volume, 2) - 28_000) / 105_000)
        self.high_rise = high_rise
        town = clip(1.35 * blur(local, 4) + 0.5 * use["home"] + 0.45 * built)
        activity = clip(
            0.55 * blur(use["trade"], 1.1)
            + 0.71 * high_rise
            + 0.29 * clip(other / 4800)
            + 0.22 * clip(4.8 * blur(major, 6))
            + 0.19
            * clip(10 * blur(use["rail"], 5))
            * clip(2.6 * blur(built, 3) + 0.25 * town)
        )
        self.activity = activity
        self.town = town
        # Lamp mix of the district, the block and the use. Districts of towers
        # share the same daylight white, so chance varies them less.
        chance = 1 - 0.8 * high_rise
        self.warm = (
            COLOR["warm_share"]
            + chance
            * (0.10 * noise(self.cell, 67, 1) + 0.105 * noise(self.cell, 14, 2))
            + 0.1 * use["industry"]
            - 0.24 * high_rise
            - 0.29 * air
        )
        # Even among towers most lamps are daylight white rather than bluish.
        self.cool = (
            COLOR["cool_share"]
            + 0.08 * chance * noise(self.cell, 46, 3)
            + 0.13 * activity
            + 0.38 * air
        )

    def colors(self, x, y, rng, road=0.0, *, draw=None):
        """Blend the expected lamp color of a place with the draw of one lamp."""
        warm = clip(sample(self.warm, x, y) + road)
        cool = (1 - warm) * clip(sample(self.cool, x, y))
        shares = np.stack([warm, cool, 1 - warm - cool], 1)
        if draw is None:
            draw = rng.random(len(x))
        chosen = np.where(draw < warm, 0, np.where(draw < warm + cool, 1, 2))
        single = COLOR["single_lamp"]
        return (1 - single) * (shares @ PALETTE) + single * PALETTE[chosen]


def vary(count, rng):
    """Draw small differences between lights around a mean of one."""
    spread = LAMPS["variation"]
    return np.exp(rng.normal(-(spread**2) / 2, spread, count))


def poisson_pixels(expected, rng):
    """Return the row and column of every light of a Poisson draw."""
    count = rng.poisson(expected)
    row, col = np.nonzero(count)
    return (np.repeat(v, count[row, col]) for v in (row, col))


def street_lights(place, geometry, light, px):
    """Sample the road budget separately from the part supplied by shop fronts."""
    # A one-pixel neighborhood keeps distant blocks from lighting the road.
    frontage = clip(blur(place.built, 1) / 3500)
    fronts = shop_density(place) * LAMPS["shop_flux"] / 25
    for key in sorted(k for k in geometry if k.split("/")[0] in ROADS):
        name, bridge = key.split("/")[0], key.endswith("/bridge")
        major = bridge or name in PARAMETERS["osm"]["major_roads"]
        open_road = bridge or name in ("motorway", "trunk")
        # A stream for each road layer keeps the number of its lamps from moving other lights.
        rng = np.random.default_rng((*place.cell, *key.encode()))
        spacing = LAMPS["main_step_m" if major else "street_step_m"]
        x, y = along(geometry[key], spacing / px, rng)
        if not bridge:
            dry = on_surface(x, y, place.fine["water"], expected=False)
            x, y = x[dry], y[dry]
        supply = sample(light, x, y)
        power = np.sqrt(supply / (supply + 16))
        if open_road:
            road = LAMPS["major"] * LAMPS["open_road"]
        elif major:
            road = LAMPS["major"] * (
                LAMPS["open_road"]
                + (LAMPS["frontage"] - LAMPS["open_road"]) * sample(frontage, x, y)
            )
        else:
            road = LAMPS["local"]
        flux = road * power * (spacing / 100)
        shops = 0
        if not open_road:
            shops = sample(fronts, x, y) * spacing * (1.3 if major else 1)
        total = flux + shops
        lamps = np.divide(flux, total, out=np.ones_like(total), where=total > 0)
        warm = (
            COLOR["road_warm"] * lamps * (1 - sample(place.high_rise, x, y))
            if major
            else 0.0
        )
        off = 1 - lamps
        # Let storefronts retain warmer colors in bright districts. Ramp from
        # 20 to 60 nW/cm²/sr so dim streets and shop-free bridges keep their mix.
        warm = warm + off * COLOR["shop_warm"] * clip((supply - 20) / 40)
        yield x, y, total * vary(len(x), rng), place.colors(x, y, rng, warm), off, rng


def shop_receivers(place, geometry, light):
    """Weight adjacent land by built area, excluding unlit blocks and roads."""
    roads = [k for k in geometry if k.split("/")[0] in ROADS]
    # Support saturates at 20% built coverage.
    weight = clip(place.built / 2000) * (light > 0.1)
    weight = weight.repeat(2, 0).repeat(2, 1)
    weight[place.fine["water"] | place.fine["green"] | lines(geometry, roads, SIDE)] = 0
    return np.pad(weight, 1)


def split_shop_light(rows, shop, receivers, rng):
    """Move part of each shop's light to one neighboring built pixel.

    The original row retains the street lamp and light falling on the street.
    Splitting after the closing-time draw keeps both parts on the same timer.
    """
    idx = np.flatnonzero(shop > 0)
    x, y = np.rint(rows[idx, :2] * SUBPIXELS).astype(int).T // SUBPIXELS
    # Sample a side once. Keep the full light on the street if it faces
    # a road, open ground or water. Padding rules out wrapping at cell edges.
    dx, dy = np.array([[1, -1, 0, 0], [0, 0, 1, -1]])[:, rng.integers(4, size=len(idx))]
    x += dx
    y += dy
    valid = rng.random(len(idx)) < receivers[y + 1, x + 1]
    idx = idx[valid]
    moved = shop[idx] * LAMPS["shop_building_share"]
    fronts = rows[idx].copy()
    fronts[:, 0] = x[valid] + 0.5
    fronts[:, 1] = y[valid] + 0.5
    fronts[:, 2:5] *= moved[:, None]
    fronts[:, 5] = rows[idx, 5] > 0
    rows[idx, 2:5] *= 1 - moved[:, None]
    rows[idx, 5] = fronts[:, 5] * (shop[idx] - moved) / (1 - moved)
    return fronts


def shop_density(place):
    """Estimate shops per 25 m of street: more in dense, tall and commercial places."""
    use = place.use
    # The model reaches full frontage at 4,000 m² built per hectare.
    density = clip(place.built / 4000) * (
        LAMPS["shops"]
        + LAMPS["shops_center"] * place.activity
        + 0.5 * place.other * (place.height > 12)
    )
    density *= (
        (1 + 1.5 * use["trade"]) * (1 - 0.75 * use["industry"]) * (1 - use["air"])
    )
    density *= place.open
    if place.station is not None:
        density *= 1 + LAMPS["station_shops"] * place.station
    return density


def facility_colors(place, x, y, rng):
    """Give each facility of about 150 m one lamp family, with some odd lamps.

    The odd lamps draw from their own stream, so that they move no other light.
    """
    size = 150 / (place.px / 2)  # Zoom 12 pixels.
    around = round(
        WORLD_CELLS * SIDE / size
    )  # A whole number of blocks goes around the world.
    size = WORLD_CELLS * SIDE / around
    origin = np.array(place.cell) * SIDE
    i, j = (
        np.floor((v + o) / size).astype(int)
        for v, o in zip((x, y), origin, strict=True)
    )
    # 30% of blocks are warm, 25% cool and the rest neutral.
    family = np.searchsorted([0.3, 0.55], (lattice(i % around, j, 21) + 1) / 2)
    extra = np.random.default_rng((*place.cell, 21))
    # One lamp in five is redrawn, and the block gives three quarters of the color.
    family = np.where(extra.random(len(x)) < 0.2, extra.integers(0, 3, len(x)), family)
    return 0.25 * place.colors(x, y, rng) + 0.75 * PALETTE[family]


def building_field(place):
    """Split the built-land emission field between low blocks and tall buildings."""
    built = clip(place.built / 10000)
    nearby = blur(built, 3)
    density = clip(1.75 * built + 0.16 * place.town + 0.14 * nearby)
    texture = clip(0.5 + built - nearby)
    activity = place.activity
    high = place.high_rise
    field = (0.09 + 0.66 * density**0.78) * (0.75 + 0.46 * texture)
    field *= 1 + 0.37 * activity + 1.65 * activity**3 + 0.30 * high
    # Retain windows in dense centers, with a weaker floor for low-rise homes.
    windows = clip(high + place.use["care"] + place.use["trade"])
    towers = field * built * windows
    diffuse = field * built * (0.35 + 0.65 * place.other) * (1 - windows)
    # The neighborhood boost represents ambient light, not additional towers.
    diffuse += 1.7 * blur(high, 9) ** 3 * built
    return diffuse, towers


def buildings(place, rng):
    """Spread the expected light of buildings evenly over the built surface.

    A few tall buildings, and works, carry a part of it as single stronger lights.
    """
    use = place.use
    ground = clip(1 - use["airstrip"] - use["rail"]) * place.open
    diffuse, towers = building_field(place)
    area = ground * (place.px**2 / UNIT)
    tall = towers * area
    even = diffuse * area
    single = LAMPS["single_buildings"]
    even += (1 - single) * tall
    # One light in each quarter of a pixel, somewhere inside its quarter.
    even = even.repeat(2, 0).repeat(2, 1) / 4
    works = np.maximum(np.maximum(use["industry"], use["rail"]), use["airstrip"])
    works = even * clip(
        cv2.resize(works, even.shape[::-1], interpolation=cv2.INTER_LINEAR)
    )
    works *= 1 - LAMPS["works_even"]
    even -= works

    def positions(col, row, width):
        # Keep rounded coordinates inside the sampled land pixel at a shoreline.
        for v in (col, row):
            point = width * (v + rng.random(len(v)))
            yield np.minimum(point, np.floor(point) + (1 - 1 / SUBPIXELS))

    row, col = poisson_pixels(works / LAMPS["works_flux"] * ~place.fine["water"], rng)
    x, y = positions(col, row, 1)
    flux = LAMPS["works_flux"] * np.exp(rng.normal(-0.32, 0.8, len(x)))
    yield x, y, flux, facility_colors(place, x, y, rng), 1
    row, col = np.nonzero((even > 1e-5) & ~place.fine["water"])
    x, y = positions(col, row, 1)
    yield x, y, even[row, col] * vary(len(x), rng), place.colors(x, y, rng), 1
    strength = LAMPS["single_flux"]
    # Draw over the full Z11 pixel, then thin by the actual Z12 land area.
    row, col = poisson_pixels(single * tall / strength, rng)
    x, y = positions(col, row, 2)
    dry = ~sample(place.fine["water"], x, y)
    x, y = x[dry], y[dry]
    yield x, y, strength * vary(len(x), rng), place.colors(x, y, rng), 1


def on_surface(x, y, surface, *, expected=True):
    """Check the stored subpixel positions, excluding points outside this cell."""
    i, j = (np.rint(v.astype("f") * SUBPIXELS).astype(int) // SUBPIXELS for v in (x, y))
    valid = (i >= 0) & (j >= 0) & (i < SIDE) & (j < SIDE)
    valid[valid] = surface[j[valid], i[valid]] == expected
    return valid


def mast_power(radiance, draw):
    """Model a floodlight as a pair of lamps sharing a local power supply."""
    supply = np.sqrt(clip(radiance / UNIT_RADIANCE))
    lamp = 0.49 + 0.71 * supply
    return 2 * lamp * supply * (0.5 + draw)


def floodlights(place, light, rng, px):
    """Give mapped pier decks precedence over water and other facility masts."""
    fine = place.fine
    waterfront = (
        fine["industry"] & (cv2.resize(place.shore, (SIDE, SIDE)) < 550)
        if place.shore is not None
        else False
    )
    seen = cv2.resize(light, (SIDE, SIDE))
    land = ~fine["water"]
    # Sample newly eligible decks separately to preserve the cell's draw order.
    deck = np.random.default_rng((*place.cell, *b"pier"))
    for name, area, ground, stream in (
        ("waterfront", waterfront, land, rng),
        ("rail", fine["rail"], land, rng),
        ("airstrip", fine["airstrip"], land, rng),
        ("pier", fine["pier"], land, rng),
        ("pier", fine["pier"], fine["water"], deck),
    ):
        mast = LAMPS["masts"][name]
        row, col = np.nonzero(area & (seen > mast["light_from"]) & ground)
        keep = stream.random(len(row)) < px**2 / (UNIT * mast["area_units"])
        row, col = row[keep], col[keep]
        flux = mast_power(seen[row, col], stream.random(len(row)))
        # Keep even the last subpixel of a sampled mast in its own pixel.
        x, y = (
            v + np.minimum(stream.random(len(row)), 1 - 1 / SUBPIXELS)
            for v in (col, row)
        )
        colors = place.colors(
            x, y, stream, COLOR["mast_warm"] if name != "airstrip" else 0
        )
        active = fine["pier"][row, col] == (name == "pier")
        for part in range(4):
            a, b = x, y
            if part:
                # Test the stored coordinates. Return invalid ground flux to its mast.
                # Draw reflected light within half the side of the mast's plot.
                radius = math.sqrt(UNIT * mast["area_units"]) / (2 * px)
                dx, dy = stream.uniform(-radius, radius, (2, len(row)))
                a, b = x + dx, y + dy
                support = fine["pier"] if name == "pier" else land
                valid = on_surface(a, b, support)
                a, b = np.where(valid, a, x), np.where(valid, b, y)
            # Consume the dawn draws that add() skips for overlapping facilities.
            stream.random((~active).sum())
            yield a[active], b[active], flux[active] / 4, colors[active], 0, stream


def apron_beams(dry, row, col, px, reach_m):
    """Return visible ground samples and their normalized weights per mast."""
    radius = int(reach_m / px)
    dy, dx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    distance = np.hypot(dx, dy)
    disk = (distance > 0) & (distance * px < reach_m)
    dy, dx, distance = dy[disk], dx[disk], distance[disk]
    y, x = row[:, None] + dy, col[:, None] + dx
    visible = (y >= 0) & (y < dry.shape[0]) & (x >= 0) & (x < dry.shape[1])
    # Trace at half-pixel intervals to avoid shining across gaps in the apron.
    for step in range(1, 2 * radius + 1):
        i, j = np.nonzero(visible)
        v = row[i] + np.rint(dy[j] * step / (2 * radius)).astype(int)
        u = col[i] + np.rint(dx[j] * step / (2 * radius)).astype(int)
        visible[i, j] = dry[v, u]

    # Nearby pavement determines the inward direction. Use a cosine-squared
    # fan with a smooth radial falloff. Narrow symmetric strips have no bias.
    nx = (visible * (dx / distance**2)).sum(axis=1, keepdims=True)
    ny = (visible * (dy / distance**2)).sum(axis=1, keepdims=True)
    forward = (nx * dx + ny * dy) / distance
    # Ignore rounding noise on rays tangent to a straight edge.
    forward[forward < 1e-10] = 0
    forward[np.hypot(nx, ny).ravel() < 1e-10] = 1
    weight = visible * (forward * (1 - (distance * px / reach_m) ** 2)) ** 2
    total = weight.sum(axis=1)
    i, j = np.nonzero(weight)
    return i, x[i, j], y[i, j], weight[i, j] / total[i], total > 0


def apron_lights(place, geometry, light, px, rng):
    """Place masts just inside the apron perimeter, favoring terminal frontage."""
    if "apron" not in geometry:
        return
    area = mask(geometry, "apron", SIDE)
    # Erode the union before masking. A clipped cell edge, dark patch or
    # water exclusion must not create a false row of masts.
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    inside = cv2.erode(area.astype("u1"), cross, borderValue=1)
    dry = area & ~place.fine["water"] & ~place.fine["airstrip"]
    mast = LAMPS["masts"]["apron"]
    seen = cv2.resize(light, (SIDE, SIDE))
    edge = dry & (inside == 0) & (seen > mast["light_from"])
    if not edge.any():
        return
    row, col = np.nonzero(edge)
    # A changed apron must not reshuffle lamps elsewhere. Draw once per edge
    # pixel for presence, flux and color.
    seed = int(rng.integers(2**32))
    draws = np.array(
        [np.random.default_rng((seed, i)).random(3) for i in row * SIDE + col]
    )
    # A terminal POI alone does not establish the footprint. Require a
    # mapped building by the edge as well. Use fewer masts on open edges.
    share = np.full(len(row), mast["share"])
    if "terminal" in geometry and "airport_building" in geometry:
        buildings = mask(geometry, "airport_building", SIDE)
        distance = cv2.distanceTransform((~buildings).astype("u1"), cv2.DIST_L2, 5)
        close = distance[row, col] * px <= mast["frontage_m"]
        for x, y in geometry["terminal"][0] * SIDE:
            near = np.hypot(col + 0.5 - x, row + 0.5 - y) * px <= mast["terminal_m"]
            share[close & near] = 1
    density = np.minimum(1, share * px / mast["spacing_m"])
    keep = draws[:, 0] < density
    if not keep.any():
        return
    row, col, draws = row[keep], col[keep], draws[keep]
    x, y = col + 0.5, row + 0.5
    flux = mast_power(seen[row, col], draws[:, 1])
    colors = place.colors(x, y, rng, draw=draws[:, 2])
    source, u, v, weight, has_ground = apron_beams(dry, row, col, px, mast["reach_m"])
    # Keep all flux at the fixture only when there is no adjacent pavement.
    reflected = flux * (1 - mast["direct_share"]) * has_ground
    yield x, y, flux - reflected, colors, 0
    if len(source):
        yield u + 0.5, v + 0.5, reflected[source] * weight, colors[source], 0


def junction_lights(place, geometry, light, rng):
    """Put a light where pieces of main roads share a vertex: junctions and joins."""
    found, pieces = [np.zeros((0, 4))], 0
    for name, weight in JUNCTIONS.items():
        if name not in geometry:
            continue
        points, sizes, corners = geometry[name]
        piece = np.repeat(np.arange(len(sizes)), sizes)
        # Tiles repeat a strip of their neighbors.
        own = ((points >= corners[piece]) & (points < corners[piece] + 1 / SPLIT)).all(
            1
        )
        x, y = np.rint(points[own] * SIDE / 2).T
        found.append(
            np.column_stack([x, y, piece[own] + pieces, np.full(len(x), weight)])
        )
        pieces += len(sizes)
    x, y, piece, weight = np.concatenate(found).T
    vertex = y * SIDE + x
    # The strongest road of each vertex comes first and gives its weight.
    order = np.lexsort((-weight, vertex))
    vertex, piece = vertex[order], piece[order]
    _, first = np.unique(vertex, return_index=True)
    pairs = np.unique(np.column_stack([vertex, piece]), axis=0)
    _, met = np.unique(pairs[:, 0], return_counts=True)
    first = order[first[met >= 2]]
    x, y = 2 * x[first], 2 * y[first]
    supply = clip((sample(light, x, y) - 1) / 20)
    flux = LAMPS["junction_flux"] * weight[first] * supply * vary(len(x), rng)
    return x, y, flux, place.colors(x, y, rng), 0


def evening_light(place, reference):
    """Estimate light lost by the time of the overnight satellite pass."""
    settings = PARAMETERS["evening"]
    sigma = EXPOSURE["sample_sigma_m"] / place.px
    tall = blur(place.volume * clip((place.height - 14) / 25), sigma)
    extra = settings["per_volume"] * cv2.resize(
        tall, (OBS, OBS), interpolation=cv2.INTER_AREA
    )
    limit = settings["limit"] * reference
    if place.station is not None:
        # The same frontage supports evening activity in low-rise shopping streets.
        shops = place.station * clip(place.built / 4000) * place.open
        extra += limit * cv2.resize(shops, (OBS, OBS), interpolation=cv2.INTER_AREA)
    return np.minimum(extra, limit)


def isolated_sites(lights, reference, px):
    """Find bright peaks poorly explained by mapped lights.

    Return positions and radiance. Peaks on the outer samples are left out,
    because the brighter sample may lie in the neighboring cell.
    """
    settings = LAMPS["isolated"]
    step = SIDE / OBS
    index = (lights[:, :2] / step).astype(int).clip(0, OBS - 1)
    flux = lights[:, 2:5] @ (UNIT_RADIANCE / 3 / step**2 * np.ones(3))
    flux = np.bincount(index[:, 1] * OBS + index[:, 0], flux, OBS * OBS)
    # Compare with the light that a satellite would see from the mapped lights.
    mapped = blur(flux.reshape(OBS, OBS), EXPOSURE["sample_sigma_m"] / (px * step))
    # Pick one representative per connected bright patch, including flat peaks.
    background = blur(reference, EXPOSURE["local_m"] / (px * step))
    found = (reference > settings["light_from"]) & (
        reference - background > settings["rise"]
    )
    found &= mapped < settings["mapped_share"] * reference
    found[[0, -1]] = found[:, [0, -1]] = False
    _, labels = cv2.connectedComponents(found.astype("u1"))
    row, col = np.nonzero(found)
    order = np.argsort(-reference[row, col], kind="stable")
    _, first = np.unique(labels[row[order], col[order]], return_index=True)
    row, col = row[order[first]], col[order[first]]
    return (col + 0.5) * step, (row + 0.5) * step, reference[row, col]


def site_lights(place, sites, rng, px):
    """Keep satellite-only lamps where both the peak and the lamp are on land."""
    settings = LAMPS["isolated"]
    count = settings["lamps"]
    x, y, light = (np.repeat(v, count) for v in sites)
    x, y = (v + rng.normal(0, settings["size_m"] / px, len(v)) for v in (x, y))
    # A share of the light that fills one satellite sample.
    area = 2 * math.pi * EXPOSURE["sample_sigma_m"] ** 2 / UNIT
    flux = light * area * settings["share"] / count / UNIT_RADIANCE
    flux *= rng.uniform(0.4, 1.6, len(x))
    # Draw the full set before filtering so a water peak cannot move lights on land.
    colors = place.colors(x, y, rng, settings["warm"])
    water = place.fine["water"]
    dry = np.repeat(~sample(water, sites[0], sites[1]), count)
    dry &= on_surface(x, y, water, expected=False)
    return x[dry], y[dry], flux[dry], colors[dry], 0


def place_lights(place, geometry, reference):
    """Return all lights of a cell as an array with one row per light."""
    if not reference.any():
        return np.zeros((0, COLUMNS), "f")
    cell = place.cell
    rng = np.random.default_rng(cell)
    px = pixel_m(cell[1])
    light = cv2.resize(reference, (CELL, CELL), interpolation=cv2.INTER_LINEAR)
    light = np.maximum(light - LAMPS["dark_radiance"], 0)
    groups = [np.zeros((0, COLUMNS), "f")]

    def add(x, y, flux, colors, building, stream=rng):
        # Share of each light that comes from a building and goes out before dawn.
        off = building * (stream.random(len(x)) < LAMPS["off_before_dawn"])
        rgb = flux[:, None] * colors * (UNIT / px**2)
        groups.append(np.column_stack([x, y, rgb, off]).astype("f"))

    receivers = None
    for group in street_lights(place, geometry, light, px):
        add(*group)
        shop, stream = group[-2:]
        if shop.any():
            if receivers is None:
                receivers = shop_receivers(place, geometry, light)
            groups.append(split_shop_light(groups[-1], shop, receivers, stream))
    del receivers
    for source in (buildings(place, rng), floodlights(place, light, rng, px)):
        for group in source:
            add(*group)
    # Changing the apron geometry must not move the other random streams.
    apron_rng = np.random.default_rng((*cell, 29))
    for group in apron_lights(place, geometry, light, px, apron_rng):
        add(*group, stream=apron_rng)
    add(*junction_lights(place, geometry, light, rng))
    # Filter after the dawn draw so later lamps keep their random stream.
    joins = groups[-1]
    groups[-1] = joins[on_surface(*joins[:, :2].T, place.fine["water"], expected=False)]
    sites = isolated_sites(np.concatenate(groups), reference, px)
    add(*site_lights(place, sites, rng, px))
    lights = np.concatenate(groups)
    # Whole fractions stay exact when a neighbor shifts them to its own origin.
    lights[:, :2] = np.rint(lights[:, :2] * SUBPIXELS) / SUBPIXELS
    return lights
