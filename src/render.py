"""Match the lights of zoom 9 cells to the satellite and expose them once.

Every image starts on the zoom 12 grid. Lower zooms average its light, so one
place looks the same at every zoom. A cell is rendered with a margin of its
neighbors that covers all filters, which leaves no seams between cells. Only the
rectangle that observed light can reach is rendered. The rest is background.
"""

import hashlib
import math

import cv2
import numpy as np
from PIL import Image

from .calibration import calibrate
from .lamps import LAMPS, smoothstep
from .optics import spread, spread_native
from .selection import cell_side
from .settings import BACKGROUND, OBS, PARAMETERS, RENDER_ZOOM, SIDE, WORLD_CELLS

E = PARAMETERS["exposure"]
WEIGHTS = np.array([0.2126, 0.7152, 0.0722], "f")  # Linear Rec. 709 luminance.
GAMMA = 2.2
EDGE = 16  # Pixels shared with each neighbor to check the seams.
# Patches start and end on multiples of this many pixels. Coarse filter grids then
# align, and sample positions stay exact: 32 pixels span three observation samples.
ALIGN = 32
# A pixel stays dark unless its radiance exceeds the dark level by more than this.
LIT_ABOVE = 0.1


def brightest(rgb):
    """Return the largest channel of each pixel, much faster than max(axis=2)."""
    return np.maximum(np.maximum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])


def margin(zoom):
    """Cover the overlap at a zoom and the calibration, optics and contrast filters."""
    optics = E["core_sigma_px"] + E["halo_sigma_px"]
    radius = 3 * (optics + E["sample_sigma_m"] / E["filter_pixel_m"])
    # The widest local mean uses a quarter-resolution grid. Include its
    # area samples and interpolation on the return to the Z12 grid.
    radius += 4 * (math.ceil(3 * E["district_sigma_px"] / 4) + 2)
    # Only the gap filter follows district contrast. The power filter runs in parallel.
    radius += E["detail_radius_px"]
    width = (EDGE << (RENDER_ZOOM - zoom)) + radius + 8
    return min(SIDE, ALIGN * math.ceil(width / ALIGN))


def rasterize(lights, width, height):
    """Accumulate flux and the dawn loss in the same Z12 pixel."""
    # Coordinates are nonnegative within the patch, so truncation is floor.
    index = lights[:, 1].astype(np.intp)
    index *= width
    index += lights[:, 0].astype(np.intp)
    rgb = lights[:, 2:5]
    off = (rgb @ WEIGHTS) * lights[:, 5]
    points = np.empty((width * height, 4), "f")
    for channel, values in enumerate((*rgb.T, off)):
        points[:, channel] = np.bincount(
            index, weights=values, minlength=width * height
        )
    return points.reshape(height, width, 4)


def expose(flux, light, urban):
    """Apply the exponential native response, then separate bright tones."""
    rgb = flux / E["unit_radiance"]
    # Meter bright districts before the exponential curve clips their highlights.
    center = urban * np.clip((light - 30) / 70, 0, 1)
    divisor = (1 + 0.30 * urban) * (1 + E["center_reduction"] * center)
    rgb *= E["response"]
    rgb /= divisor[..., None]
    # Apply one gain before the exponential. The peak approaches start + range
    # with a unit slope at the join. Below the join the gain is exactly one.
    peak = brightest(rgb)
    start = E["highlight_start"]
    excess = np.maximum(peak - start, 0)
    gain = 1 - (excess / (E["highlight_range"] + excess)) * (
        excess / np.maximum(peak, start)
    )
    rgb *= -gain[..., None]
    np.expm1(rgb, out=rgb)
    rgb *= -(255 / 250)
    rgb *= E["preclip_gain"]
    np.minimum(rgb, 1, out=rgb)
    # Scale all channels together to preserve hue. Apply the dark cutoff
    # before the curve so it does not discard faint settlements.
    peak = brightest(rgb)
    exponent = E["tone_sparse"] + (E["tone_urban"] - E["tone_sparse"]) * urban
    level = np.maximum(peak - E["toe"], 0) ** exponent
    # Keep the brightest lamps distinct from the surrounding light.
    t = np.clip((level - E["shoulder_from"]) / (1 - E["shoulder_from"]), 0, 1)
    dip = E["shoulder_depth"] * 16 * (t * (1 - t)) ** 2
    rgb *= ((level - dip) / np.maximum(peak, 1e-6))[..., None]
    rgb[light <= LIT_ABOVE] = 0
    return rgb


def local_contrast(rgb, urban):
    """Separate residential blocks and resolve individual lights in bright centers."""
    luma = rgb @ WEIGHTS

    def mean(step, sigma):
        size = luma.shape[1] // step, luma.shape[0] // step
        small = cv2.resize(luma, size, interpolation=cv2.INTER_AREA)
        return cv2.resize(spread(small, sigma / step), luma.shape[::-1])

    block = mean(2, E["block_sigma_px"])
    district = mean(4, E["district_sigma_px"])
    # Use relative differences with a floor so near-black pixels stay quiet.
    detail = (luma - block) / np.maximum(luma, 0.12)
    contrast = (block - district) / (block + 0.06)

    # Target upper residential midtones (18% of display range). Fade the block
    # correction quickly toward darkness and spare bright street lights.
    housing = np.clip(district / 0.18, 0, 1) ** 4 * np.clip(
        (0.30 - district) / 0.12, 0, 1
    )
    dim = np.clip((0.18 - district) / 0.09, 0, 1)
    change = (
        E["block_contrast"] * housing * contrast
        + E["residential_detail"] * dim * detail
    )
    change *= np.clip((0.45 - luma) / 0.28, 0, 1)

    # In bright districts separate peaks from the light between them.
    center = np.clip((district - 0.42) / 0.23, 0, 1)
    change += E["center_detail"] * center * detail
    # Keep at least 40% of each light and use only part of the brightest
    # channel's headroom. One gain preserves hue and the dawn fraction.
    gain = 1 + np.clip(urban * change, -0.60, 0.27 * (1 - brightest(rgb)))
    # Do not dim faint lamps (including bridge lights) or push brighter
    # pixels below the shadow floor. This never adds light to a dark pixel.
    floor = 0.06 / np.maximum(luma, 0.06)
    return rgb * np.maximum(gain, floor)[..., None]


def finish_light(rgb, power):
    """Shape display light using the original optical power in radiance units.

    Both filters have finite support on the Z12 grid. Apply the same gains to
    all channels and keep the dawn fraction independent of display contrast.
    """
    width = 2 * E["detail_radius_px"] + 1
    luma = rgb @ WEIGHTS
    mid = smoothstep((luma - 0.10) / 0.26) * smoothstep((0.97 - luma) / 0.34)
    rgb = rgb * (1 - E["midtone_reduction"] * mid)[..., None]
    del mid

    # Deepen troughs between lamps in lit neighborhoods, sparing faint lights.
    luma = rgb @ WEIGHTS
    local = cv2.GaussianBlur(luma, (width, width), 1.5)
    gap = smoothstep((local - luma - 0.01) / 0.16) * smoothstep((local - 0.12) / 0.24)
    visible = smoothstep((luma - 0.085) / 0.12)
    del local

    # Limit the chroma gain to the available headroom in both directions.
    low = np.minimum(np.minimum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
    high = brightest(rgb)
    boost = np.minimum(E["chroma_boost"] * visible, low / np.maximum(luma - low, 1e-6))
    boost = np.minimum(boost, (1 - high) / np.maximum(high - luma, 1e-6))
    del low, high
    rgb += (rgb - luma[..., None]) * boost[..., None]
    rgb *= (1 - E["gap_reduction"] * gap * visible)[..., None]
    del gap, visible, boost

    # Only prominent sources should reach white. Measure their prominence
    # before the exponential response compresses differences in bright areas.
    weight = smoothstep((rgb @ WEIGHTS - 0.32) / 0.32)
    power = power / E["unit_radiance"]
    ratio = power / (cv2.GaussianBlur(power, (width, width), 1.6) + 0.1)
    prominence = smoothstep((ratio - 0.82) / 1.25)
    strength = smoothstep((power - 3.5) / 10)
    gain = 1 + weight * (
        -E["field_reduction"]
        + E["prominence_gain"] * prominence
        + E["power_gain"] * strength
    )
    rgb *= gain[..., None]
    # Chroma at the gamut boundary can round just below zero before gamma.
    return np.clip(rgb, 0, 1, out=rgb)


def render_patch(lights, reference, evening, pad, box=None):
    """Render a cell, or a box of it, with a margin from the data of nine cells.

    Light positions count from the northwest corner of the cell's patch. The samples
    of observed radiance and of added evening light hold three by three cells. The
    box gives left, top, right and bottom in cell pixels, on multiples of ALIGN.
    """
    px = E["filter_pixel_m"]
    left, top, right, bottom = box or (0, 0, SIDE, SIDE)
    width, height = right - left + 2 * pad, bottom - top + 2 * pad
    light = np.maximum(reference - LAMPS["dark_radiance"], 0)
    samples = SIDE / OBS
    # Share of lit ground within two kilometers.
    reach = round(2000 / (px * samples))
    urban = cv2.blur(np.clip((light - 5) / 15, 0, 1), (2 * reach + 1,) * 2)
    around = spread(light, E["local_m"] / (px * samples))
    local = np.clip((light - around) / np.maximum(light, 1), 0, 1)
    # Sample centers of the patch on the reference grid.
    shift = OBS - pad / samples + 0.5 / samples - 0.5
    place = np.array(
        [
            [1 / samples, 0, shift + left / samples],
            [0, 1 / samples, shift + top / samples],
        ]
    )

    def resample(field):
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        return cv2.warpAffine(
            field, place, (width, height), flags=flags, borderMode=cv2.BORDER_REPLICATE
        )

    light, urban, local, evening = (resample(a) for a in (light, urban, local, evening))
    if left or top or right < SIDE or bottom < SIDE:
        lights = lights - np.array([left, top, 0, 0, 0, 0], "f")
        x, y = lights[:, 0], lights[:, 1]
        lights = lights[(x >= 0) & (x < width) & (y >= 0) & (y < height)]
    points = rasterize(lights, width, height)
    points *= (E["unit_radiance"] * np.minimum(light, 1))[..., None]
    gain = calibrate(points[..., :3] @ WEIGHTS, light + evening, local)
    points *= gain[..., None]
    blurred = spread_native(points)
    del points, gain, evening, local
    rgb = expose(blurred[..., :3], light, urban)
    total = blurred[..., :3] @ WEIGHTS
    off = np.divide(blurred[..., 3], total, out=np.zeros_like(total), where=total > 0)
    del blurred, light
    rgb = finish_light(local_contrast(rgb, urban), total)
    off[brightest(rgb) == 0] = 0
    return rgb, np.clip(off, 0, 1)


def reduce_light(rgb, off, factor):
    """Average linear light. Weight the dawn share by the light it removes."""
    if factor == 1:
        return rgb, off
    return reduce_linear(*linear_light(rgb, off), factor)


def linear_light(rgb, off):
    """Prepare direct reductions once, including the light lost at dawn."""
    linear = rgb**GAMMA
    luma = linear @ WEIGHTS
    return linear, luma, luma * off


def reduce_linear(linear, luma, loss, factor):
    """Average the original samples, without rounding intermediate zooms."""
    size = luma.shape[1] // factor, luma.shape[0] // factor

    def mean(image):
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    total = mean(luma)
    off = np.divide(mean(loss), total, out=np.zeros_like(total), where=total > 0)
    return mean(linear) ** (1 / GAMMA), off


def to_images(rgb, off):
    """Encode light over the night background, and the dawn share in 256 steps."""
    dark = np.array(BACKGROUND, "f")
    pixels = rgb * 255 + dark * (1 - brightest(rgb)[..., None])
    pair = pixels, off * 255
    return tuple(Image.fromarray(np.rint(a).clip(0, 255).astype("u1")) for a in pair)


def from_images(image, mask):
    """Recover display light from stored pixels."""
    dark = np.array(BACKGROUND, "f")
    pixels = np.asarray(image, "f")
    # Solve for the brightest channel, then remove the background it leaves.
    level = brightest((pixels - dark) / (255 - dark))[..., None]
    rgb = np.clip((pixels - dark * (1 - level)) / 255, 0, 1)
    return rgb, np.asarray(mask, "f") / 255


def lit_box(reference, keep):
    """Return the box of a cell to render, or None if the cell stays dark.

    The box with keep more pixels around it holds every pixel that the observed
    radiance of three by three cells can light.
    """
    step = SIDE / OBS
    # A sample reaches less than one step from its center. Allow half a step more.
    start = (np.arange(3 * OBS) - OBS - 1) * step
    stop = start + 3 * step
    near = (stop > -keep) & (start < SIDE + keep)
    # The lower threshold allows for rounding in the interpolation.
    lit = reference - LAMPS["dark_radiance"] > 0.9 * LIT_ABOVE
    lit &= np.outer(near, near)
    if not lit.any():
        return None

    def bounds(found):
        low = ALIGN * math.floor((start[found].min() + keep) / ALIGN)
        low = min(max(low, 0), SIDE - ALIGN)
        high = ALIGN * math.ceil((stop[found].max() - keep) / ALIGN)
        return low, max(min(high, SIDE), low + ALIGN)

    left, right = bounds(lit.any(axis=0))
    top, bottom = bounds(lit.any(axis=1))
    return left, top, right, bottom


def render_cell(region, cell, zoom):
    """Return the images of one cell at a zoom with EDGE more pixels on each side."""
    factor = 1 << (RENDER_ZOOM - zoom)
    keep = EDGE * factor
    box = None
    if cell not in region.unobserved:
        reference = region.samples_around(cell, "reference")
        box = lit_box(reference, keep)
    if box is None:
        size = (cell_side(zoom) + 2 * EDGE,) * 2
        return Image.new("RGB", size, tuple(BACKGROUND)), Image.new("L", size)
    pad = margin(zoom)
    lights = region.lights_around(cell, pad)
    evening = region.samples_around(cell, "evening")
    part = render_patch(lights, reference, evening, pad, box)
    # Place the rendered box and its overlap on a dark cell.
    left, top, right, bottom = box
    size = SIDE + 2 * keep
    rgb, off = np.zeros((size, size, 3), "f"), np.zeros((size, size), "f")
    target = np.s_[top : bottom + 2 * keep, left : right + 2 * keep]
    source = np.s_[
        pad - keep : pad + bottom - top + keep, pad - keep : pad + right - left + keep
    ]
    rgb[target], off[target] = part[0][source], part[1][source]
    return to_images(*reduce_light(rgb, off, factor))


def cached_cell(region, cell, zoom):
    """Keep both layers and the overlap for seam checks after a regional restart."""
    path = region.folder / f"{cell[0]}-{cell[1]}-z{zoom}.png"
    if path.exists():
        with Image.open(path) as pair:
            return pair.convert("RGB"), pair.getchannel("A")
    rgb, mask = render_cell(region, cell, zoom)
    # PNG preserves RGB even where the mask is zero.
    pair = Image.merge("RGBA", (*rgb.split(), mask))
    temp = path.with_suffix(".tmp")
    pair.save(temp, format="PNG", compress_level=1)
    temp.replace(path)
    return rgb, mask


def boundary_hashes(layer, cell, side, pad):
    """Hash eight pixels on each side of a shared edge."""
    x, y = cell
    hashes = {}
    for offset in (0, 1):
        edge = pad + offset * side
        vertical = (edge - 8, pad, edge + 8, pad + side)
        horizontal = (pad, edge - 8, pad + side, edge + 8)
        hashes[f"x/{(x + offset) % WORLD_CELLS}/{y}"] = hashlib.sha256(
            layer.crop(vertical).tobytes()
        ).hexdigest()
        hashes[f"y/{x}/{y + offset}"] = hashlib.sha256(
            layer.crop(horizontal).tobytes()
        ).hexdigest()
    return hashes


def render_tile_area(region, cell, zoom, *, checkpoint=False):
    """Crop the two layers after hashing the overlap with neighboring cells."""
    render = cached_cell if checkpoint else render_cell
    image, mask = render(region, cell, zoom)
    side = cell_side(zoom)
    edges = {}
    if cell not in region.unobserved:
        for prefix, layer in (("", image), ("dawn/", mask)):
            for key, digest in boundary_hashes(layer, cell, side, EDGE).items():
                edges[prefix + key] = digest
    box = EDGE, EDGE, EDGE + side, EDGE + side
    return image.crop(box), mask.crop(box), edges
