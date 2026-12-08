"""Shared pieces of the evaluation: physical units, smoothing with tracked support, tiles, statistics, local maps.

spacing = (dy, dx): µm per pixel of the evaluation grid along rows and columns. Every length in a configuration is in µm
and is turned into whole pixels here; the lengths actually used (after rounding) are reported back.
"""
import math

import cv2
import numpy as np
from scipy import ndimage

TRUNCATE = 3.0  # Gaussian kernels end at 3 sigma; their support is a box of that half-width


def pixels(length_um, spacing):
    """A length in µm as whole pixels along y and x (at least 0)."""
    return tuple(max(0, int(round(length_um / s))) for s in spacing)


def gaussian_radius(sigma_um, spacing):
    """Half-width (y, x) in pixels of the support of a Gaussian kernel with sigma in µm."""
    return (0, 0) if sigma_um <= 0 else tuple(math.ceil(TRUNCATE * sigma_um / s) for s in spacing)


def gaussian(image, sigma_um, spacing):
    """Gaussian smoothing with sigma in µm. Returns the smoothed image and the half-width (y, x) in pixels of the
    kernel's support, so that callers can demand fully valid support. sigma 0: no smoothing, support 0."""
    if sigma_um <= 0:
        return image.astype(np.float32, copy=False), (0, 0)
    sy, sx = sigma_um / spacing[0], sigma_um / spacing[1]
    ry, rx = gaussian_radius(sigma_um, spacing)
    smooth = cv2.GaussianBlur(image.astype(np.float32, copy=False), (2 * rx + 1, 2 * ry + 1), sigmaX=sx, sigmaY=sy,
                              borderType=cv2.BORDER_CONSTANT)
    return smooth, (ry, rx)


def support(valid, radius):
    """True where every pixel within the box of half-width radius = (y, x) is valid; outside the array is invalid."""
    if radius == (0, 0):
        return valid.copy()
    size = (2 * radius[0] + 1, 2 * radius[1] + 1)
    return ndimage.minimum_filter(valid.view(np.uint8), size=size, mode="constant", cval=0).astype(bool)


def shifted(image, dy, dx):
    """out[y, x] = image[y + dy, x + dx], 0 where that falls outside."""
    out = np.zeros_like(image)
    h, w = image.shape
    out[max(0, -dy):min(h, h - dy), max(0, -dx):min(w, w - dx)] = image[max(0, dy):min(h, h + dy), max(0, dx):min(w, w + dx)]
    return out


def tiles(shape, core_px, halo):
    """Cover an array with tiles: (outer slices, the core inside the outer tile, the core in the array). Results are taken
    from the core only; the halo (y, x) must be at least the support any computation in the tile needs."""
    for y0 in range(0, shape[0], core_px):
        for x0 in range(0, shape[1], core_px):
            y1, x1 = min(y0 + core_px, shape[0]), min(x0 + core_px, shape[1])
            oy0, ox0 = max(0, y0 - halo[0]), max(0, x0 - halo[1])
            oy1, ox1 = min(shape[0], y1 + halo[0]), min(shape[1], x1 + halo[1])
            yield ((slice(oy0, oy1), slice(ox0, ox1)), (slice(y0 - oy0, y1 - oy0), slice(x0 - ox0, x1 - ox0)),
                   (slice(y0, y1), slice(x0, x1)))


def statistics(values, percentile):
    """Mean, median and one percentile of the finite values; NaN when there are none."""
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0, "mean": math.nan, "median": math.nan, f"p{percentile}": math.nan}
    return {"n": int(len(values)), "mean": float(values.mean()), "median": float(np.median(values)),
            f"p{percentile}": float(np.percentile(values, percentile))}


class Collector:
    """Gathers, tile by tile, the per-pixel values and status counts of one metric by region, and a block-averaged map."""

    def __init__(self, regions, shape, block, statuses):
        self.regions, self.block, self.statuses = regions, block, statuses
        self.values = {name: [] for name in regions}
        self.counts = {name: np.zeros(len(statuses), np.int64) for name in regions}
        self.sums = np.zeros((math.ceil(shape[0] / block), math.ceil(shape[1] / block)))
        self.n = np.zeros_like(self.sums)

    def add(self, values, status, core):
        """values, status: the metric on the core of a tile (values NaN where not evaluated); core: its slices in the
        array. Tile cores are multiples of the block, so a block never straddles two tiles."""
        finite = np.isfinite(values)
        for name, mask in self.regions.items():
            inside = mask[core]
            self.values[name].append(values[inside & finite].astype(np.float32))
            self.counts[name] += np.bincount(status[inside], minlength=len(self.statuses))
        by, bx = core[0].start // self.block, core[1].start // self.block
        h, w = math.ceil(values.shape[0] / self.block), math.ceil(values.shape[1] / self.block)
        for target, source in ((self.sums, np.where(finite, values, 0)), (self.n, finite)):
            padded = np.zeros((h * self.block, w * self.block))
            padded[:values.shape[0], :values.shape[1]] = source
            target[by:by + h, bx:bx + w] += padded.reshape(h, self.block, w, self.block).sum(axis=(1, 3))

    def region_values(self, name):
        return np.concatenate(self.values[name]) if self.values[name] else np.zeros(0, np.float32)

    def status_counts(self, name):
        return {status: int(count) for status, count in zip(self.statuses, self.counts[name])}

    def local_map(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.n > 0, self.sums / self.n, np.nan).astype(np.float32)


def run_tiled(compute, shape, halo, core_px, collector):
    """compute(outer slices) -> (values, status) on that outer tile; the core of every tile goes to the collector."""
    for outer, inner, core in tiles(shape, core_px, halo):
        values, status = compute(outer)
        collector.add(values[inner], status[inner], core)
    return collector
