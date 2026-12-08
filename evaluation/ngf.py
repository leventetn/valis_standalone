"""Normalised gradient fields: do the structural edges point the same way after registration?

At one scale sigma (µm), with gradients in physical units (intensity per µm, central differences of the smoothed image):
    g_F = grad(G_sigma * F),  g_W = grad(G_sigma * W)
    s(x) = (g_F . g_W + eps^2)^2 / ((|g_F|^2 + eps^2)(|g_W|^2 + eps^2))          (regularised squared-cosine variant)
s = 1 for parallel or antiparallel strong edges (a reversed contrast scores as well as the same contrast), and falls
towards eps^2 / (|g_F|^2 + eps^2) where the moving image has no edge. eps sets how weak gradients behave.
eps = epsilon_fraction x the epsilon_percentile of |g_F| over fixed tissue (fixed image only, once per pair and scale).
Pixel status, decided in this order:
    not_tissue        outside the fixed tissue (not counted)
    fixed_support     smoothing + derivative support not fully valid in the fixed image
    fixed_flat        |g_F| < threshold (default eps): flat reference, nothing to compare
    moving_support    support not fully valid in the warped moving image (lost, reported)
    evaluated         s computed; a weak moving gradient is not a reason to skip a pixel
"""
import math

import numpy as np

from common import gaussian, gaussian_radius, support, tiles

STATUS = ("not_tissue", "fixed_support", "fixed_flat", "moving_support", "evaluated")


def halo(sigma_um, spacing):
    radius = gaussian_radius(sigma_um, spacing)
    return radius[0] + 1, radius[1] + 1  # one more pixel for the central difference


def gradients(image, sigma_um, spacing):
    smooth, _ = gaussian(image, sigma_um, spacing)
    gy, gx = np.gradient(smooth, spacing[0], spacing[1])
    return gy, gx


def epsilon(fixed, fixed_valid, fixed_tissue, spacing, sigma_um, fraction=0.1, percentile=90, tile_px=2048):
    """eps from the fixed image alone, so that it is the same for every registration of the pair."""
    reach, values = halo(sigma_um, spacing), []
    for outer, inner, _ in tiles(fixed.shape, tile_px, reach):
        gy, gx = gradients(fixed[outer], sigma_um, spacing)
        ok = (fixed_tissue[outer] & support(fixed_valid[outer], reach))[inner]
        values.append(np.hypot(gy, gx)[inner][ok])
    values = np.concatenate(values)
    level = float(np.percentile(values, percentile)) if len(values) else 0.0
    return fraction * level if level > 0 else math.nan  # no usable reference gradients


def ngf(fixed, warped, fixed_valid, fixed_tissue, warped_valid, spacing, sigma_um, eps, threshold):
    """A function of one outer tile -> (s, status), for common.run_tiled with halo(sigma_um, spacing)."""
    reach = halo(sigma_um, spacing)

    def compute(outer):
        fy, fx = gradients(fixed[outer], sigma_um, spacing)
        wy, wx = gradients(warped[outer], sigma_um, spacing)
        f2, w2 = fy * fy + fx * fx, wy * wy + wx * wx
        s = (fy * wy + fx * wx + eps ** 2) ** 2 / ((f2 + eps ** 2) * (w2 + eps ** 2))
        status = np.full(s.shape, STATUS.index("evaluated"), np.uint8)
        status[~support(warped_valid[outer], reach)] = STATUS.index("moving_support")
        status[np.sqrt(f2) < threshold] = STATUS.index("fixed_flat")
        status[~support(fixed_valid[outer], reach)] = STATUS.index("fixed_support")
        status[~fixed_tissue[outer]] = STATUS.index("not_tissue")
        s[status != STATUS.index("evaluated")] = np.nan
        return s, status
    return compute
