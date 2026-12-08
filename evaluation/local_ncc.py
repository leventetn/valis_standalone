"""Multiscale local normalised cross-correlation (signed Pearson r in windows on a fixed lattice).

For one scale sigma: F_s = G_sigma * F, W_s = G_sigma * W, then in every window of width w (default max(64, 6 sigma) µm),
centred on a lattice with a stride of about w / 4:
    r = Cov(F_s, W_s) / sqrt(Var(F_s) Var(W_s))      over the samples valid in both
Samples: fixed tissue, with the whole Gaussian support valid in the fixed image (fixed samples), and additionally in the
warped moving image (shared samples). Window status, decided in this order:
    not_tissue           centre outside the fixed tissue (not counted)
    fixed_support        fixed samples < min_valid_fraction of the window
    fixed_variance       Var(F_s) over the fixed samples < min_fixed_variance (no texture to compare)
    moving_support       shared samples < min_valid_fraction: lost because the warped image has no data there
    moving_degenerate    Var(W_s) < moving_variance_floor: r is set to 0 and the window is flagged
    evaluated            r computed
The first three depend on the fixed image only, so the lattice and the eligible windows are the same for every
registration of a pair. No shift is searched: the supplied alignment is evaluated as it is.
"""
import math

import numpy as np

from common import gaussian, gaussian_radius, pixels, support, tiles

STATUS = ("not_tissue", "fixed_support", "fixed_variance", "moving_support", "moving_degenerate", "evaluated")


def geometry(sigma_um, spacing, min_window_um, window_per_sigma, stride_fraction):
    """Window half-width and stride in pixels (y, x), and the physical sizes they amount to."""
    width_um = max(min_window_um, window_per_sigma * sigma_um)
    half = pixels(width_um / 2, spacing)
    stride = tuple(max(1, n) for n in pixels(width_um * stride_fraction, spacing))
    used = dict(sigma_um=sigma_um, window_um=[(2 * h + 1) * s for h, s in zip(half, spacing)],
                stride_um=[n * s for n, s in zip(stride, spacing)])
    return half, stride, used


def window_sums(values, centres, half):
    """Sum of values over the box of half-width `half` around each centre (row, col), via an integral image."""
    integral = np.zeros((values.shape[0] + 1, values.shape[1] + 1))
    integral[1:, 1:] = values.astype(np.float64).cumsum(0).cumsum(1)
    y0 = np.clip(centres[:, 0] - half[0], 0, values.shape[0])
    y1 = np.clip(centres[:, 0] + half[0] + 1, 0, values.shape[0])
    x0 = np.clip(centres[:, 1] - half[1], 0, values.shape[1])
    x1 = np.clip(centres[:, 1] + half[1] + 1, 0, values.shape[1])
    return integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]


def local_ncc(fixed, warped, fixed_valid, fixed_tissue, warped_valid, spacing, sigma_um, min_window_um=64,
              window_per_sigma=6, stride_fraction=0.25, min_valid_fraction=0.9, min_fixed_variance=1e-4,
              moving_variance_floor=1e-8, tile_px=2048):
    """Returns (r on the lattice, status code on the lattice, lattice origin and step in pixels, parameters used)."""
    half, stride, used = geometry(sigma_um, spacing, min_window_um, window_per_sigma, stride_fraction)
    rows = np.arange(stride[0] // 2, fixed.shape[0], stride[0])
    cols = np.arange(stride[1] // 2, fixed.shape[1], stride[1])
    r = np.full((len(rows), len(cols)), np.nan, np.float32)
    status = np.zeros((len(rows), len(cols)), np.uint8)
    area = (2 * half[0] + 1) * (2 * half[1] + 1)
    core = max(stride) * max(1, tile_px // max(stride))  # whole lattice cells per tile
    radius = gaussian_radius(sigma_um, spacing)
    halo = (half[0] + radius[0] + 1, half[1] + radius[1] + 1)  # every sample of a core window, with its own support
    for outer, _, global_core in tiles(fixed.shape, core, halo):
        in_core = lambda c, s: (c >= s.start) & (c < s.stop)
        tile_rows, tile_cols = np.nonzero(in_core(rows, global_core[0]))[0], np.nonzero(in_core(cols, global_core[1]))[0]
        if not len(tile_rows) or not len(tile_cols):
            continue
        f, _ = gaussian(fixed[outer], sigma_um, spacing)
        w, _ = gaussian(warped[outer], sigma_um, spacing)
        f_samples = fixed_tissue[outer] & support(fixed_valid[outer], radius)
        shared = f_samples & support(warped_valid[outer], radius)
        grid_r, grid_c = np.meshgrid(tile_rows, tile_cols, indexing="ij")
        centres = np.c_[rows[grid_r.ravel()] - outer[0].start, cols[grid_c.ravel()] - outer[1].start]
        tissue_centre = fixed_tissue[outer][centres[:, 0], centres[:, 1]]

        n_f = window_sums(f_samples, centres, half)
        mean_f = window_sums(f * f_samples, centres, half) / np.maximum(n_f, 1)
        var_f = window_sums(f * f * f_samples, centres, half) / np.maximum(n_f, 1) - mean_f ** 2
        n = window_sums(shared, centres, half)
        s = {name: window_sums(v * shared, centres, half) / np.maximum(n, 1)
             for name, v in (("f", f), ("w", w), ("ff", f * f), ("ww", w * w), ("fw", f * w))}
        cov = s["fw"] - s["f"] * s["w"]
        var_fs, var_ws = s["ff"] - s["f"] ** 2, s["ww"] - s["w"] ** 2

        code = np.full(len(centres), STATUS.index("evaluated"), np.uint8)
        code[var_ws < moving_variance_floor] = STATUS.index("moving_degenerate")
        code[n < min_valid_fraction * area] = STATUS.index("moving_support")
        code[var_f < min_fixed_variance] = STATUS.index("fixed_variance")
        code[n_f < min_valid_fraction * area] = STATUS.index("fixed_support")
        code[~tissue_centre] = STATUS.index("not_tissue")
        with np.errstate(invalid="ignore", divide="ignore"):
            value = np.clip(cov / np.sqrt(np.maximum(var_fs, 0) * np.maximum(var_ws, 0)), -1, 1)
        value[code == STATUS.index("moving_degenerate")] = 0.0
        value[code < STATUS.index("moving_degenerate")] = np.nan
        r[grid_r, grid_c] = value.reshape(grid_r.shape)
        status[grid_r, grid_c] = code.reshape(grid_r.shape)
    lattice = dict(first_px=[int(stride[0] // 2), int(stride[1] // 2)], step_px=list(stride))
    return r, status, lattice, used


def summarise(r, status, region_at_centres, percentile=10):
    """Statistics of one region over the lattice: r of the evaluated windows (degenerate ones count with r = 0)."""
    inside = region_at_centres & (status != STATUS.index("not_tissue"))
    counts = {f"windows_{name}": int((inside & (status == code)).sum()) for code, name in enumerate(STATUS) if code}
    eligible = inside & (status >= STATUS.index("moving_support"))
    evaluated = inside & (status >= STATUS.index("moving_degenerate"))
    values = r[evaluated]
    record = dict(counts, windows_in_tissue=int(inside.sum()), windows_eligible=int(eligible.sum()),
                  windows_evaluated=int(evaluated.sum()),
                  evaluated_fraction_of_tissue_windows=float(evaluated.sum() / inside.sum()) if inside.sum() else math.nan)
    if len(values):
        record.update(mean=float(values.mean()), median=float(np.median(values)),
                      **{f"p{percentile}": float(np.percentile(values, percentile))}, status="ok")
    else:
        record.update(mean=math.nan, median=math.nan, **{f"p{percentile}": math.nan},
                      status="undefined: no eligible window" if not eligible.sum() else "undefined: every eligible window lost to moving support")
    return record
