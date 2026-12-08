"""Dense MIND descriptors (modality independent neighbourhood descriptor), 2D, eight-neighbourhood variant.

Not MIND-SSC: patches are compared with the patch at the centre shifted by r, for the eight offsets
    R = {(+-d, 0), (0, +-d), (+-d, +-d)}          d in µm, rounded per axis to whole pixels (at least 1)
For an image I:
    D(x, r) = G_sigma_p * (I - I(. + r))^2                       patch distance, Gaussian patch of sigma_p µm
    V(x)    = mean of D over the four axial offsets               local variance estimate
    m(x, r) = exp(-(D(x, r) - min_r' D(x, r')) / max(V(x), variance_floor))
Fixed and warped moving images get the same offsets, patches and channel order (R as listed above). Error per pixel:
    e(x) = mean_r |m_F(x, r) - m_W(x, r)|          0 = identical local structure; lower is better
Pixel status, decided in this order:
    not_tissue        outside the fixed tissue (not counted)
    fixed_support     a shifted patch reaches invalid fixed data
    fixed_flat        V_F < min_variation: no local structure in the reference
    moving_support    a shifted patch reaches invalid warped data (lost, reported)
    moving_flat       V_W < min_variation: flagged, but evaluated (a missing structure should cost)
    evaluated
"""
import numpy as np

from common import gaussian, gaussian_radius, pixels, shifted, support

STATUS = ("not_tissue", "fixed_support", "fixed_flat", "moving_support", "moving_flat", "evaluated")


def offsets(offset_um, spacing):
    dy, dx = (max(1, n) for n in pixels(offset_um, spacing))
    return [(0, dx), (0, -dx), (dy, 0), (-dy, 0), (dy, dx), (dy, -dx), (-dy, dx), (-dy, -dx)]


def halo(offset_um, patch_sigma_um, spacing):
    radius, (dy, dx) = gaussian_radius(patch_sigma_um, spacing), offsets(offset_um, spacing)[4]
    return radius[0] + dy, radius[1] + dx


def used(offset_um, patch_sigma_um, spacing):
    dy, dx = offsets(offset_um, spacing)[4]
    return dict(offset_um=offset_um, offset_used_um=[dy * spacing[0], dx * spacing[1]],
                diagonal_used_um=float(np.hypot(dy * spacing[0], dx * spacing[1])), patch_sigma_um=patch_sigma_um,
                order=["+x", "-x", "+y", "-y", "+y+x", "+y-x", "-y+x", "-y-x"])


def descriptor(image, spacing, offset_um, patch_sigma_um, variance_floor):
    """m (8, h, w) and V (h, w) of one image."""
    distances = np.stack([gaussian((image - shifted(image, dy, dx)) ** 2, patch_sigma_um, spacing)[0]
                          for dy, dx in offsets(offset_um, spacing)])
    variance = distances[:4].mean(axis=0)
    return np.exp(-(distances - distances.min(axis=0)) / np.maximum(variance, variance_floor)), variance


def mind(fixed, warped, fixed_valid, fixed_tissue, warped_valid, spacing, offset_um, patch_sigma_um,
         variance_floor=1e-6, min_variation=1e-4):
    """A function of one outer tile -> (e, status), for common.run_tiled with halo(offset_um, patch_sigma_um, spacing)."""
    reach = halo(offset_um, patch_sigma_um, spacing)

    def compute(outer):
        m_f, v_f = descriptor(fixed[outer], spacing, offset_um, patch_sigma_um, variance_floor)
        m_w, v_w = descriptor(warped[outer], spacing, offset_um, patch_sigma_um, variance_floor)
        error = np.abs(m_f - m_w).mean(axis=0)
        status = np.full(error.shape, STATUS.index("evaluated"), np.uint8)
        status[v_w < min_variation] = STATUS.index("moving_flat")
        status[~support(warped_valid[outer], reach)] = STATUS.index("moving_support")
        status[v_f < min_variation] = STATUS.index("fixed_flat")
        status[~support(fixed_valid[outer], reach)] = STATUS.index("fixed_support")
        status[~fixed_tissue[outer]] = STATUS.index("not_tissue")
        error[status < STATUS.index("moving_flat")] = np.nan
        return error, status
    return compute
