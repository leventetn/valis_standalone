"""Surface Dice at several tolerances, from the outlines of two masks on the same grid.

SD_tau = (L{p in C_F: d(p, C_W) <= tau} + L{q in C_W: d(q, C_F) <= tau}) / (L(C_F) + L(C_W))

Outlines: marching squares at 0.5 on each mask (skimage.measure.find_contours), cut into pieces of at most piece_px
pixels; each piece counts with its physical length, so the result does not depend on the outline's orientation. The
distance of a piece is the distance from its midpoint to the nearest piece midpoint of the other outline (error at most
half a piece, 0.125 px by default). Distances are computed once and reused for every tolerance.

Censoring: pieces lying in `censor` (acquisition borders, missing data, out-of-bounds warp, crop edges, artifacts,
fiducial holes, widened by censor_um) are dropped from both the numerator and the denominator, and are not used as
targets for the other outline; their length is reported. Masks are never cut to an evaluation region: an outline piece
belongs to a region when its midpoint does.
An established library (e.g. DeepMind surface-distance) was not used because it cannot censor outline pieces.
"""
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure


def outline(mask, spacing, piece_px):
    """Midpoints (row, column; pixel units) and lengths (µm) of the pieces of the mask's outline."""
    midpoints, lengths = [np.zeros((0, 2))], [np.zeros(0)]
    for line in measure.find_contours(np.pad(mask.astype(np.float32), 1), 0.5):
        line = line - 1  # undo the padding
        a, b = line[:-1], line[1:]
        n = np.maximum(1, np.ceil(np.hypot(*(b - a).T) / piece_px)).astype(int)
        k = np.repeat(np.arange(len(a)), n)
        fraction = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[k]
        midpoints.append(a[k] + (b[k] - a[k]) * fraction[:, None])
        lengths.append(np.hypot((b - a)[:, 0] * spacing[0], (b - a)[:, 1] * spacing[1])[k] / n[k])
    return np.concatenate(midpoints), np.concatenate(lengths)


def lookup(mask, midpoints):
    """Value of a mask at the pixel containing each midpoint (midpoints outside the array: nearest edge pixel)."""
    rows = np.clip(np.round(midpoints[:, 0]).astype(int), 0, mask.shape[0] - 1)
    cols = np.clip(np.round(midpoints[:, 1]).astype(int), 0, mask.shape[1] - 1)
    return mask[rows, cols]


def censor_zone(invalid, spacing, censor_um):
    """Invalid pixels and the array border, widened by censor_um."""
    zone = invalid.copy()
    zone[0, :] = zone[-1, :] = zone[:, 0] = zone[:, -1] = True
    radius = [max(1, math.ceil(censor_um / s)) for s in spacing]
    return ndimage.maximum_filter(zone.view(np.uint8), size=(2 * radius[0] + 1, 2 * radius[1] + 1)).astype(bool)


def surface_dice(fixed, warped, invalid, spacing, tolerances_um, censor_um=2.0, holes="keep", piece_px=0.25, regions=None):
    """fixed, warped: bool masks on one grid; invalid: where either image has no usable data. regions: {name: bool mask}
    (default: the whole grid). Returns one record per region and tolerance."""
    if holes == "fill":
        fixed, warped = ndimage.binary_fill_holes(fixed), ndimage.binary_fill_holes(warped)
    regions = regions or {"whole": np.ones(fixed.shape, bool)}
    zone = censor_zone(invalid, spacing, censor_um)
    pieces = {}
    for name, mask in (("fixed", fixed), ("warped", warped)):
        midpoints, lengths = outline(mask, spacing, piece_px)
        pieces[name] = dict(midpoints=midpoints, lengths=lengths, kept=~lookup(zone, midpoints),
                            um=midpoints * np.asarray(spacing))
    for name, other in (("fixed", "warped"), ("warped", "fixed")):
        p, q = pieces[name], pieces[other]
        p["distance"] = np.full(len(p["lengths"]), np.inf)
        if q["kept"].any() and p["kept"].any():
            p["distance"][p["kept"]] = cKDTree(q["um"][q["kept"]]).query(p["um"][p["kept"]])[0]

    records = []
    for region, region_mask in regions.items():
        inside = {name: lookup(region_mask, p["midpoints"]) for name, p in pieces.items()}
        areas = {"fixed": int((fixed & region_mask).sum()), "warped": int((warped & region_mask).sum())}
        used = {name: inside[name] & p["kept"] for name, p in pieces.items()}
        lengths = {name: float(p["lengths"][used[name]].sum()) for name, p in pieces.items()}
        censored = {name: float(p["lengths"][inside[name] & ~p["kept"]].sum()) for name, p in pieces.items()}
        if areas["fixed"] == 0 and areas["warped"] == 0:
            status = "undefined: both masks empty"
        elif areas["fixed"] == 0 or areas["warped"] == 0:
            status = "ok: one mask empty, score 0"
        elif lengths["fixed"] + lengths["warped"] == 0:
            status = "undefined: no outline left after censoring"
        else:
            status = "ok"
        for tau in tolerances_um:
            if status.startswith("undefined"):
                score = math.nan
            elif status.startswith("ok: one mask empty"):
                score = 0.0
            else:
                near = sum(float(p["lengths"][used[name] & (p["distance"] <= tau)].sum()) for name, p in pieces.items())
                score = near / (lengths["fixed"] + lengths["warped"])
            records.append(dict(region=region, config=f"tolerance={tau:g}um", parameters=dict(tolerance_um=tau),
                                score=score, status=status, outline_fixed_um=lengths["fixed"], outline_warped_um=lengths["warped"],
                                censored_fixed_um=censored["fixed"], censored_warped_um=censored["warped"],
                                area_fixed_um2=areas["fixed"] * spacing[0] * spacing[1],
                                area_warped_um2=areas["warped"] * spacing[0] * spacing[1]))
    return records
