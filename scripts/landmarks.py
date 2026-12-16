"""Step 4a. Automatic landmarks: matching places on both images, found without the registration under test.

    python landmarks.py CONFIG.yml        (VALIS image; needs steps 1 and 2, not step 3)

1. Start: a rotation, scale and shift for the whole pair. Same kind of image: SIFT on 22 µm images (independent of the
   placement); H&E against fluorescence: the placement of step 2 (SIFT cannot match these).
2. A grid of points every 500 µm over the reference tissue. Around each point a patch is searched on the moving image
   (resampled with the start onto the reference grid) by normalised cross-correlation, up to 500 µm away.
3. A match is kept if: correlation >= 0.4; best peak >= 1.2 x the best elsewhere; searching back from the moving image
   returns to the start (within the tier's tolerance); its shift agrees within 50 µm with the kept matches around it.
4. Control: the same search with the moving image shifted by 3 mm. Every match kept there is false.
Tiers   fine     patch 266 µm at 2.77 µm per pixel   (grey image; nuclei signal for H&E against fluorescence)
        coarse   patch 1.06 mm at 11 µm per pixel    (nuclei signal)
Writes  RUN_DIR/qc/landmarks_auto.csv    tier, x/y in µm of reference and moving, ncc, peak ratio, back error
        RUN_DIR/qc/landmarks_auto.json   start transformation, points tried / kept / kept in the control, per tier
Use in qc.py: "agreement with independent patch matching". Both this and VALIS reward image similarity, so the
agreement can be better than the true accuracy; the shift tolerance also drops points where the tissue tears.
Thresholds and tiers are those of our benchmark on serial colon H&E sections (October 2026, not in this repository).
"""
import json
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from config import code_version, load
from images import frame, grid_to_um, match_template, nuclei, read, tissue, with_polygons
from polygon import of_moving

GRID_UM, SEARCH_UM, HALF_PATCH = 500, 500, 48
MIN_NCC, MIN_RATIO = 0.4, 1.2
NEIGHBOUR_RADIUS_UM, NEIGHBOUR_TOL_UM = 1500, 50
CONTROL_SHIFT_UM = 3000
TIERS = {"fine": (2.77, 5.0), "coarse": (11.07, 11.07)}  # grid µm, back-search tolerance µm
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def tier_image(image, grid_um, grey):
    pixels = read(image, grid_um)
    signal = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY) if grey else (nuclei(pixels) * 255).astype(np.uint8)
    return cv2.GaussianBlur(CLAHE.apply(signal), (0, 0), 1.0)


def sift_start(reference, moving):
    """3 x 3, µm of the reference -> µm of the moving image, from SIFT matches at 22 µm per pixel."""
    um, small, found = 22.0, {}, {}
    for name, image in (("reference", reference), ("moving", moving)):
        pixels = read(image, um)
        small[name] = CLAHE.apply(cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY) if pixels.ndim == 3 else (nuclei(pixels) * 255).astype(np.uint8))
        found[name] = cv2.SIFT_create().detectAndCompute(small[name], None)
    (kp_r, de_r), (kp_m, de_m) = found["reference"], found["moving"]
    good = [m for m, n in cv2.BFMatcher(cv2.NORM_L2).knnMatch(de_r, de_m, k=2) if m.distance < 0.75 * n.distance]
    to_um = {name: grid_to_um(um, image["um_per_px"]) for name, image in (("reference", reference), ("moving", moving))}
    points_r = np.float32([kp_r[m.queryIdx].pt for m in good]) @ to_um["reference"][:2, :2].T + to_um["reference"][:2, 2]
    points_m = np.float32([kp_m[m.trainIdx].pt for m in good]) @ to_um["moving"][:2, :2].T + to_um["moving"][:2, 2]
    matrix, inliers = cv2.estimateAffinePartial2D(points_r, points_m, method=cv2.RANSAC, ransacReprojThreshold=200)
    return np.vstack([matrix, [0, 0, 1]]), dict(sift_matches=len(good), agreeing=int(inliers.sum()))


def best_place(scores):
    """Best place (sub-pixel, parabola through the neighbours), its score, and the best score more than 8 px away."""
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    elsewhere = scores.copy()
    cv2.circle(elsewhere, (x, y), 8, -1.0, -1)
    second = cv2.minMaxLoc(elsewhere)[1]
    dx = dy = 0.0
    if 0 < x < scores.shape[1] - 1 and 0 < y < scores.shape[0] - 1:
        left, mid, right, up, down = scores[y, x - 1], scores[y, x], scores[y, x + 1], scores[y - 1, x], scores[y + 1, x]
        if left - 2 * mid + right < 0:
            dx = 0.5 * (left - right) / (left - 2 * mid + right)
        if up - 2 * mid + down < 0:
            dy = 0.5 * (up - down) / (up - 2 * mid + down)
    return x + dx, y + dy, best, second


def search(image_from, image_to, points, reach):
    """For each point (pixel index) of image_from: x, y, score, second score of its patch in image_to."""
    height, width = image_from.shape
    found = np.full((len(points), 4), np.nan)
    for k, (x, y) in enumerate(points):
        if x - HALF_PATCH < 0 or y - HALF_PATCH < 0 or x + HALF_PATCH >= width or y + HALF_PATCH >= height:
            continue
        patch = image_from[y - HALF_PATCH:y + HALF_PATCH + 1, x - HALF_PATCH:x + HALF_PATCH + 1]
        x0, y0 = max(x - HALF_PATCH - reach, 0), max(y - HALF_PATCH - reach, 0)
        window = image_to[y0:y + HALF_PATCH + reach + 1, x0:x + HALF_PATCH + reach + 1]
        if window.shape[0] <= patch.shape[0] or window.shape[1] <= patch.shape[1] or patch.std() < 1:
            continue
        px, py, best, second = best_place(match_template(window, patch))
        found[k] = x0 + px + HALF_PATCH, y0 + py + HALF_PATCH, best, second
    return found


def match(image_r, moving_on_r, mask, grid_um, back_tol_um):
    """Kept matches: grid points of the reference (pixel index) and their place on the resampled moving image."""
    step = GRID_UM / grid_um
    ys, xs = np.mgrid[step / 2:image_r.shape[0]:step, step / 2:image_r.shape[1]:step]
    points = np.c_[xs.ravel(), ys.ravel()].astype(int)
    points = points[mask[points[:, 1], points[:, 0]]]
    reach = int(SEARCH_UM / grid_um)
    forward = search(image_r, moving_on_r, points, reach)
    found = np.isfinite(forward[:, 0])
    start_back = np.round(forward[found, :2]).astype(int)
    back = np.full((len(points), 4), np.nan)
    back[found] = search(moving_on_r, image_r, start_back, reach)
    back_error = np.full(len(points), np.nan)
    back_error[found] = np.linalg.norm(back[found, :2] - points[found] - (forward[found, :2] - start_back), axis=1) * grid_um
    ratio = forward[:, 2] / np.maximum(forward[:, 3], 1e-3)
    passed = found & (forward[:, 2] >= MIN_NCC) & (ratio >= MIN_RATIO) & (back_error <= back_tol_um)
    shift_um, where_um = (forward[:, :2] - points) * grid_um, points * grid_um
    kept = np.zeros(len(points), bool)
    if passed.sum() >= 3:
        tree = cKDTree(where_um[passed])
        for k in np.flatnonzero(passed):
            around = np.flatnonzero(passed)[tree.query_ball_point(where_um[k], NEIGHBOUR_RADIUS_UM)]
            around = around[around != k]
            kept[k] = len(around) >= 2 and np.linalg.norm(shift_um[k] - np.median(shift_um[around], axis=0)) <= NEIGHBOUR_TOL_UM
    table = pd.DataFrame(dict(x_px=points[kept, 0], y_px=points[kept, 1], xm_px=forward[kept, 0], ym_px=forward[kept, 1],
                              ncc=forward[kept, 2], peak_ratio=ratio[kept], back_error_um=back_error[kept]))
    return table, len(points)


def main():
    config = load(sys.argv[1])
    run_dir = config["run_dir"]
    out = run_dir / "qc" / "landmarks_auto.csv"
    if out.exists():
        print(f"skip: {out} exists", flush=True)
        return
    reference, moving = frame(run_dir, config["reference"]["name"]), frame(run_dir, config["moving"]["name"])
    moving = with_polygons(moving, of_moving(config, moving))  # placement polygon: no other sample's tissue to match
    placement = json.loads((run_dir / "placement.json").read_text())
    if reference["kind"] == moving["kind"]:
        start, how = sift_start(reference, moving)
        how["start"] = "SIFT"
    elif "reference_um_to_moving_um" in placement:
        start, how = np.array(placement["reference_um_to_moving_um"]), dict(start=f"placement ({placement['method']})")
    else:
        raise SystemExit("H&E against fluorescence needs a placement (step 2) as the start for automatic landmarks")
    summary = dict(start_matrix_um=start.tolist(), **how, code_version=code_version())
    tables = []
    for tier, (grid_um, back_tol_um) in TIERS.items():
        grey = tier == "fine" and reference["kind"] == moving["kind"] == "brightfield"
        image_r, image_m = tier_image(reference, grid_um, grey), tier_image(moving, grid_um, grey)
        mask = tissue(nuclei(read(reference, grid_um)), grid_um)
        r_to_m_px = np.linalg.inv(grid_to_um(grid_um, moving["um_per_px"])) @ start @ grid_to_um(grid_um, reference["um_per_px"])
        moving_on_r = cv2.warpAffine(image_m, r_to_m_px[:2], image_r.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderValue=int(np.median(image_m[:50, :50])))
        table, tried = match(image_r, moving_on_r, mask, grid_um, back_tol_um)
        shift = int(CONTROL_SHIFT_UM / grid_um)
        control, _ = match(image_r, np.roll(moving_on_r, (shift, shift), axis=(0, 1)), mask, grid_um, back_tol_um)
        to_um = grid_to_um(grid_um, reference["um_per_px"])
        r_um = table[["x_px", "y_px"]].to_numpy() @ to_um[:2, :2].T + to_um[:2, 2]
        m_um = table[["xm_px", "ym_px"]].to_numpy() @ (start @ to_um)[:2, :2].T + (start @ to_um)[:2, 2]
        tables.append(pd.DataFrame(dict(tier=tier, x_reference_um=r_um[:, 0], y_reference_um=r_um[:, 1], x_moving_um=m_um[:, 0],
                                        y_moving_um=m_um[:, 1], ncc=table["ncc"], peak_ratio=table["peak_ratio"],
                                        back_error_um=table["back_error_um"])))
        summary[tier] = dict(grid_um=grid_um, tried=tried, kept=len(table), kept_in_control=len(control))
        print(f"{tier}: {tried} grid points, {len(table)} kept, {len(control)} kept in the control (false)", flush=True)
    out.parent.mkdir(exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(out, index=False)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
