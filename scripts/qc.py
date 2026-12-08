"""Step 4b. How good is the registration, and where is it bad?

    python qc.py CONFIG.yml        (VALIS image; after register.py and landmarks.py)

For every stage (rigid, nonrigid, micro) and both map directions:
1. Landmark error: |map(point on one image) - matching point on the other|, in µm.
     auto     qc/landmarks_auto.csv (landmarks.py): agreement with independent patch matching; can be optimistic.
              The coarse tier matches on an 11 µm grid: it cannot resolve errors below ~5 µm and only shows gross
              failures (colon 1 -> 2: ~7.5 µm at every non-rigid stage). The fine tier (2.77 µm grid) is the useful one.
     manual   validation_landmarks in the config (QuPath points never used for the placement): the accuracy measure
2. Folds: nodes of the reference -> moving map whose Jacobian determinant is <= 0 (the map turns tissue inside out),
   and the round trip moving -> reference -> moving, both only on tissue.
   Beyond rigid: how far the non-rigid and micro maps move tissue away from the rigid map (p99, max); with same_section
   a warning above BEYOND_RIGID_WARN_UM. Needs no landmarks, so it also covers tissue without them.
3. Pictures: nuclei of the reference (magenta) and of the moving image pulled onto the reference with the map (green);
   white = both. Overview with the folds in yellow, and 9 crops at full resolution spread over the tissue.
placement: polygon: the moving image is blank outside the polygons here too (polygon.py), so the round trip, the
pictures and (landmarks.py) the automatic landmarks see only the registered sample, not other tissue on the slide.
Writes  RUN_DIR/qc/landmark_errors.csv     every landmark, stage and direction
        RUN_DIR/qc/summary.csv             per source, tier, stage, direction: n, median, p90, % within 5 µm; folds
        RUN_DIR/qc/overview_<stage>.jpg, RUN_DIR/qc/crops_<stage>.jpg
"""
import json
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from config import load
from images import frame, grid_to_um, nuclei, read, region, tissue, with_polygons
from place import qupath_points
from polygon import of_moving
from pointmap import PointMap, affine_apply

OVERVIEW_UM = 8.0
CROP_UM = 160   # width of a full-resolution crop
STAGES = ("rigid", "nonrigid", "micro", "chain")
# same_section: true only. On one IF-then-H&E section, the landmarks fit one affine map to 18 µm median, 42 µm
# max, and the failed non-rigid map moved 1 % of the tissue more than 442 µm from the rigid map. Serial sections really
# move this much (colon 1 -> 2, a good registration: 267 µm), so they get the numbers but no warning.
BEYOND_RIGID_WARN_UM = 100


def maps_of(run_dir, a, b):
    """{stage: {direction: function µm -> µm}} for the stages that exist."""
    found = {}
    for stage in STAGES:
        maps = {}
        for source, target in ((a, b), (b, a)):
            key = f"{source}_to_{target}"
            if stage == "rigid" and (run_dir / "maps/rigid" / f"{key}.json").exists():
                matrix = np.array(json.loads((run_dir / "maps/rigid" / f"{key}.json").read_text())["matrix_um"])
                maps[key] = lambda xy, m=matrix: affine_apply(m, xy)
            elif (run_dir / "maps" / stage / f"{key}.npz").exists():
                maps[key] = PointMap.load(run_dir / "maps" / stage / f"{key}.npz")
        if maps:
            found[stage] = maps
    return found


def landmark_table(config, frames):
    run_dir, tables = config["run_dir"], []
    auto = run_dir / "qc" / "landmarks_auto.csv"
    if auto.exists():
        table = pd.read_csv(auto)[["tier", "x_reference_um", "y_reference_um", "x_moving_um", "y_moving_um"]]
        tables.append(table.assign(source="auto"))
    if config["validation_landmarks"]:
        points = qupath_points(config["validation_landmarks"], frames)
        tables.append(pd.DataFrame(dict(source="manual", tier="manual", x_reference_um=points["reference"][:, 0],
                                        y_reference_um=points["reference"][:, 1], x_moving_um=points["moving"][:, 0],
                                        y_moving_um=points["moving"][:, 1])))
    return pd.concat(tables, ignore_index=True) if tables else None


def landmark_errors(table, maps, a, b):
    rows = []
    on_a, on_b = table[["x_reference_um", "y_reference_um"]].to_numpy(), table[["x_moving_um", "y_moving_um"]].to_numpy()
    for stage, functions in maps.items():
        for key, function in functions.items():
            start, goal = (on_a, on_b) if key == f"{a}_to_{b}" else (on_b, on_a)
            rows.append(table[["source", "tier"]].assign(stage=stage, direction=key, error_um=np.linalg.norm(function(start) - goal, axis=1)))
    errors = pd.concat(rows, ignore_index=True)
    summary = errors.groupby(["source", "tier", "stage", "direction"], sort=False)["error_um"].agg(
        n="count", median_um="median", p90_um=lambda e: e.quantile(0.9), within_5um_percent=lambda e: 100 * (e <= 5).mean())
    return errors, summary.reset_index()


def tissue_nodes(point_map, mask, mask_um, reference_um):
    """Which map nodes lie on reference tissue, and their row/column on the tissue-mask grid."""
    to_mask = np.linalg.inv(grid_to_um(mask_um, reference_um))
    rc = np.round(affine_apply(to_mask, point_map.nodes())[:, ::-1]).astype(int)
    inside = (rc >= 0).all(1) & (rc < mask.shape).all(1)
    on_tissue = np.zeros(len(rc), bool)
    on_tissue[inside] = mask[rc[inside, 0], rc[inside, 1]]
    return on_tissue, rc


def folds(point_map, on_tissue, rc, mask_shape):
    """Fraction of tissue nodes where the map folds, and the fold mask on the tissue-mask grid."""
    dx_dcol = np.gradient(point_map.xy.astype(float), axis=1)
    dx_drow = np.gradient(point_map.xy.astype(float), axis=0)
    determinant = dx_dcol[..., 0] * dx_drow[..., 1] - dx_dcol[..., 1] * dx_drow[..., 0]
    determinant *= np.sign(np.linalg.det(point_map.fit_affine()[:2, :2]))  # mirrored sections: negative everywhere
    folded = on_tissue & ~(determinant.ravel() > 0)
    fold_mask = np.zeros(mask_shape, bool)
    fold_mask[rc[folded, 0], rc[folded, 1]] = True
    return float(folded.sum() / max(on_tissue.sum(), 1)), fold_mask


def beyond_rigid(point_map, rigid, on_tissue):
    """How far the map moves tissue nodes away from where the rigid map puts them, in µm (p99, max)."""
    nodes = point_map.nodes()[on_tissue]
    distance = np.linalg.norm(point_map(nodes) - rigid(nodes), axis=1)
    distance = distance[np.isfinite(distance)]
    return float(np.percentile(distance, 99)), float(distance.max())


def pull(function, moving, shape, to_reference_um, moving_signal, moving_grid_um):
    """Moving signal (on a moving_grid_um grid) pulled onto a reference grid of `shape` (pixel -> µm: to_reference_um)."""
    rows, cols = np.mgrid[:shape[0], :shape[1]]
    on_moving = function(affine_apply(to_reference_um, np.c_[cols.ravel(), rows.ravel()]))
    index = affine_apply(np.linalg.inv(grid_to_um(moving_grid_um, moving["um_per_px"])), on_moving)
    return map_coordinates(moving_signal, [index[:, 1], index[:, 0]], order=1, cval=0).reshape(shape)


def crops(function, reference, moving, centres_um, out):
    """3 x 3 full-resolution crops: magenta reference nuclei, green moving nuclei pulled with the map."""
    panels = []
    for cx, cy in centres_um:
        u = reference["um_per_px"]
        size = int(CROP_UM / u)
        x0, y0 = int(cx / u) - size // 2, int(cy / u) - size // 2
        pixels, (x0, y0) = region(reference, x0, y0, size, size)
        if pixels is None:
            continue
        signal_r = nuclei(pixels)
        rows, cols = np.mgrid[:signal_r.shape[0], :signal_r.shape[1]]
        on_moving = function(np.c_[(cols.ravel() + x0) * u, (rows.ravel() + y0) * u]) / moving["um_per_px"]
        moved = np.zeros(signal_r.size, np.float32)
        finite = np.isfinite(on_moving).all(1)
        if finite.any():
            (mx0, my0), (mx1, my1) = np.floor(on_moving[finite].min(0)) - 2, np.ceil(on_moving[finite].max(0)) + 2
            source, (mx0, my0) = region(moving, mx0, my0, mx1 - mx0, my1 - my0)
            if source is not None:
                moved[finite] = map_coordinates(nuclei(source), [on_moving[finite, 1] - my0, on_moving[finite, 0] - mx0], order=1, cval=0)
        panel = (np.dstack([signal_r, moved.reshape(signal_r.shape), signal_r]) * 255).astype(np.uint8)
        panel = cv2.resize(panel, (400, 400), interpolation=cv2.INTER_AREA)
        cv2.putText(panel, f"x {cx:.0f}, y {cy:.0f} um", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        panels.append(panel)
    panels += [np.zeros((400, 400, 3), np.uint8)] * (9 - len(panels))
    grid = np.vstack([np.hstack(panels[i:i + 3]) for i in (0, 3, 6)])
    cv2.imwrite(str(out), grid[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])


def crop_centres(mask, mask_um, reference_um):
    """One tissue position near the middle of each cell of a 3 x 3 grid over the tissue."""
    rows, cols = np.nonzero(mask)
    centres = []
    for gy in range(3):
        for gx in range(3):
            target = np.array([cols.min() + (gx + 0.5) * np.ptp(cols) / 3, rows.min() + (gy + 0.5) * np.ptp(rows) / 3])
            nearest = np.argmin((cols - target[0]) ** 2 + (rows - target[1]) ** 2)
            centres.append(affine_apply(grid_to_um(mask_um, reference_um), [[cols[nearest], rows[nearest]]])[0])
    return centres


def main():
    config = load(sys.argv[1])
    run_dir = config["run_dir"]
    frames = {role: frame(run_dir, config[role]["name"]) for role in ("reference", "moving")}
    frames["moving"] = with_polygons(frames["moving"], of_moving(config, frames["moving"]))
    reference, moving = frames["reference"], frames["moving"]
    a, b = reference["name"], moving["name"]
    maps = maps_of(run_dir, a, b)
    qc = run_dir / "qc"
    qc.mkdir(exist_ok=True)

    table = landmark_table(config, frames)
    summary = pd.DataFrame()
    if table is not None:
        errors, summary = landmark_errors(table, maps, a, b)
        errors.to_csv(qc / "landmark_errors.csv", index=False)

    signal_r = nuclei(read(reference, OVERVIEW_UM))
    signal_m = nuclei(read(moving, OVERVIEW_UM))
    mask_r = tissue(signal_r, OVERVIEW_UM)
    mask_m = tissue(signal_m, OVERVIEW_UM)
    to_r_um = grid_to_um(OVERVIEW_UM, reference["um_per_px"])
    centres = crop_centres(mask_r, OVERVIEW_UM, reference["um_per_px"])
    fold_rows, warnings = [], []
    rigid = maps.get("rigid", {}).get(f"{a}_to_{b}")
    for stage, functions in maps.items():
        forward, backward = functions.get(f"{a}_to_{b}"), functions.get(f"{b}_to_{a}")
        moved = pull(forward, moving, signal_r.shape, to_r_um, signal_m, OVERVIEW_UM)
        overview = (np.dstack([signal_r, moved, signal_r]) * 255).astype(np.uint8)
        row = dict(stage=stage)
        if isinstance(forward, PointMap):
            on_tissue, rc = tissue_nodes(forward, mask_r, OVERVIEW_UM, reference["um_per_px"])
            row["folded_tissue_percent"], fold_mask = folds(forward, on_tissue, rc, mask_r.shape)
            row["folded_tissue_percent"] *= 100
            overview[cv2.dilate(fold_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (255, 255, 0)
            if rigid is not None:
                row["beyond_rigid_tissue_p99_um"], row["beyond_rigid_tissue_max_um"] = beyond_rigid(forward, rigid, on_tissue)
                if config["same_section"] and row["beyond_rigid_tissue_p99_um"] > BEYOND_RIGID_WARN_UM:
                    warnings.append(f"{stage}: 1 % of the tissue is moved more than {row['beyond_rigid_tissue_p99_um']:.0f} µm "
                                    f"away from the rigid map (warning above {BEYOND_RIGID_WARN_UM} µm); look at crops_{stage}.jpg")
        if forward is not None and backward is not None:
            rows, cols = np.nonzero(mask_m)
            pick = np.random.default_rng(0).choice(len(rows), min(20000, len(rows)), replace=False)
            start = affine_apply(grid_to_um(OVERVIEW_UM, moving["um_per_px"]), np.c_[cols[pick], rows[pick]])
            trip = np.linalg.norm(forward(backward(start)) - start, axis=1)
            trip = trip[np.isfinite(trip)]
            row.update(round_trip_tissue_median_um=float(np.median(trip)), round_trip_tissue_p95_um=float(np.percentile(trip, 95)))
        fold_rows.append(row)
        cv2.imwrite(str(qc / f"overview_{stage}.jpg"), overview[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        crops(forward, reference, moving, centres, qc / f"crops_{stage}.jpg")
        print(f"{stage}: pictures written", flush=True)

    folds_table = pd.DataFrame(fold_rows)
    summary = summary.merge(folds_table, on="stage", how="left") if len(summary) else folds_table
    summary.to_csv(qc / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(2).to_string(index=False))
    for warning in warnings:
        print("WARNING", warning, flush=True)


if __name__ == "__main__":
    main()
