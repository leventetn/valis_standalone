"""Step 2. Coarse placement: where the reference lies on the moving image, as one matrix for VALIS to start from.

    python place.py CONFIG.yml        (VALIS image)

placement: none        nothing to place; VALIS finds the rigid transformation from its own feature matches (H&E -> H&E)
           landmarks   >= 3 point pairs exported from QuPath -> rotation (or mirror), uniform scale and shift, least squares
           search      nuclei of both images correlated at every angle, mirrored or not (16 µm, then 8 µm per pixel)
           polygon     the same search, only inside polygons drawn in QuPath on the moving image; outside them the moving
                       image is set to white (H&E) or black (fluorescence) for registration
Writes  RUN_DIR/placement.json      reference_um_to_moving_um (3 x 3; µm as in images.py), how it was found, and the crop
        RUN_DIR/inputs/<moving>_crop.ome.tif   polygon, or when the placed reference covers less than half of the moving
                                    image (a whole-block H&E against a small section). An integer-pixel window: not resampled.
        RUN_DIR/qc/placement.jpg     left: moving image with the outline of the reference; right: nuclei on the reference
                                    grid, magenta = reference, green = moving (polygon: only inside the polygons).
                                    Always look at it.
Gap: every orientation (90 angles x mirrored or not) gets the correlation of its best position. The gap is the best
correlation minus the best one of a clearly different orientation (other mirroring, or more than 20 degrees away). If it is
below search_min_gap, a completely different placement fits almost as well: placement.json says "ambiguous": true, and
register.py stops until the config says placement_check: confirmed (looked at qc/placement.jpg) or skip.
The gap flags ambiguity; it does not decide correctness. On H&E scans of other block levels than the reference it did not
separate the one right placement (0.034) from the wrong ones (0.005 - 0.06); colon 1 -> 9 was right at 0.051;
an IF and H&E pair of one section had 0.17. It also ignores a second good position at the same angle.
"""
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from config import code_version, load
from images import frame, grid_to_um, match_template, nuclei, read, with_polygons
from polygon import of_moving
from tiffio import write_pyramid

COARSE_UM, FINE_UM = 16.0, 8.0
FINE_SEARCH_UM = 250  # how far the 8 µm search may move away from the 16 µm result


def apply(matrix, xy):
    return np.asarray(xy, float) @ matrix[:2, :2].T + matrix[:2, 2]


def shift(x, y):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1.0]])


def peak(scores):
    """Best score and its position, refined below one pixel by a parabola through the neighbouring scores."""
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    position = [float(x), float(y)]
    for axis, (before, after) in enumerate(((scores[y, x - 1], scores[y, x + 1]) if 0 < x < scores.shape[1] - 1 else (None, None),
                                            (scores[y - 1, x], scores[y + 1, x]) if 0 < y < scores.shape[0] - 1 else (None, None))):
        if before is not None and before - 2 * best + after < 0:
            position[axis] += 0.5 * (before - after) / (before - 2 * best + after)
    return best, position


def describe(matrix):
    determinant = np.linalg.det(matrix[:2, :2])
    return dict(scale=float(np.sqrt(abs(determinant))), mirrored=bool(determinant < 0),
                rotation_deg=float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))))


# --- landmarks
def similarity(source, target):
    """target = s R source + t, least squares; R may be a mirror (Umeyama 1991 without the sign correction)."""
    ms, mt = source.mean(0), target.mean(0)
    u, d, vt = np.linalg.svd((target - mt).T @ (source - ms))
    linear = d.sum() / ((source - ms) ** 2).sum() * (u @ vt)
    return np.vstack([np.c_[linear, mt - linear @ ms], [0, 0, 1]])


def qupath_points(entries, frames):
    """QuPath point exports (TSV, one per image, paired by row order) -> {role: (n, 2) µm}."""
    points = {}
    for role in ("reference", "moving"):
        entry, image_um = entries[role], frames[role]["um_per_px"]
        xy = np.loadtxt(entry["file"], delimiter="\t", skiprows=1, usecols=(0, 1), ndmin=2)
        points[role] = xy * entry.get("um_per_px", image_um) - image_um / 2  # QuPath pixel edges -> µm
    if len(points["reference"]) != len(points["moving"]):
        raise SystemExit(f"{entries['reference']['file']} and {entries['moving']['file']} have different numbers of points")
    return points


def landmarks(config, frames):
    points = qupath_points(config["landmarks"], frames)
    if len(points["reference"]) < 3:
        raise SystemExit(f"Need >= 3 point pairs in the same order, got {len(points['reference'])} and {len(points['moving'])}")
    matrix = similarity(points["reference"], points["moving"])
    residual = np.linalg.norm(apply(matrix, points["reference"]) - points["moving"], axis=1)
    return matrix, dict(points=len(residual), residual_um=residual.round(1).tolist(), rms_um=float(np.sqrt((residual ** 2).mean())),
                        note="Residuals of the fit itself, not an accuracy estimate; validate with other landmarks.")


# --- polygons
def rasterize(shapes, shape, um_to_px):
    """1 inside kept polygons, 0 in their holes, in excluded polygons and elsewhere; um_to_px: 3 x 3 to pixel indices."""
    mask = np.zeros(shape, np.uint8)
    for kind, rings in sorted(shapes, key=lambda s: s[0] == "exclude"):
        for number, ring in enumerate(rings):
            corners = np.round(apply(um_to_px, ring) * 16).astype(np.int32)  # 4 fractional bits
            cv2.fillPoly(mask, [corners], 1 if kind == "keep" and number == 0 else 0, shift=4)
    return mask


# --- search
def density(image, grid_um, blur, shapes=None):
    signal = nuclei(read(image, grid_um))
    if shapes:
        signal *= rasterize(shapes, signal.shape, np.linalg.inv(grid_to_um(grid_um, image["um_per_px"])))
    return cv2.GaussianBlur(signal, (0, 0), blur)


def search(frames, shapes):
    reference, moving = frames["reference"], frames["moving"]
    template, whole = density(reference, COARSE_UM, 2), density(moving, COARSE_UM, 2, shapes)
    for role, signal in (("reference", template), ("moving", whole)):
        if not np.isfinite(signal).all() or signal.std() < 1e-3:
            raise SystemExit(f"search: the {role} nuclei signal at {COARSE_UM} µm is empty or not finite "
                             f"(mean {np.nanmean(signal):.3g}, std {np.nanstd(signal):.3g}, {np.isnan(signal).sum()} NaN)")
    h, w = template.shape
    pad = max(h, w) // 2  # the reference may hang over the edge of the moving image
    padded = cv2.copyMakeBorder(whole, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    def place(mirrored, angle):
        """Best shift for one orientation: (correlation, 3 x 3 reference grid pixel -> moving grid pixel)."""
        turn = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        cos, sin = abs(turn[0, 0]), abs(turn[0, 1])
        size = int(h * sin + w * cos), int(h * cos + w * sin)
        turn[:, 2] += (size[0] / 2 - w / 2, size[1] / 2 - h / 2)
        matrix = np.vstack([turn, [0, 0, 1]])
        if mirrored:
            matrix = matrix @ np.array([[-1, 0, w - 1], [0, 1, 0], [0, 0, 1.0]])
        _, score, _, corner = cv2.minMaxLoc(match_template(padded, cv2.warpAffine(template, matrix[:2], size)))
        return score, shift(corner[0] - pad, corner[1] - pad) @ matrix

    coarse = sorted(((*place(m, a), m, a) for m in (False, True) for a in range(0, 360, 4)), key=lambda r: -r[0])
    _, _, mirrored, angle0 = coarse[0]
    other = next(r for r in coarse if r[2] != mirrored or min(abs(r[3] - angle0), 360 - abs(r[3] - angle0)) > 20)
    score, matrix, angle = max(((*place(mirrored, a), a) for a in range(angle0 - 4, angle0 + 5)), key=lambda r: r[0])
    coarse_um = grid_to_um(COARSE_UM, moving["um_per_px"]) @ matrix @ np.linalg.inv(grid_to_um(COARSE_UM, reference["um_per_px"]))

    # 8 µm: the moving image resampled onto the reference frame (plus a border), small turns and stretches of the reference
    template, fine = density(reference, FINE_UM, 1.5), density(moving, FINE_UM, 1.5, shapes)
    fh, fw = template.shape
    border = int(np.ceil(FINE_SEARCH_UM / FINE_UM))
    window_to_reference_um = grid_to_um(FINE_UM, reference["um_per_px"]) @ shift(-border, -border)
    window_to_moving = np.linalg.inv(grid_to_um(FINE_UM, moving["um_per_px"])) @ coarse_um @ window_to_reference_um
    window = cv2.warpAffine(fine, window_to_moving[:2], (fw + 2 * border, fh + 2 * border), flags=cv2.WARP_INVERSE_MAP)
    best = (-1,)
    for turn in np.arange(-2, 2.01, 0.25):
        for stretch in np.arange(0.95, 1.0501, 0.01):
            about_centre = np.vstack([cv2.getRotationMatrix2D((fw / 2, fh / 2), turn, stretch), [0, 0, 1]])
            fine_score, corner = peak(match_template(window, cv2.warpAffine(template, about_centre[:2], (fw, fh))))
            if fine_score > best[0]:
                best = (fine_score, shift(*corner) @ about_centre, turn, stretch)
    fine_score, fine_matrix, turn, stretch = best
    matrix = coarse_um @ window_to_reference_um @ fine_matrix @ np.linalg.inv(grid_to_um(FINE_UM, reference["um_per_px"]))
    return matrix, dict(correlation=float(score), best_other_orientation=float(other[0]), gap=float(score - other[0]),
                        angle_deg=int(angle % 360), mirrored=bool(mirrored), fine_correlation=float(fine_score),
                        fine_turn_deg=float(turn), fine_stretch=float(round(stretch, 2)))


# --- crop of the moving image for VALIS
def crop_window(matrix, frames, margin_um):
    """Integer pixel window (x0, y0, x1, y1) of the moving image around the placed reference, plus margin_um."""
    reference, moving = frames["reference"], frames["moving"]
    u = reference["um_per_px"]
    corners = apply(matrix, [[-u / 2, -u / 2], [reference["width_px"] * u, -u / 2], [-u / 2, reference["height_px"] * u],
                             [reference["width_px"] * u, reference["height_px"] * u]])
    low = np.floor((corners.min(0) - margin_um) / moving["um_per_px"]).astype(int)
    high = np.ceil((corners.max(0) + margin_um) / moving["um_per_px"]).astype(int) + 1
    size = np.array([moving["width_px"], moving["height_px"]])
    (x0, y0), (x1, y1) = np.clip(low, 0, size), np.clip(high, 0, size)
    return int(x0), int(y0), int(x1), int(y1)


def write_crop(moving, window, shapes, out):
    import pyvips
    x0, y0, x1, y1 = window
    brightfield = moving["kind"] == "brightfield"
    source = pyvips.Image.new_from_file(moving["image"], **({} if brightfield or moving["reader"].startswith("svs") else {"page": moving["channel_index"]}))
    shape = (y1 - y0, x1 - x0, 3) if brightfield else (1, y1 - y0, x1 - x0)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        array = np.lib.format.open_memmap(Path(scratch) / "crop.npy", mode="w+", dtype=np.uint8 if brightfield else np.uint16, shape=shape)
        for top in range(y0, y1, 2048):
            rows = min(2048, y1 - top)
            strip = source.crop(x0, top, x1 - x0, rows)
            strip = np.ndarray((rows, x1 - x0, strip.bands), array.dtype, strip.write_to_memory())
            if shapes:  # full-resolution pixel index of the moving image -> index in this strip
                keep = rasterize(shapes, (rows, x1 - x0), shift(-x0, -top) @ np.diag([1 / moving["um_per_px"]] * 2 + [1]))
                strip = np.where(keep[..., None] == 1, strip, 255 if brightfield else 0)
            if brightfield:
                array[top - y0:top - y0 + rows] = strip[..., :3]
            else:
                array[0, top - y0:top - y0 + rows] = strip[..., 0]
        array.flush()
        partial = Path(scratch) / "crop.ome.tif"
        write_pyramid(partial, array, moving["um_per_px"], None if brightfield else [moving["channel"]])
        del array
        partial.replace(out)


def qc_image(frames, matrix, out, shapes=None):
    reference, moving = frames["reference"], frames["moving"]
    overview = read(moving, COARSE_UM)
    if overview.ndim == 2:
        overview = cv2.cvtColor((nuclei(overview) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    u = reference["um_per_px"]
    outline = apply(matrix, [[-u / 2, -u / 2], [reference["width_px"] * u, -u / 2], [reference["width_px"] * u, reference["height_px"] * u],
                             [-u / 2, reference["height_px"] * u]])
    outline = apply(np.linalg.inv(grid_to_um(COARSE_UM, moving["um_per_px"])), outline)
    overview = cv2.polylines(np.ascontiguousarray(overview), [np.round(outline).astype(np.int32)], True, (0, 0, 0), 3)
    on_reference = nuclei(read(reference, FINE_UM))
    reference_to_moving = np.linalg.inv(grid_to_um(FINE_UM, moving["um_per_px"])) @ matrix @ grid_to_um(FINE_UM, reference["um_per_px"])
    moved = cv2.warpAffine(nuclei(read(with_polygons(moving, shapes), FINE_UM)), reference_to_moving[:2], on_reference.shape[::-1], flags=cv2.WARP_INVERSE_MAP)
    overlay = (np.dstack([on_reference, moved, on_reference]) * 255).astype(np.uint8)
    height = overlay.shape[0]
    overview = cv2.resize(overview, (round(overview.shape[1] * height / overview.shape[0]), height), interpolation=cv2.INTER_AREA)
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), np.hstack([overview, overlay])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])


def checked(config, placement):
    """For register.py: stop on an ambiguous placement unless the config says it was confirmed or the check is skipped.
    Ambiguity is recomputed from the stored gap and the current search_min_gap."""
    gap = placement.get("details", {}).get("gap")
    if gap is not None and gap < config["search_min_gap"] and config["placement_check"] == "stop":
        raise SystemExit(f"Ambiguous placement (gap {placement['details']['gap']:.3f}). Look at "
                         f"{config['run_dir'] / 'qc/placement.jpg'}, then set placement_check: confirmed (or skip) in the config.")
    return config["placement_check"]


def main():
    config = load(sys.argv[1])
    run_dir = config["run_dir"]
    result = run_dir / "placement.json"
    if result.exists():
        print(f"skip: {result} exists", flush=True)
        return
    frames = {role: frame(run_dir, config[role]["name"]) for role in ("reference", "moving")}
    record = dict(method=config["placement"], code_version=code_version())
    if config["placement"] != "none":
        shapes = of_moving(config, frames["moving"])
        if config["placement"] == "landmarks":
            matrix, details = landmarks(config, frames)
        else:
            matrix, details = search(frames, shapes)
        qc_image(frames, matrix, run_dir / "qc" / "placement.jpg", shapes)
        print(json.dumps(details, indent=2), flush=True)
        ambiguous = "gap" in details and details["gap"] < config["search_min_gap"]
        if ambiguous:
            print(f"WARNING: ambiguous placement, gap {details['gap']:.3f} < {config['search_min_gap']}. Look at "
                  f"{run_dir / 'qc/placement.jpg'}; registration needs placement_check: confirmed (or skip).", flush=True)
        window = crop_window(matrix, frames, config["margin_um"])
        moving = frames["moving"]
        record.update(reference_um_to_moving_um=matrix.tolist(), **describe(matrix), ambiguous=ambiguous, details=details)
        if shapes or (window[2] - window[0]) * (window[3] - window[1]) < 0.5 * moving["width_px"] * moving["height_px"]:
            out = run_dir / "inputs" / f"{moving['name']}_crop.ome.tif"
            write_crop(moving, window, shapes, out)
            record["moving_crop"] = dict(image=str(out), origin_px=list(window[:2]), width_px=window[2] - window[0],
                                         height_px=window[3] - window[1], polygon=config["polygon"])
    result.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "details"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
