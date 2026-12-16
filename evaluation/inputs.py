"""Images of a pair on the evaluation grid: structural images, validity, masks, and the warped moving image.

Grid: the fixed (reference) image area-averaged to grid_um (images.read: the finest pyramid level not finer than needed,
then INTER_AREA, which is the anti-aliasing), pixel j centred at µm = (j + 0.5) grid_um - um_per_px / 2 (images.py).
Structural image (nuclear signal made positive in both modalities):
    H&E   hematoxylin optical density against the glass brightness measured on the scan (images.hematoxylin, the same
          definition register.py gives VALIS)
    IF    the registration channel of the run (inputs/<name>.json: the DNA channel, e.g. DAPI_1); never another channel
Normalisation: (signal - p_low) / (p_high - p_low), clipped to [0, 1]; percentiles over valid tissue of the original
(unwarped) image, once per image, so every registration of a pair sees the same intensities.
Acquisition validity: a scan stores a fill value where nothing was imaged (CZI H&E: 255, 255, 255; histo IF: 0).
Connected fill-value regions of at least min_fill_area_um2 are invalid. For H&E the fill rule is only used when the glass
is darker than 245 (otherwise white glass and fill cannot be told apart); near-black H&E pixels (every channel <= 10) are
invalid too. Invalid areas are widened by one grid pixel.
Transformation convention: T maps fixed µm to moving µm (target -> source, the pipeline's reference_to_moving maps), and
W(x) = M(T(x)): bilinear for intensities, nearest neighbour for masks. A warped pixel is valid only when T is finite there
and all four moving pixels of its bilinear support are valid; out-of-bounds pixels are never background.
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage
from scipy.ndimage import map_coordinates
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_holes, remove_small_objects

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import gaussian  # noqa: E402
from images import glass_brightness, grid_to_um, hematoxylin, read  # noqa: E402
from place import rasterize  # noqa: E402
from pointmap import PointMap, affine_apply  # noqa: E402
from qc import maps_of  # noqa: E402

ROWS_PER_CHUNK = 512
BLACK = 10  # H&E pixels with every channel at or below this are not data (one Zeiss H&E scan: a black line along its top edge)


def mounted(frame, mount):
    """A frame whose absolute image path is read through `mount`, a prefix (e.g. /Volumes for a mounted share)."""
    frame = dict(frame)
    if mount and frame["image"].startswith("/"):
        frame["image"] = mount + frame["image"]
    return frame


def structural(frame, grid_um, min_fill_area_um2, glass=None):
    """Raw nuclear signal (float32) and acquisition validity on the grid of this image, plus what was used."""
    image = read(frame, grid_um)
    if frame["kind"] == "brightfield":
        glass = glass if glass is not None else glass_brightness(frame)
        signal = hematoxylin(image, glass)
        fill = (image == 255).all(axis=-1) if glass < 245 else np.zeros(image.shape[:2], bool)
        used = dict(signal="hematoxylin optical density", glass=glass, fill_masked=bool(glass < 245))
    else:
        signal, fill = image.astype(np.float32), image == 0
        used = dict(signal=f"channel {frame['channel']}")
    labels, n = ndimage.label(fill)
    if n:
        sizes = ndimage.sum(fill, labels, np.arange(1, n + 1)) * grid_um ** 2
        fill = np.isin(labels, np.nonzero(sizes >= min_fill_area_um2)[0] + 1)
    if frame["kind"] == "brightfield":
        fill |= image.max(axis=-1) <= BLACK  # no stain is this dark: scan border lines, pen, dust
    valid = ~ndimage.binary_dilation(fill, np.ones((3, 3), bool))
    return signal.astype(np.float32), valid, used


def tissue_mask(signal, valid, spacing, smooth_um, min_object_um2, min_hole_um2, log=False):
    """Otsu threshold of the smoothed nuclear signal inside valid data (clipped at its 99.5th percentile, so a few very
    dark or bright specks cannot move the threshold); objects and holes smaller than the given areas removed.
    log: threshold log(1 + signal), for fluorescence. Hematoxylin OD is a logarithm already; raw DNA intensities span
    orders of magnitude, and linear Otsu then separates dense from sparse nuclei instead of tissue from glass (Orion
    CRC10: 25 % of the slide, Dice 0.62 with the H&E mask moved by the true map; log: 59 %, Dice 0.92)."""
    smooth, _ = gaussian(np.where(valid, signal, 0), smooth_um, spacing)
    smooth = np.log1p(np.maximum(smooth, 0)) if log else smooth
    sample = smooth[valid][:: max(1, int(valid.sum() // 2_000_000))]
    mask = (smooth > threshold_otsu(np.minimum(sample, np.percentile(sample, 99.5)))) & valid
    pixel_um2 = spacing[0] * spacing[1]
    mask = remove_small_objects(mask, max_size=int(min_object_um2 / pixel_um2))
    return remove_small_holes(mask, max_size=int(min_hole_um2 / pixel_um2)) & valid


def rescale(signal, bounds):
    low, high = bounds
    return np.clip((signal - low) / max(high - low, 1e-12), 0, 1).astype(np.float32)


def geojson_masks(file, frame, shape, grid_um, um_per_px=None):
    """QuPath GeoJSON (coordinates = pixel edges of the image it was drawn on) -> {class or name: mask on the grid}."""
    data = json.loads(Path(file).read_text())
    um, shapes = um_per_px or frame["um_per_px"], {}
    for feature in data["features"] if isinstance(data, dict) else data:
        properties = feature.get("properties", {})
        name = properties.get("classification", {}).get("name") or properties.get("name") or "annotation"
        geometry = feature["geometry"]
        for rings in {"Polygon": [geometry["coordinates"]], "MultiPolygon": geometry["coordinates"]}.get(geometry["type"], []):
            shapes.setdefault(str(name), []).append(("keep", [np.array(r, float) * um - frame["um_per_px"] / 2 for r in rings]))
    to_px = np.linalg.inv(grid_to_um(grid_um, frame["um_per_px"]))
    return {name: rasterize(parts, shape, to_px).astype(bool) for name, parts in shapes.items()}


def side(frame, grid_um, settings, masks=None, glass=None, percentiles_from=None):
    """Everything about one image on its own grid: normalised structural image, validity, tissue, optional masks."""
    spacing = (grid_um, grid_um)
    signal, acquisition, used = structural(frame, grid_um, settings["acquisition"]["min_fill_area_um2"], glass)
    masks = masks or {}
    named = {key: geojson_masks(masks[key], frame, signal.shape, grid_um, masks.get("um_per_px"))
             for key in ("tissue", "classes", "artifacts", "fiducials", "regions") if masks.get(key)}
    one = lambda key: np.any(list(named[key].values()), axis=0) if named.get(key) else np.zeros(signal.shape, bool)
    artifacts = one("artifacts")
    if "tissue" in named:
        tissue, used["tissue_mask"] = one("tissue") & acquisition, masks["tissue"]
    else:
        log = frame["kind"] == "fluorescence"
        tissue = tissue_mask(signal, acquisition, spacing, **settings["tissue_mask"], log=log)
        used["tissue_mask"] = dict(automatic=True, **settings["tissue_mask"], log_scale=log)
    if percentiles_from is None:
        reference = tissue & ~artifacts
        bounds = np.percentile(signal[reference], settings["structural"]["percentiles"]) if reference.any() else (0.0, 1.0)
    else:
        bounds = percentiles_from
    used["normalisation"] = [float(b) for b in bounds]
    return dict(frame=frame, image=rescale(signal, bounds), acquisition=acquisition, valid=acquisition & ~artifacts,
                tissue=tissue & ~artifacts, artifacts=artifacts, fiducials=one("fiducials"),
                classes=named.get("classes", {}), regions=named.get("regions", {}), used=used)


def same_image(a, b):
    return all(a.get(k) == b.get(k) for k in ("source", "um_per_px", "source_origin_px", "scene", "channel"))


def transformation(candidate, pair_run, fixed_frame, moving_frame, fixed_extent_um):
    """A candidate registration as T: fixed µm -> moving µm, and a description of what was used."""
    if "stage" in candidate:
        run = Path(candidate.get("run", pair_run))
        config = yaml.safe_load((run / "config.yml").read_text())
        names = {role: config[role]["name"] for role in ("reference", "moving")}
        frames = {role: json.loads((run / "inputs" / f"{name}.json").read_text()) for role, name in names.items()}
        if same_image(frames["reference"], fixed_frame) and same_image(frames["moving"], moving_frame):
            key = f"{names['reference']}_to_{names['moving']}"
        elif same_image(frames["moving"], fixed_frame) and same_image(frames["reference"], moving_frame):
            key = f"{names['moving']}_to_{names['reference']}"
        else:
            raise ValueError(f"{run}: its images are not the images of this pair")
        maps = maps_of(run, names["reference"], names["moving"])
        if candidate["stage"] not in maps or key not in maps[candidate["stage"]]:
            raise ValueError(f"{run}: no {candidate['stage']} map {key}")
        return maps[candidate["stage"]][key], dict(run=str(run), stage=candidate["stage"], map=key)
    if "map" in candidate:
        path, direction = Path(candidate["map"]), candidate.get("direction", "reference_to_moving")
        if path.suffix == ".npz":
            point_map = PointMap.load(path)
            function = point_map if direction == "reference_to_moving" else point_map.inverse(fixed_extent_um)
        else:
            matrix = np.array(json.loads(path.read_text())["matrix_um"])
            matrix = matrix if direction == "reference_to_moving" else np.linalg.inv(matrix)
            function = lambda xy: affine_apply(matrix, xy)
        return function, dict(map=str(path), direction=direction, inverted=direction != "reference_to_moving")
    if "image" in candidate:  # already on the reference: only the pixel-centre convention differs
        offset = (candidate["um_per_px"] - fixed_frame["um_per_px"]) / 2
        return (lambda xy: np.asarray(xy, float) - offset), dict(image=candidate["image"], um_per_px=candidate["um_per_px"])
    raise ValueError(f"candidate needs stage, map or image: {candidate}")


def warp(moving, function, fixed_frame, shape, grid_um):
    """Moving side pulled onto the fixed grid: image (bilinear), validity, and masks (nearest neighbour)."""
    to_um = grid_to_um(grid_um, fixed_frame["um_per_px"])
    to_moving_px = np.linalg.inv(grid_to_um(grid_um, moving["frame"]["um_per_px"]))
    out = dict(image=np.zeros(shape, np.float32), valid=np.zeros(shape, bool), tissue=np.zeros(shape, bool),
               artifacts=np.zeros(shape, bool), fiducials=np.zeros(shape, bool),
               classes={name: np.zeros(shape, bool) for name in moving["classes"]})
    valid_float = moving["valid"].astype(np.float32)
    for top in range(0, shape[0], ROWS_PER_CHUNK):
        rows = np.arange(top, min(top + ROWS_PER_CHUNK, shape[0]))
        ys, xs = np.meshgrid(rows, np.arange(shape[1]), indexing="ij")
        px = affine_apply(to_moving_px, function(affine_apply(to_um, np.c_[xs.ravel(), ys.ravel()])))
        finite = np.isfinite(px).all(axis=1)
        where = np.nan_to_num(px[:, ::-1].T, nan=-10.0)  # (row, col)
        block = lambda a, order: map_coordinates(a, where, order=order, mode="constant", cval=0, prefilter=False).reshape(xs.shape)
        chunk = slice(rows[0], rows[-1] + 1)
        out["image"][chunk] = block(moving["image"], 1)
        out["valid"][chunk] = (block(valid_float, 1) >= 0.999) & finite.reshape(xs.shape)
        for key in ("tissue", "artifacts", "fiducials"):
            out[key][chunk] = block(moving[key].view(np.uint8), 0).astype(bool)
        for name, mask in moving["classes"].items():
            out["classes"][name][chunk] = block(mask.view(np.uint8), 0).astype(bool)
    out["valid"] &= ~out["artifacts"]
    out["tissue"] &= out["valid"]
    out["image"][~out["valid"]] = 0
    return out


def fixed_extent_um(frame):
    return 0.0, 0.0, (frame["width_px"] - 1) * frame["um_per_px"], (frame["height_px"] - 1) * frame["um_per_px"]

