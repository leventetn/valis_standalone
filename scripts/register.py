"""Step 3. Register with VALIS (rigid, non-rigid, optionally micro) and export the result as point maps.

    python register.py CONFIG.yml [--swap]        (VALIS image)

One VALIS registration per job (two in one process ran out of memory). The config's reference is VALIS' reference, and
the maps VALIS makes accurately are reference -> moving: for every reference position, where it is on the moving image.
That is the map for pulling the moving image onto the reference grid and for moving reference cells onto the moving image.
The other direction, moving -> reference:
    inverse: invert     solved numerically from the first map, in the same job (default)
    inverse: register   a second job, `register.py CONFIG --swap`, with the moving image as VALIS' reference
Stages: rigid (the placement of step 2 handed to VALIS, or VALIS' own feature matches for placement: none), non-rigid
(images of at most valis non_rigid_px, 2000 px by default), and micro if micro_um is set (field pixel size in µm, or
native = the coarser image's pixel).
The config's `valis` block changes the image sizes and the non-rigid method (config.VALIS_DEFAULTS); it is there for
benchmark/, the defaults are what every run so far used. The non-rigid method is used for micro too.

Writes  RUN_DIR/maps/rigid/A_to_B.json                  3 x 3 matrix, µm of A -> µm of B
        RUN_DIR/maps/{nonrigid,micro}/A_to_B.npz         point map on a 5 µm grid (pointmap.py)
        RUN_DIR/maps/{nonrigid,micro}/A_to_B.check.json  VALIS map: map against VALIS at 20,000 random points.
                                                         Inverted map: distance of A_to_B(B_to_A(x)) from x.
                                                         Both check the maps, not the registration.
        RUN_DIR/registration.json (registration_swap.json)  settings, placement check, guard, micro field reached,
                                                         minutes, peak memory, versions
        RUN_DIR/valis/A_to_B/                            VALIS' working folder; can be deleted once the maps exist.
                                                         Its error.csv measures VALIS' own feature matches; with a
                                                         given placement it means nothing.
µm: of the images described in inputs/<name>.json; the offset of a crop is added back. 5 µm between map nodes adds a
median 0.02 µm (p95 0.2 µm) to a micro map (colon 1 -> 2 test), far below the registration error.
"""
import argparse
import json
import os
import resource
import shutil
import sys
import time
import traceback
from importlib.metadata import version

import numpy as np

from config import code_version, load
from images import frame, stain_reference
from place import checked
from pointmap import PointMap, affine_apply

NODE_UM = 5.0        # point-map grid
TILE_PX = 1024       # micro-registration tiles
CHECK_POINTS = 20000


def peak_gb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e9 if sys.platform == "darwin" else peak / 1e6  # macOS: bytes, Linux: kilobytes


def images_of(config):
    """Both images as VALIS sees them: file, pixel -> µm (with the crop offset), size, kind."""
    run_dir = config["run_dir"]
    placement = json.loads((run_dir / "placement.json").read_text())
    images = {}
    for role in ("reference", "moving"):
        f = frame(run_dir, config[role]["name"])
        path, origin, width, height = f["image"], (0, 0), f["width_px"], f["height_px"]
        crop = placement.get("moving_crop") if role == "moving" else None
        index = f.get("channel_index")
        if crop:  # place.write_crop keeps only the registration channel
            path, origin, width, height = crop["image"], crop["origin_px"], crop["width_px"], crop["height_px"]
            index = None if index is None else 0
        u = f["um_per_px"]
        images[role] = dict(name=f["name"], path=path, um=u, kind=f["kind"], channel=f["channel"], channel_index=index,
                            width=width, height=height,
                            px_to_um=np.array([[u, 0, origin[0] * u], [0, u, origin[1] * u], [0, 0, 1.0]]))
    return images, placement


def processors(images, run_dir):
    """H&E against H&E: optical density (VALIS' default). H&E against fluorescence: hematoxylin (valis.histo.Hematoxylin:
    fixed stain matrix, the H&E's measured glass brightness and hematoxylin ceiling) against the nuclear channel."""
    from valis import histo, preprocessing
    brightfield_only = all(image["kind"] == "brightfield" for image in images.values())
    chosen = {}
    for role, image in images.items():
        if image["kind"] == "fluorescence":
            # by position: VALIS matches names fuzzily and falls back to channel 0 when none matches
            chosen[role] = [preprocessing.ChannelGetter, {"channel": image["channel_index"], "adaptive_eq": True}]
        elif brightfield_only:
            chosen[role] = [preprocessing.OD, {"adaptive_eq": False}]
        else:
            glass, h_max = stain_reference(frame(run_dir, image["name"]))
            chosen[role] = [histo.Hematoxylin, {"glass": glass, "h_max": h_max}]
    return chosen


def micro_target(config, images):
    if config["micro_um"] is None:
        return None
    coarsest = max(image["um"] for image in images.values())
    target = coarsest if config["micro_um"] == "native" else float(config["micro_um"])
    if target < coarsest * 0.999:
        raise SystemExit(f"micro_um {target} is finer than the coarser image ({coarsest} µm/px): it would only upsample it")
    return target


class ContiguousFlow:
    """An OpenCV optical flow given contiguous images: VALIS passes array views, which DIS refuses (I0.isContinuous)."""
    def __init__(self, flow):
        self.flow = flow

    def calc(self, fixed, moving, flow):
        return self.flow.calc(np.ascontiguousarray(fixed), np.ascontiguousarray(moving), None)


def non_rigid_registrar(settings, brightfield_only):
    """The VALIS non-rigid registrar of config `valis` (an instance: register_micro of VALIS 1.2.0 fails on class + params).
    RAFT registers RGB by default; against fluorescence it gets the processed images, like the other methods."""
    import cv2
    from valis import non_rigid_registrars
    method = settings["non_rigid"]
    if method == "raft":
        import torch
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))  # env.sh sets 1 thread per library
        return non_rigid_registrars.RAFTWarper(rgb=brightfield_only)
    if method == "elastix":
        if not hasattr(non_rigid_registrars.sitk, "ElastixImageFilter"):
            raise SystemExit("non_rigid elastix needs SimpleITK with Elastix (pip install SimpleITK-SimpleElastix); see benchmark/README.md")
        return non_rigid_registrars.SimpleElastixWarper()
    flow = {"deepflow": cv2.optflow.createOptFlow_DeepFlow, "farneback": cv2.FarnebackOpticalFlow_create,
            "dis": lambda: cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)}[method]()
    flow = flow if method == "deepflow" else ContiguousFlow(flow)  # deepflow exactly as VALIS' default
    return non_rigid_registrars.OpticalFlowWarper(optical_flow_obj=flow, smoothing_method=settings["smoothing"])


def micro_px_for_um(registrar, target_um, reference_um, non_rigid_px):
    """micro_um -> the pixel count VALIS 1.2.0 takes, after the coarse registration.

    VALIS scales the processed reference so that the longest side of its non-rigid mask (the whole image without a mask)
    becomes micro_px long; that scale fixes the field's pixel size, so the same count gives a different resolution
    whenever the mask changes. Mirrors prep_images_for_large_non_rigid_registration, including its limits: no image may
    be smaller than micro_px, nothing finer than the reference's full resolution. Returns (micro_px, predicted µm/px)."""
    from valis import warp_tools
    reference = registrar.get_ref_slide()
    full_per_processed = np.min(reference.slide_dimensions_wh[0] / np.array(reference.processed_img_shape_rc[::-1]))
    mask = reference.non_rigid_reg_mask
    if mask is None:
        longest = np.max(reference.processed_img_shape_rc)
    else:
        mask = mask if isinstance(mask, np.ndarray) else warp_tools.vips2numpy(mask)
        if tuple(mask.shape[:2]) != tuple(reference.reg_img_shape_rc):
            mask = warp_tools.resize_img(mask, reference.reg_img_shape_rc, interp_method="nearest")
        longest = np.max(np.round(warp_tools.xy2bbox(warp_tools.mask2xy(mask))[2:]))
    smallest_image = min(np.max(slide.slide_dimensions_wh[0]) for slide in registrar.slide_dict.values())
    micro_px = int(min(np.ceil(full_per_processed * reference_um / target_um * longest), smallest_image))
    if micro_px <= non_rigid_px:
        raise SystemExit(f"micro_um {target_um} gives {micro_px} px, not more than the {non_rigid_px} px of the non-rigid step")
    return micro_px, float(full_per_processed * reference_um / min(micro_px / longest, full_per_processed))


def extent(image):
    """(x0, y0, x1, y1) in µm: from the left/top edge of the first pixel to the right/bottom edge of the last."""
    (x0, y0), (x1, y1) = affine_apply(image["px_to_um"], [[-0.5, -0.5], [image["width"] - 0.5, image["height"] - 0.5]])
    return x0, y0, x1, y1


def export(function, image, folder, source, target, what="map against VALIS at random points (interpolation)"):
    """Sample function (µm of `source` -> µm of `target`) on a NODE_UM grid over `image`; save map and check."""
    x0, y0, x1, y1 = extent(image)
    nx, ny = int(np.ceil((x1 - x0) / NODE_UM)) + 1, int(np.ceil((y1 - y0) / NODE_UM)) + 1
    xy = np.empty((ny, nx, 2), np.float32)
    for top in range(0, ny, 128):
        ys, xs = np.mgrid[top:min(top + 128, ny), :nx]
        xy[top:top + ys.shape[0]] = function(np.c_[x0 + xs.ravel() * NODE_UM, y0 + ys.ravel() * NODE_UM]).reshape(ys.shape + (2,))
    point_map = PointMap(xy, NODE_UM, (x0, y0), source, target)
    point_map.save(folder / f"{source}_to_{target}.npz")
    probes = np.random.default_rng(0).uniform([x0, y0], [x1, y1], size=(CHECK_POINTS, 2))
    error = np.linalg.norm(point_map(probes) - function(probes), axis=1)
    write_check(folder / f"{source}_to_{target}.check.json", error, what)
    return point_map


def invert(point_map, image, folder):
    """The numerical inverse of point_map over `image` (the target of point_map), saved with its round-trip check."""
    inverse = point_map.inverse(extent(image))
    inverse.save(folder / f"{inverse.source}_to_{inverse.target}.npz")
    x0, y0, x1, y1 = extent(image)
    probes = np.random.default_rng(0).uniform([x0, y0], [x1, y1], size=(CHECK_POINTS, 2))
    error = np.linalg.norm(point_map(inverse(probes)) - probes, axis=1)
    write_check(folder / f"{inverse.source}_to_{inverse.target}.check.json", error,
                "numerical inverse: distance of the forward map of the inverse from the start point. Includes glass; "
                "large values where the forward map folds (no unique inverse)")
    return inverse


def write_check(file, error, what):
    finite = error[np.isfinite(error)]
    summary = dict(what=what, points=len(error), finite=len(finite))
    if len(finite):
        summary.update(median_um=float(np.median(finite)), p95_um=float(np.percentile(finite, 95)), max_um=float(finite.max()))
    file.write_text(json.dumps(summary, indent=2) + "\n")


def run(config, swap, record, record_file):
    from valis import feature_detectors, feature_matcher, histo, registration, warp_tools
    run_dir = config["run_dir"]
    images, placement = images_of(config)
    record["placement_check"] = checked(config, placement)
    fixed_role, other_role = ("moving", "reference") if swap else ("reference", "moving")
    fixed, other = images[fixed_role], images[other_role]
    a, b = fixed["name"], other["name"]
    px_to_um = {a: fixed["px_to_um"], b: other["px_to_um"]}
    work = run_dir / "valis" / f"{a}_to_{b}"
    shutil.rmtree(work, ignore_errors=True)
    (work / "slides").mkdir(parents=True)
    files = {}
    for number, image in enumerate((fixed, other), 1):  # VALIS sorts by file name: the numbers fix the order
        files[image["name"]] = work / "slides" / f"{number}_{image['name']}{'.svs' if image['path'].endswith('.svs') else '.ome.tif'}"
        files[image["name"]].symlink_to(image["path"])

    options = {}
    if placement["method"] != "none":
        given = np.array(placement["reference_um_to_moving_um"])
        given = np.linalg.inv(given) if swap else given  # µm of a -> µm of b
        options = dict(do_rigid={str(files[a]): {"M": np.eye(3)},
                                 str(files[b]): {"M": np.linalg.inv(px_to_um[b]) @ given @ px_to_um[a]}},
                       crop_for_rigid_reg=False, feature_detector_cls=feature_detectors.VggFD, matcher=feature_matcher.Matcher())
        histo.given_rigid(px_to_um, {a: (fixed["width"], fixed["height"]), b: (other["width"], other["height"])}, given, a, b)
    chosen = processors(images, run_dir)
    settings = config["valis"]
    registrar_nr = non_rigid_registrar(settings, all(image["kind"] == "brightfield" for image in images.values()))
    processor_dict = {str(files[a]): chosen[fixed_role], str(files[b]): chosen[other_role]}
    record.update(valis_reference=a, processors={name: dict(name=chosen[role][0].__name__, **chosen[role][1])
                                                 for name, role in ((a, fixed_role), (b, other_role))})

    clock = time.time()
    registrar = registration.Valis(str(work / "slides"), str(work), img_list=[str(files[a]), str(files[b])], imgs_ordered=True,
                                   reference_img_f=str(files[a]), align_to_reference=True,
                                   max_image_dim_px=settings["processed_px"], max_processed_image_dim_px=settings["processed_px"],
                                   max_non_rigid_registration_dim_px=settings["non_rigid_px"], non_rigid_registrar_cls=registrar_nr,
                                   **options)
    _, _, error = registrar.register(processor_dict=processor_dict)
    if error is None:
        raise RuntimeError("VALIS could not register these images")
    error.to_csv(work / "error.csv", index=False)
    slides = {a: registrar.get_slide(str(files[a])), b: registrar.get_slide(str(files[b]))}
    record["minutes"] = {"rigid + non-rigid": (time.time() - clock) / 60,  # VALIS' own clocks: rigid includes reading the images
                         "rigid": (registrar.end_rigid_time - registrar.start_time) / 60,
                         "non-rigid": (registrar.end_non_rigid_time - registrar.end_rigid_time) / 60}

    def valis_map(non_rigid):
        def function(points_um):
            px = affine_apply(np.linalg.inv(px_to_um[a]), points_um)
            return affine_apply(px_to_um[b], slides[a].warp_xy_from_to(px, slides[b], non_rigid=non_rigid))
        return function

    # rigid: a matrix. With a given placement, VALIS must have kept it (gross check only, not accuracy)
    x0, y0, x1, y1 = extent(fixed)
    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) * 0.8 + np.array([x0 + x1, y0 + y1]) * 0.1
    rigid = np.vstack([np.linalg.lstsq(np.c_[corners, np.ones(4)], valis_map(False)(corners), rcond=None)[0].T, [0, 0, 1]])
    if placement["method"] != "none":
        relative = np.linalg.inv(given) @ rigid
        scales = np.linalg.svd(relative[:2, :2])[1]
        guard = dict(relative_scales=scales.tolist(), relative_rotation_deg=float(np.degrees(np.arctan2(relative[1, 0], relative[0, 0]))),
                     max_difference_um=float(np.max(np.linalg.norm(affine_apply(rigid, corners) - affine_apply(given, corners), axis=1))))
        guard["passed"] = bool(np.all(np.abs(scales - 1) < 0.1) and abs(guard["relative_rotation_deg"]) < 5 and guard["max_difference_um"] < 250)
        record["placement_guard"] = guard
        if not guard["passed"]:
            raise RuntimeError(f"VALIS did not keep the given placement (10 % scale, 5 degrees, 250 µm): {guard}")
    (run_dir / "maps" / "rigid").mkdir(parents=True, exist_ok=True)
    matrices = {f"{a}_to_{b}": rigid} if config["inverse"] == "register" else {f"{a}_to_{b}": rigid, f"{b}_to_{a}": np.linalg.inv(rigid)}
    for name, matrix in matrices.items():
        (run_dir / "maps" / "rigid" / f"{name}.json").write_text(json.dumps(dict(matrix_um=matrix.tolist()), indent=2) + "\n")

    clock = time.time()
    folder = run_dir / "maps" / "nonrigid"
    forward = export(valis_map(True), fixed, folder, a, b)
    if config["inverse"] == "invert":
        invert(forward, other, folder)
    record["minutes"]["non-rigid maps"] = (time.time() - clock) / 60
    record_file.write_text(json.dumps(record, indent=2) + "\n")

    target_um = micro_target(config, images)
    if target_um:
        micro_px, predicted = micro_px_for_um(registrar, target_um, fixed["um"], settings["non_rigid_px"])
        print(f"micro: {target_um} µm/px -> micro_px {micro_px} (predicted {predicted:.4f} µm/px)", flush=True)
        clock = time.time()
        threshold = registration.TILER_THRESH_GB
        registration.TILER_THRESH_GB = 0  # tiles for the micro step only
        try:
            registrar.register_micro(max_non_rigid_registration_dim_px=micro_px, reference_img_f=str(files[a]), align_to_reference=True,
                                     tile_wh=TILE_PX, processor_dict=processor_dict, non_rigid_registrar_cls=registrar_nr)
        finally:
            registration.TILER_THRESH_GB = threshold
        registrar.error_df.to_csv(work / "micro_error.csv", index=False)
        record["minutes"]["micro"] = (time.time() - clock) / 60
        # VALIS keeps the tiled field on disk and maps points one by one through libvips (days for a map). Read the
        # moving slide's field once, reduced to 4 pixels per map node, and hand it to VALIS as an array. The reference
        # keeps a disk-backed zero field; check that it is zero, then drop it.
        reference_field = slides[a].fwd_dxdy
        if reference_field is not None:
            largest = max(abs(reference_field.min()), abs(reference_field.max())) if hasattr(reference_field, "width") else np.abs(reference_field).max()
            if largest > 1e-8:
                raise RuntimeError("The reference has a nonzero micro field")
        slides[a].stored_dxdy, slides[a].fwd_dxdy, slides[a].bk_dxdy = False, None, None
        field = slides[b].bk_dxdy
        field_um = registrar.get_aligned_slide_shape(0)[1] * fixed["um"] / field.width
        factor = min(1.0, field_um / (NODE_UM / 4))
        field = warp_tools.vips2numpy(field.resize(factor) * factor if factor < 1 else field)
        slides[b].stored_dxdy, slides[b].bk_dxdy = False, np.array([field[..., 0], field[..., 1]])
        registrar._non_rigid_bbox, registrar._full_displacement_shape_rc = None, np.array(field.shape[:2])
        del field
        record["micro"] = dict(target_um=target_um, micro_px=micro_px, predicted_um=predicted, field_um=float(field_um),
                               exported_field_um=float(field_um / factor))
        clock = time.time()
        folder = run_dir / "maps" / "micro"
        with histo.bilinear_points():
            forward = export(valis_map(True), fixed, folder, a, b)
        if config["inverse"] == "invert":
            invert(forward, other, folder)
        record["minutes"]["micro maps"] = (time.time() - clock) / 60
    registration.kill_jvm()


def main():
    parser = argparse.ArgumentParser(description="Step 3: VALIS registration and point maps")
    parser.add_argument("config")
    parser.add_argument("--swap", action="store_true", help="inverse: register only: the moving image is VALIS' reference")
    args = parser.parse_args()
    config = load(args.config)
    if args.swap and config["inverse"] != "register":
        parser.error("--swap is for inverse: register")
    record_file = config["run_dir"] / f"registration{'_swap' if args.swap else ''}.json"
    if record_file.exists() and json.loads(record_file.read_text()).get("state") == "complete":
        print(f"skip: {record_file} is complete", flush=True)
        return
    import pyvips
    record = dict(state="running", swap=args.swap, inverse=config["inverse"], micro_um=config["micro_um"], node_um=NODE_UM,
                  valis=config["valis"], tile_px=TILE_PX, code_version=code_version(), slurm_job=os.environ.get("SLURM_JOB_ID"),
                  valis_image=os.environ.get("VALIS_IMAGE"), image_file=os.environ.get("APPTAINER_CONTAINER"),
                  versions={**{p: version(p) for p in ("valis-wsi", "numpy", "scipy", "torch")},
                            "libvips": ".".join(str(pyvips.version(i)) for i in range(3))})
    record_file.write_text(json.dumps(record, indent=2) + "\n")
    try:
        run(config, args.swap, record, record_file)
        record["state"] = "complete"
    except BaseException as error:
        record.update(state="failed", error="".join(traceback.format_exception_only(error)).strip())
        raise
    finally:
        record["peak_memory_gb"] = peak_gb()
        record_file.write_text(json.dumps(record, indent=2, default=str) + "\n")
        print(json.dumps(record, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
