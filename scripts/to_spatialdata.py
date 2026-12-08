"""Step 5. The moving image pulled onto the reference pixel grid and written as SpatialData.

    python to_spatialdata.py CONFIG.yml        (valis_pipeline_spatialdata environment; after register.py or chain.py)

Image: every output pixel is placed on the reference, sent through the reference -> moving map, and the moving image is
sampled there bilinearly, from the pyramid level closest to but not coarser than the output pixel (no aliasing).
Outside the moving image: white (H&E) or 0 (fluorescence); with placement: polygon also outside its polygons (polygon.py),
so other samples on the same slide are not carried over. SpatialData cannot store a non-rigid transformation, so the
pixels are moved.
Moving store (histo or Xenium as the moving image), moving_elements: true: its shapes and points go through the
moving -> reference map (vertex by vertex, transcript by transcript), its labels are pulled like the image but with the
nearest label (ids stay intact), and its tables are re-linked. They get the prefix <moving>_.
Map:   spatialdata_stage (chain | micro | nonrigid | rigid); default the finest that exists.
Grid:  the reference pixels, i.e. the 'global' frame of a histo or Xenium store (Identity). output_um = reference pixel / N
       gives N x N image pixels per reference pixel (Scale 1/N); shapes, points and labels stay on the reference pixels.
spatialdata_mode
    copy       reference with a store (histo, Xenium): a copy of it plus the new elements. Otherwise: a new store with the
               reference image and the new elements.
    separate   a new store with only the new elements; read it next to the reference store and combine in memory
    original   reference with a store only: the new elements are added to that store; refuses existing names
    none       only the OME-TIFF and provenance.json, without spatialdata (for a pipeline that writes its own store)
Writes  RUN_DIR/spatialdata/<config name>.zarr            (copy, separate)
        RUN_DIR/spatialdata/<moving>_on_<reference>.ome.tif   the moved image as a pyramid OME-TIFF (QuPath, napari)
        RUN_DIR/spatialdata/provenance.json             map, grid, mode, store, elements, versions
        RUN_DIR/spatialdata/cells.jpg                   reference with a store: 3 crops, nuclear channel | moved image with
                                                        the reference cell outlines
Pixel convention: VALIS and the maps use µm = pixel index x pixel size (pixel centres); SpatialData puts pixel i on
[i, i + 1) of 'global', so a 'global' coordinate c is µm (c - 0.5) x pixel size. Output image pixel i (N per reference
pixel) is centred at reference index (i + 0.5) / N - 0.5.
"""
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from importlib.metadata import version

import numpy as np
import tifffile
import zarr
from scipy.ndimage import map_coordinates

from config import code_version, load
from polygon import inside as in_polygons, of_moving
from pointmap import PointMap, affine_apply
from tiffio import write_pyramid

TILE_PX = 2048
_state = {}  # settings of the current pull; inherited by the worker processes (fork)


def choose_map(config, a, b, stages=None):
    run_dir = config["run_dir"]
    stages = stages or ([config["spatialdata_stage"]] if config["spatialdata_stage"] else ["chain", "micro", "nonrigid", "rigid"])
    for stage in stages:
        if stage == "rigid" and (run_dir / "maps/rigid" / f"{a}_to_{b}.json").exists():
            matrix = np.array(json.loads((run_dir / "maps/rigid" / f"{a}_to_{b}.json").read_text())["matrix_um"])
            return stage, lambda xy: affine_apply(matrix, xy)
        if (run_dir / "maps" / stage / f"{a}_to_{b}.npz").exists():
            return stage, PointMap.load(run_dir / "maps" / stage / f"{a}_to_{b}.npz")
    raise SystemExit(f"No {a}_to_{b} map for stage(s) {stages} in {run_dir / 'maps'}")


def levels_of(image):
    """Pyramid level shapes, axis layout ('YXS' RGB, 'CYX' or 'YX'), dtype and channel names of an image file."""
    with tifffile.TiffFile(image["image"]) as tif:
        series = tif.series[0]
        return [level.shape for level in series.levels], series.axes, series.dtype, _channel_names(tif)


def _channel_names(tif):
    if not tif.ome_metadata:
        return []
    import xml.etree.ElementTree as ET
    return [c.get("Name") for c in ET.fromstring(tif.ome_metadata).iter() if c.tag.endswith("}Channel")]


# --- pulling pixels onto the reference grid (image: bilinear from the moving file; labels: nearest from the moving store)
def pull_tile(job):
    top, left = job
    s = _state
    if "source" not in s:
        s["source"] = s["open"]()
        s["out"] = np.load(s["work"], mmap_mode="r+")
    rows = np.arange(top, min(top + TILE_PX, s["H"]))
    cols = np.arange(left, min(left + TILE_PX, s["W"]))
    yy, xx = np.meshgrid(((rows + 0.5) / s["N"] - 0.5) * s["ref_um"], ((cols + 0.5) / s["N"] - 0.5) * s["ref_um"], indexing="ij")
    on_moving = s["map"](np.c_[xx.ravel(), yy.ravel()])
    # µm -> continuous pixel index on the source level; its pixel k is centred on level-0 index D k + (D - 1) / 2
    hx = (on_moving[:, 0] / s["mov_um"] - (s["D"] - 1) / 2) / s["D"]
    hy = (on_moving[:, 1] / s["mov_um"] - (s["D"] - 1) / 2) / s["D"]
    tile = np.full((len(rows) * len(cols), s["C"]), s["fill"], s["dtype"])
    height, width = s["source_hw"]
    inside = np.isfinite(hx) & np.isfinite(hy) & (hx > -1) & (hy > -1) & (hx < width) & (hy < height)
    if s.get("polygons"):
        inside[inside] = in_polygons(s["polygons"], on_moving[inside])
    if inside.any():
        x0, y0 = (max(int(np.floor(v[inside].min())) - 1, 0) for v in (hx, hy))
        x1, y1 = min(int(np.ceil(hx[inside].max())) + 2, width), min(int(np.ceil(hy[inside].max())) + 2, height)
        if (x1 - x0) * (y1 - y0) > 16 * (TILE_PX * s["D_ratio"]) ** 2:  # a tile normally needs about one tile of source
            raise RuntimeError(f"Tile {job} needs a {x1 - x0} x {y1 - y0} px region: the map folds or jumps here")
        region = np.asarray(s["source"][:, y0:y1, x0:x1] if s["axes"] == "CYX" else s["source"][y0:y1, x0:x1])
        region = region[None] if s["axes"] == "YX" else region.transpose(2, 0, 1) if s["axes"] == "YXS" else region
        where = [hy[inside] - y0, hx[inside] - x0]
        for c in range(s["C"]):
            if s["order"] == 0:
                tile[inside, c] = region[c][np.clip(np.rint(where[0]).astype(int), 0, y1 - y0 - 1), np.clip(np.rint(where[1]).astype(int), 0, x1 - x0 - 1)]
            else:
                sampled = map_coordinates(region[c].astype(np.float32), where, order=1, mode="constant", cval=s["fill"], prefilter=False)
                tile[inside, c] = np.clip(np.rint(sampled), 0, np.iinfo(s["dtype"]).max).astype(s["dtype"])
    s["out"][top:top + len(rows), left:left + len(cols)] = tile.reshape(len(rows), len(cols), s["C"])
    return int(inside.sum())


def pull(settings, work):
    """Fill a disk-backed (H, W, C) array with settings (see pull_tile); returns the array and the covered fraction."""
    _state.clear()
    _state.update(settings, work=work)
    np.lib.format.open_memmap(work, mode="w+", dtype=settings["dtype"], shape=(settings["H"], settings["W"], settings["C"])).flush()
    jobs = [(top, left) for top in range(0, settings["H"], TILE_PX) for left in range(0, settings["W"], TILE_PX)]
    covered, clock = 0, time.time()
    with mp.get_context("fork").Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool:
        for i, n in enumerate(pool.imap_unordered(pull_tile, jobs), 1):
            covered += n
            if i % 50 == 0 or i == len(jobs):
                print(f"{settings['what']}: tiles {i}/{len(jobs)} ({(time.time() - clock) / 60:.1f} min)", flush=True)
    return np.load(work, mmap_mode="r"), covered / (settings["H"] * settings["W"])


# --- SpatialData elements
def full_resolution(element):
    import spatialdata as sd
    return element if not hasattr(element, "children") else sd.get_pyramid_levels(element, n=0)


def image_element(cyx, channel_names, transformation):
    """SpatialData image from a dask array (c, y, x), with a pyramid down to ~512 px."""
    from spatialdata.models import Image2DModel
    levels = max(0, int(np.floor(np.log2(max(cyx.shape[1:]) / 512))))
    return Image2DModel.parse(cyx, dims=("c", "y", "x"), c_coords=channel_names, transformations={"global": transformation},
                              scale_factors=[2] * levels, chunks=(cyx.shape[0], 1024, 1024))


def reference_element(reference):
    """The reference image itself (copy mode without a store), read lazily from its file."""
    import dask.array as da
    from spatialdata.transformations import Identity
    _, axes, _, names = levels_of(reference)
    level0 = da.from_zarr(zarr.open(tifffile.imread(reference["image"], aszarr=True, level=0), mode="r"))
    cyx = {"YXS": lambda: level0.transpose(2, 0, 1), "CYX": lambda: level0, "YX": lambda: level0[None]}[axes]()
    names = ["r", "g", "b"] if axes == "YXS" else (names or [reference["channel"]])
    return image_element(cyx, names, Identity())


def moving_elements(moving, reference, to_reference, from_reference, out_dir):
    """Shapes, points, labels and tables of the moving store, on the reference pixel grid ('global', Identity)."""
    import dask.array as da
    import shapely
    import spatialdata as sd
    from spatialdata.models import Labels2DModel, PointsModel, ShapesModel, TableModel
    from spatialdata.transformations import Identity, get_transformation
    mov_um, ref_um, prefix = moving["um_per_px"], reference["um_per_px"], f"{moving['name']}_"

    def to_reference_global(xy):  # moving 'global' coordinates -> reference 'global' coordinates
        return to_reference((np.asarray(xy, float) - 0.5) * mov_um) / ref_um + 0.5

    source = sd.read_zarr(moving["spatialdata"])
    elements, report = {}, {}
    for name, shapes in source.shapes.items():
        shapes = sd.transform(shapes, to_coordinate_system="global")
        geometry = shapely.transform(shapes.geometry.values, to_reference_global)
        coordinates, owner = shapely.get_coordinates(geometry, return_index=True)
        lost = np.zeros(len(shapes), bool)
        lost[np.unique(owner[~np.isfinite(coordinates).all(1)])] = True
        moved = shapes.assign(geometry=geometry)[~lost]
        moved.attrs = {}  # drop the old transformation: the coordinates are reference pixels now
        if "radius" in moved:  # circles: radius in the new pixels
            moved["radius"] = moved["radius"] * mov_um / ref_um
        elements[prefix + name] = ShapesModel.parse(moved, transformations={"global": Identity()})
        report[prefix + name] = dict(kind="shapes", kept=int((~lost).sum()), outside_map=int(lost.sum()))
    for name, points in source.points.items():
        attrs = points.attrs.get("spatialdata_attrs", {})
        points = sd.transform(points, to_coordinate_system="global")

        def move(frame):
            xy = to_reference_global(frame[["x", "y"]].to_numpy())
            frame = frame.assign(x=xy[:, 0], y=xy[:, 1])
            return frame[np.isfinite(xy).all(1)]

        moved = points.map_partitions(move)
        moved.attrs.clear()
        coordinates = {axis: axis for axis in ("x", "y", "z") if axis in moved.columns}
        elements[prefix + name] = PointsModel.parse(moved, coordinates=coordinates, feature_key=attrs.get("feature_key"),
                                                    instance_key=attrs.get("instance_key"), transformations={"global": Identity()})
        report[prefix + name] = dict(kind="points", before=int(len(points)))
    for name, labels in source.labels.items():
        if not np.allclose(get_transformation(labels, "global").to_affine_matrix(("y", "x"), ("y", "x")), np.eye(3)):
            print(f"skip labels {name}: not on the moving pixel grid", flush=True)
            continue
        level0 = full_resolution(labels)
        array, covered = pull(dict(what=f"labels {name}", open=lambda level0=level0: level0.data, source_hw=level0.shape,
                                   axes="YX", C=1, D=1, D_ratio=max(1.0, ref_um / mov_um), order=0, fill=0, dtype=level0.dtype,
                                   N=1, H=reference["height_px"], W=reference["width_px"], ref_um=ref_um, mov_um=mov_um,
                                   map=from_reference), out_dir / f".labels_{name}.npy")
        elements[prefix + name] = Labels2DModel.parse(da.from_array(array[..., 0], chunks=(1024, 1024)), dims=("y", "x"),
                                                      transformations={"global": Identity()})
        report[prefix + name] = dict(kind="labels", covers_fraction=covered)
    for name, table in source.tables.items():
        attrs = table.uns["spatialdata_attrs"]
        regions = [attrs["region"]] if isinstance(attrs["region"], str) else list(attrs["region"])
        if not all(prefix + r in elements for r in regions):
            continue
        table = table.copy()
        table.obs[attrs["region_key"]] = (prefix + table.obs[attrs["region_key"]].astype(str)).astype("category")
        if "spatial" in table.obsm and len(regions) == 1 and regions[0] in source.shapes:
            intrinsic_to_global = get_transformation(source.shapes[regions[0]], "global").to_affine_matrix(("x", "y"), ("x", "y"))
            table.obsm["spatial"] = to_reference_global(affine_apply(intrinsic_to_global, table.obsm["spatial"][:, :2]))
        del table.uns["spatialdata_attrs"]
        elements[prefix + name] = TableModel.parse(table, region=[prefix + r for r in regions], region_key=attrs["region_key"],
                                                   instance_key=attrs["instance_key"])
        report[prefix + name] = dict(kind="table", rows=table.n_obs)
    return elements, report


def cells_figure(store, channel, image, N, file):
    """3 crops around reference cells: nuclear channel | moved image with the reference cell outlines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import spatialdata as sd
    sdata = sd.read_zarr(store, selection=("images", "shapes"))
    reference = full_resolution(next(sdata.images[n] for n in sdata.images if not n.endswith("_registered")))
    polygons = [n for n, s in sdata.shapes.items() if "patch" not in n and s.geometry.iloc[0].geom_type in ("Polygon", "MultiPolygon")]
    if not polygons:
        return
    name = next((n for n in polygons if "cell" in n), polygons[0])
    outlines = sd.transform(sdata.shapes[name], to_coordinate_system="global")
    centres = np.c_[outlines.centroid.x, outlines.centroid.y]
    order = np.argsort(centres[:, 0])
    picks = [centres[order[int(q * (len(order) - 1))]] for q in (0.2, 0.5, 0.8)]
    size = 400
    figure, axes = plt.subplots(len(picks), 2, figsize=(10, 5 * len(picks)))
    for row, (cx, cy) in zip(axes, picks):
        x0, y0 = int(max(cx - size // 2, 0)), int(max(cy - size // 2, 0))
        nuclei = np.asarray(reference.sel(c=channel)[y0:y0 + size, x0:x0 + size], np.float32)
        row[0].imshow(nuclei, cmap="gray", vmax=np.percentile(nuclei, 99.5), extent=(x0, x0 + size, y0 + size, y0))
        crop = np.asarray(image[y0 * N:(y0 + size) * N, x0 * N:(x0 + size) * N])
        row[1].imshow(crop if crop.shape[2] == 3 else crop[..., 0], extent=(x0, x0 + size, y0 + size, y0))
        nearby = outlines.cx[x0:x0 + size, y0:y0 + size]
        if len(nearby):
            nearby.boundary.plot(ax=row[1], color="cyan", linewidth=0.5)
        for ax in row:
            ax.set_xlim(x0, x0 + size)
            ax.set_ylim(y0 + size, y0)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_title(f"{channel}, x {x0}-{x0 + size} px")
        row[1].set_title(f"moved image + {name}")
    figure.tight_layout()
    figure.savefig(file, dpi=90)
    plt.close(figure)


def main():
    config = load(sys.argv[1])
    run_dir = config["run_dir"]
    status = json.loads((run_dir / "registration.json").read_text())
    if status.get("state") != "complete":
        raise SystemExit(f"registration.json says {status.get('state')}, not complete")
    reference, moving = (json.loads((run_dir / "inputs" / f"{config[role]['name']}.json").read_text()) for role in ("reference", "moving"))
    a, b = reference["name"], moving["name"]
    has_store = "spatialdata" in reference
    mode = config["spatialdata_mode"]
    if mode == "original" and not has_store:
        raise SystemExit("spatialdata_mode: original needs a reference with a store (histo or Xenium) to write into")
    out_dir = run_dir / "spatialdata"
    if (out_dir / "provenance.json").exists():
        previous = json.loads((out_dir / "provenance.json").read_text())
        if previous["state"] == "complete":
            print(f"skip: {out_dir} is complete", flush=True)
            return
        if previous["mode"] == "original":
            raise SystemExit(f"An earlier run into {reference['spatialdata']} did not finish; check that store before writing again")
    shutil.rmtree(out_dir, ignore_errors=True)  # an unfinished earlier attempt
    stage, forward = choose_map(config, a, b)
    N = 1 if config["output_um"] is None else round(reference["um_per_px"] / config["output_um"])
    if N < 1 or abs(reference["um_per_px"] / N - (config["output_um"] or reference["um_per_px"])) > 1e-3 * reference["um_per_px"]:
        raise SystemExit(f"output_um must be the reference pixel ({reference['um_per_px']}) divided by a whole number")
    name = f"{b}_registered"
    out_dir.mkdir(parents=True)
    packages = ("zarr", "numpy", "scipy", "tifffile") + (() if mode == "none" else ("spatialdata",))
    record = dict(state="running", map_stage=stage, mode=mode, output_um_per_px=reference["um_per_px"] / N, oversample=N,
                  code_version=code_version(), versions={p: version(p) for p in packages})
    (out_dir / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")

    # 1. the moving image on the reference grid
    shapes, axes, dtype, names = levels_of(moving)
    rgb = axes == "YXS"
    level_hw = [s[:2] if rgb else s[-2:] for s in shapes]
    downsample = [level_hw[0][1] / hw[1] for hw in level_hw]
    out_um = reference["um_per_px"] / N
    # finest level not coarser than the output pixel; full resolution if even that is coarser (then it is upsampled)
    k = max((i for i, d in enumerate(downsample) if d * moving["um_per_px"] <= out_um * 1.001), default=0)
    polygons = of_moving(config, moving)
    image, covered = pull(dict(what="image", open=lambda: zarr.open(tifffile.imread(moving["image"], aszarr=True, level=k), mode="r"),
                               source_hw=level_hw[k], axes=axes, C=3 if rgb else shapes[0][0] if len(shapes[0]) == 3 else 1,
                               D=downsample[k], D_ratio=1.0, order=1, fill=255 if rgb else 0, dtype=dtype, N=N,
                               H=reference["height_px"] * N, W=reference["width_px"] * N, ref_um=reference["um_per_px"],
                               mov_um=moving["um_per_px"], map=forward, polygons=polygons), out_dir / ".image.npy")
    record.update(moving_level=k, moving_level_um_per_px=downsample[k] * moving["um_per_px"], moving_covers_fraction=covered,
                  moving_blank_outside=config["polygon"] if polygons else None)
    channel_names = ["r", "g", "b"] if rgb else (names or [moving["channel"]])
    write_pyramid(out_dir / f"{b}_on_{a}.ome.tif", image if rgb else np.moveaxis(image, -1, 0), out_um, None if rgb else channel_names)
    if mode == "none":
        if config["moving_elements"] and "spatialdata" in moving:
            print("spatialdata_mode none: the moving store's elements are not carried over", flush=True)
        record.update(state="complete", store=None, elements=[])
        (out_dir / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
        del image
        (out_dir / ".image.npy").unlink()
        print(json.dumps(record, indent=2), flush=True)
        return

    import dask.array as da
    import spatialdata as sd
    from spatialdata.transformations import Identity, Scale
    cyx = da.from_array(image, chunks=(1024, 1024, image.shape[2])).transpose(2, 0, 1)
    new = {name: image_element(cyx, channel_names, Identity() if N == 1 else Scale([1 / N, 1 / N], axes=("y", "x")))}

    # 2. the elements of a moving store, through the moving -> reference map of the same stage
    if config["moving_elements"] and "spatialdata" in moving:
        _, backward = choose_map(config, b, a, [stage])
        elements, record["moving_elements"] = moving_elements(moving, reference, backward, forward, out_dir)
        new.update(elements)

    # 3. write
    target = reference["spatialdata"] if mode == "original" else out_dir / f"{config['name']}.zarr"
    if has_store and mode in ("original", "copy"):
        if mode == "copy":
            shutil.copytree(reference["spatialdata"], target, copy_function=shutil.copy)
        sdata = sd.read_zarr(target)
        clash = [n for n in new if n in sdata]
        if clash:
            raise SystemExit(f"{target} already has {clash}")
        for element_name, element in new.items():
            sdata[element_name] = element
            sdata.write_element(element_name)
    else:
        if mode == "copy":
            new[a] = reference_element(reference)
        sd.SpatialData.init_from_elements(new).write(target)
    print(f"SpatialData written: {target}", flush=True)
    if has_store:
        cells_figure(reference["spatialdata"], reference["channel"], image, N, out_dir / "cells.jpg")
    record.update(state="complete", store=str(target), elements=sorted(new))
    (out_dir / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    del image
    for scratch in out_dir.glob(".*.npy"):
        scratch.unlink()
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
