"""Step 1. Describe both images of a registration. Convert an image only if it is a CZI.

    python prepare.py CONFIG.yml        (VALIS image)

Writes  RUN_DIR/config.yml               copy of CONFIG; a different config for the same RUN_DIR is refused
        RUN_DIR/inputs/<name>.json       the image VALIS reads, and how its pixels relate to µm and to the source file
        RUN_DIR/inputs/<name>.ome.tif    CZI only: lossless, full-resolution copy of the scene

OME-TIFF and SVS are used where they are. A CZI is converted once because VALIS, the QC and the SpatialData step all read
OME-TIFF with tifffile/libvips, and CZI scenes would otherwise need libCZI in every step.
An image whose <name>.json exists is skipped, so a failed job can simply be submitted again.

Coordinates in <name>.json:
    µm = pixel index x um_per_px        x to the right, y down, 0 at the centre of the top-left pixel
    source pixel = pixel + source_origin_px   CZI: top-left of the scene in CZI mosaic pixels; otherwise (0, 0)
"""
import json
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import tifffile

from config import code_version, load
from tiffio import write_pyramid

UNITS = {"µm": 1.0, "um": 1.0, "micrometer": 1.0, "nm": 1e-3, "mm": 1e3}


def square(x, y, where):
    if not (np.isfinite([x, y]).all() and x > 0 and np.isclose(x, y, rtol=1e-6)):
        raise ValueError(f"{where}: pixel size must be positive and square, got {x}, {y}")
    return float(x)


def pixel_size(found, image):
    """The file's pixel size; um_per_px from the config only fills in a missing one."""
    given = image.get("um_per_px")
    if found is None and given is None:
        raise ValueError(f"{image['path']} has no pixel size; set um_per_px in the config")
    if found is not None and given is not None and not np.isclose(found, given, rtol=1e-6):
        raise ValueError(f"{image['path']}: config um_per_px {given} contradicts the file ({found})")
    return found if found is not None else float(given)


def describe_tiff(path, image):
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        pixels = ET.fromstring(tif.ome_metadata).find(".//{*}Pixels") if tif.ome_metadata else None
    found = None
    if pixels is not None and pixels.get("PhysicalSizeX"):
        found = square(float(pixels.get("PhysicalSizeX")) * UNITS[pixels.get("PhysicalSizeXUnit", "µm")],
                       float(pixels.get("PhysicalSizeY")) * UNITS[pixels.get("PhysicalSizeYUnit", "µm")], path)
    if series.axes == "YXS" and series.shape[-1] == 3 and series.dtype == np.uint8:
        (height, width), kind, channel = series.shape[:2], "brightfield", None
    elif series.axes in ("CYX", "YX") or (series.axes == "IYX" and pixels is not None and int(pixels.get("SizeC")) == series.shape[0]
                                         and int(pixels.get("SizeZ")) == int(pixels.get("SizeT")) == 1):
        # YX: a single channel; IYX: how tifffile reads some channel stacks (Orion), accepted when the OME says channels
        names = [c.get("Name") for c in pixels.findall("{*}Channel")] if pixels is not None else []
        count = 1 if series.axes == "YX" else series.shape[0]
        if "channel_index" in image:  # Ashlar writes no names: by position; the label only names outputs
            index = image["channel_index"]
            if index >= count:
                raise ValueError(f"{path}: channel_index {index}, but the image has {count} channels")
            channel = names[index] if index < len(names) and names[index] else f"channel {index}"
        elif names.count(image.get("channel")) == 1:
            index, channel = names.index(image["channel"]), image["channel"]
        else:
            raise ValueError(f"{path}: set channel to one of {names}, or channel_index")
        (height, width), kind = series.shape[-2:], "fluorescence"
    else:
        raise ValueError(f"{path}: expected RGB uint8 (YXS) or channels (CYX), found {series.axes} {series.dtype}")
    frame = dict(um_per_px=pixel_size(found, image), width_px=width, height_px=height, kind=kind, channel=channel)
    if kind == "fluorescence":
        frame["channel_index"] = index
    return frame


def describe_histo(image):
    """histo output folder + sample: the store <sample>.zarr and the OME-TIFF its image element was written from.
    Its pixel grid is the store's 'global' frame (identity), so a registration on it lines up with the cell outlines."""
    outdir, sample = Path(image["histo"]), image["sample"]
    store = outdir / f"{sample}.zarr"
    elements = [p for p in (store / "images").iterdir() if (p / "zarr.json").is_file()]
    segmented = json.loads((store / "zarr.json").read_text()).get("attributes", {}).get("cell_segmentation_image")
    if segmented:  # the image histo segmented; a store can also hold a kept projection or a registered H&E
        elements = [p for p in elements if p.name == segmented]
    if len(elements) != 1:
        raise ValueError(f"{store}: expected one image element (cell_segmentation_image {segmented!r}), found {[p.name for p in elements]}")
    multiscale = json.loads((elements[0] / "zarr.json").read_text())["attributes"]["ome"]["multiscales"][0]
    to_global = multiscale["coordinateTransformations"]
    if [t["type"] for t in to_global] != ["identity"] or to_global[0]["output"]["name"] != "global":
        raise ValueError(f"{elements[0]}: expected an identity transformation to 'global', found {to_global}")
    shape = json.loads((elements[0] / multiscale["datasets"][0]["path"] / "zarr.json").read_text())["shape"]
    tiffs = list((outdir / "preprocessing").glob(f"*/{elements[0].name}.ome.tif"))
    if len(tiffs) != 1:
        raise ValueError(f"{outdir}/preprocessing: expected one {elements[0].name}.ome.tif, found {tiffs}")
    selection = {key: image[key] for key in ("channel", "channel_index") if key in image}
    if not selection:  # the channel histo segmented on
        params = sorted((outdir / "pipeline_info").glob("params_*.json"))[-1]
        channel = json.loads(params.read_text()).get("cellpose_channels")
        if not isinstance(channel, str) or "," in channel:  # projection (null) or several channels
            raise ValueError(f"{params}: cellpose_channels is {channel!r}, not one channel; set channel or channel_index")
        selection = {"channel": channel}
    frame = describe_tiff(tiffs[0], {**image, **selection})
    if [frame["height_px"], frame["width_px"]] != shape[-2:]:
        raise ValueError(f"{tiffs[0]} ({frame['height_px']} x {frame['width_px']}) is not the store image {shape}")
    return tiffs[0], dict(frame, spatialdata=str(store), spatialdata_image=elements[0].name)


def export_xenium(image, out):
    """Xenium SpatialData store: the morphology image (all channels, full resolution) as OME-TIFF, since VALIS needs a file.
    Its pixels are the store's 'global' frame (identity); the pixel size comes from the store too: the cell shapes are in
    µm with a scale µm -> pixel to 'global' (Xenium: 1 / 0.2125 µm)."""
    import zarr
    store = Path(image["xenium"])
    ome = json.loads((store / "images/morphology_focus/zarr.json").read_text())["attributes"]["ome"]
    to_global = ome["multiscales"][0]["coordinateTransformations"]
    if [t["type"] for t in to_global] != ["identity"] or to_global[0]["output"]["name"] != "global":
        raise ValueError(f"{store}: morphology_focus is not on the 'global' pixel grid: {to_global}")
    names = [c["label"] for c in ome["omero"]["channels"]]
    channel = image.get("channel", "DAPI")
    if names.count(channel) != 1:
        raise ValueError(f"{store}: set channel to one of {names}")
    shapes = json.loads((store / "shapes/cell_boundaries/zarr.json").read_text())["attributes"]["coordinateTransformations"][0]
    if shapes["type"] != "scale" or shapes["output"]["name"] != "global" or not np.isclose(*shapes["scale"]):
        raise ValueError(f"{store}: cell_boundaries has no square µm -> pixel scale to 'global': {shapes}")
    um = 1 / shapes["scale"][0]
    level0 = zarr.open_array(store / "images/morphology_focus" / ome["multiscales"][0]["datasets"][0]["path"], mode="r")
    channels, height, width = level0.shape
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        array = np.lib.format.open_memmap(Path(scratch) / "image.npy", mode="w+", dtype=level0.dtype, shape=level0.shape)
        for top in range(0, height, 2048):
            array[:, top:top + 2048] = level0[:, top:top + 2048]
            print(f"{image['name']}: read {min(top + 2048, height)}/{height} rows", flush=True)
        array.flush()
        partial = Path(scratch) / "image.ome.tif"
        write_pyramid(partial, array, um, names)
        del array
        shutil.move(partial, out)
    return dict(um_per_px=float(um), width_px=width, height_px=height, kind="fluorescence", channel=channel,
                channel_index=names.index(channel), spatialdata=str(store), spatialdata_image="morphology_focus")


def describe_svs(path, image):
    import pyvips
    slide = pyvips.Image.new_from_file(str(path))
    found = None
    if "openslide.mpp-x" in slide.get_fields():
        found = square(float(slide.get("openslide.mpp-x")), float(slide.get("openslide.mpp-y")), path)
    return dict(um_per_px=pixel_size(found, image), width_px=slide.width, height_px=slide.height, kind="brightfield", channel=None)


def convert_czi(path, image, out):
    """Copy one RGB scene of a CZI, pixel for pixel, into a pyramid OME-TIFF and check 5 windows against the CZI."""
    from aicspylibczi import CziFile
    import pyvips
    czi = CziFile(path)
    if czi.pixel_type.lower() != "bgr24":
        raise ValueError(f"{path}: only RGB CZI (Bgr24) is converted here, found {czi.pixel_type}; fluorescence comes from histo")
    scenes = czi.get_all_scene_bounding_boxes()
    if "scene" in image:
        if image["scene"] not in scenes:
            raise ValueError(f"{path}: scene {image['scene']} not found; scenes are {list(scenes)}")
        box = scenes[image["scene"]]
    elif len(scenes) <= 1:
        box = czi.get_mosaic_bounding_box()
    else:
        raise ValueError(f"{path} has scenes {list(scenes)}; set scene in the config")
    distance = {d.get("Id"): float(d.findtext("Value")) * 1e6 for d in czi.meta.findall(".//Scaling/Items/Distance")}
    um = pixel_size(square(distance["X"], distance["Y"], path), image)

    def read(x, y, w, h):  # libCZI returns BGR; region in CZI mosaic pixels
        bgr = np.squeeze(czi.read_mosaic(region=(box.x + x, box.y + y, w, h), C=0, scale_factor=1.0, background_color=(1, 1, 1)))
        if bgr.shape != (h, w, 3) or bgr.dtype != np.uint8:
            raise ValueError(f"Unexpected CZI tile {bgr.shape} {bgr.dtype}")
        return bgr[..., ::-1]

    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        full = np.lib.format.open_memmap(Path(scratch) / "rgb.npy", mode="w+", dtype=np.uint8, shape=(box.h, box.w, 3))
        for y in range(0, box.h, 2048):
            for x in range(0, box.w, 2048):
                h, w = min(2048, box.h - y), min(2048, box.w - x)
                full[y:y + h, x:x + w] = read(x, y, w, h)
            print(f"{image['name']}: read {min(y + 2048, box.h)}/{box.h} rows", flush=True)
        full.flush()
        partial = Path(scratch) / "image.ome.tif"
        write_pyramid(partial, full, um)
        del full
        written = pyvips.Image.new_from_file(str(partial), page=0)
        windows = []
        for x, y in np.random.default_rng(0).integers(0, [box.w - 1000, box.h - 1000], size=(5, 2)):
            pixels = np.ndarray((1000, 1000, 3), np.uint8, written.crop(int(x), int(y), 1000, 1000).write_to_memory())
            if not np.array_equal(pixels, read(int(x), int(y), 1000, 1000)):
                raise ValueError(f"Written TIFF differs from the CZI at {x}, {y}")
            windows.append([int(x), int(y), 1000, 1000])
        shutil.move(partial, out)
    return dict(um_per_px=um, width_px=box.w, height_px=box.h, kind="brightfield", channel=None,
                source_origin_px=[box.x, box.y], scene=image.get("scene"), lossless_windows_px=windows)


def prepare(image, inputs):
    record = inputs / f"{image['name']}.json"
    if record.exists():
        print(f"skip {image['name']}: {record} exists", flush=True)
        return
    histo = None
    if "histo" in image:
        path, histo = describe_histo(image)
    else:
        path = Path(image.get("path") or image["xenium"])
    frame = dict(name=image["name"], source=str(path), source_bytes=path.stat().st_size, source_mtime=path.stat().st_mtime,
                 source_origin_px=[0, 0])
    suffix = "".join(path.suffixes[-2:]).lower()
    if histo:
        frame.update(histo, image=str(path), reader="histo: ome-tiff (tifffile) + SpatialData store")
    elif "xenium" in image:
        out = inputs / f"{image['name']}.ome.tif"
        frame.update(export_xenium(image, out), source_bytes=None, source_mtime=path.stat().st_mtime, image=str(out),
                     reader="xenium store -> ome.tif (zarr)")
    elif path.suffix.lower() == ".czi":
        out = inputs / f"{image['name']}.ome.tif"
        frame.update(convert_czi(path, image, out), image=str(out), reader="czi -> ome.tif (aicspylibczi)")
    elif path.suffix.lower() == ".svs":
        frame.update(describe_svs(path, image), image=str(path), reader="svs (libvips/openslide)")
    elif suffix in (".ome.tif", ".ome.tiff"):
        frame.update(describe_tiff(path, image), image=str(path), reader="ome-tiff (tifffile)")
    else:
        raise ValueError(f"{path}: supported are .czi, .svs, .ome.tif")
    frame["code_version"] = code_version()
    record.write_text(json.dumps(frame, indent=2) + "\n")  # written last: marks the image as done
    print(json.dumps(frame, indent=2), flush=True)


def main():
    config_file = Path(sys.argv[1])
    config = load(config_file)
    run_dir = config["run_dir"]
    copy = run_dir / "config.yml"
    if copy.exists():  # placement_check changes no result, so it may be edited after a run
        before, now = (dict(load(f), placement_check=None) for f in (copy, config_file))
        if before != now:
            raise SystemExit(f"{run_dir} was made with a different config; use a new name or delete the folder")
    (run_dir / "inputs").mkdir(parents=True, exist_ok=True)
    copy.write_text(config_file.read_text())
    for role in ("reference", "moving"):
        prepare(config[role], run_dir / "inputs")


if __name__ == "__main__":
    main()
