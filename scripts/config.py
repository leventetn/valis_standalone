"""One registration = one YAML file. Read it, fill in defaults, and refuse unknown or missing keys.

    name: colon_1_to_2               # folder name of this registration
    outdir: /path/to/registrations   # results go to outdir/name/
    reference:                       # maps and the SpatialData output are on the grid of this image
      name: he1                      # short name used in file names
      path: /path/to/image.czi       # .czi (RGB) | .ome.tif | .svs; or, for histo output, instead of path:
      histo: /path/to/outdir         #   histo outdir (the folder with <sample>.zarr and preprocessing/)
      sample: sample_1               #   channel defaults to the one histo segmented on (cellpose_channels)
      xenium: /path/to/store.zarr    # or a Xenium SpatialData store (channel defaults to DAPI)
      scene: 0                       # CZI with several scenes only
      channel: DAPI_1                # fluorescence only: the nuclear channel VALIS registers on
      channel_index: 0               #   or its position, for an OME-TIFF without channel names (Ashlar)
      um_per_px: 0.25                # only if the file has no pixel size; never overrides the file
    moving:                          # the image that is resampled onto the reference
      name: he2
      path: ...
    placement: landmarks             # step 2, see DEFAULTS; landmarks needs:
    landmarks:                       #   QuPath point exports (TSV), paired by row order
      reference: {file: ref.tsv, um_per_px: 1.73}   # um_per_px of the image the points were set on; default: this image
      moving: {file: mov.tsv}
    polygon: {file: moving.geojson}  # placement: polygon; QuPath GeoJSON on the moving image (keep / exclude)
See DEFAULTS for the optional keys.
"""
import os
import subprocess
from pathlib import Path

import yaml

DEFAULTS = {
    "placement": "none",          # none (VALIS features) | landmarks | search | polygon
    "landmarks": None,
    "polygon": None,
    "search_min_gap": 0.1,        # search, polygon: best minus best clearly different orientation; smaller = ambiguous
    "placement_check": "stop",    # stop: register refuses an ambiguous placement | confirmed: checked by eye | skip
    "margin_um": 500,             # crop of the moving image around the placed reference
    "validation_landmarks": None, # QuPath point exports like landmarks (never the same points); used by qc.py
    "same_section": False,        # true: both images are of one section (IF then H&E); qc.py warns on large non-rigid moves
    "micro_um": None,             # micro-registration field pixel size: µm | native (coarser image's pixel) | None = no micro
    "inverse": "invert",          # invert | register: how the moving -> reference map is made
    "chain": None,                # step 6: run folders, reference -> moving; replaces prepare/place/register
    "spatialdata_mode": "copy",   # copy | separate | original | none: OME-TIFF only (step 5)
    "spatialdata_stage": None,    # map used for step 5: micro | nonrigid | rigid; None = the finest that exists
    "moving_elements": True,      # step 5: carry shapes, points, labels, tables of a moving store (histo, Xenium) over
    "output_um": None,            # pixel of the step 5 image; None = the reference pixel; else reference pixel / whole number
    "valis": {},                  # step 3, see VALIS_DEFAULTS; only for testing other settings (benchmark/)
}
VALIS_DEFAULTS = {
    "processed_px": 2000,         # longest side of the images of the rigid step (features)
    "non_rigid_px": 2000,         # longest side of the images of the non-rigid step (at least processed_px)
    "non_rigid": "deepflow",      # deepflow (VALIS' default) | dis | farneback: OpticalFlowWarper with that OpenCV flow;
                                  # raft: RAFTWarper (torchvision weights); elastix: SimpleElastixWarper (needs SimpleElastix)
    "smoothing": None,            # optical flow only: None | gauss (OpticalFlowWarper smoothing_method; VALIS 1.2.0
                                  # lists inpaint and regularize, but their warp_tools functions are commented out)
}
NON_RIGID = ("deepflow", "dis", "farneback", "raft", "elastix")
CHOICES = {"placement": ("none", "landmarks", "search", "polygon"), "placement_check": ("stop", "confirmed", "skip"),
           "inverse": ("invert", "register"), "same_section": (True, False),
           "spatialdata_mode": ("copy", "separate", "original", "none"), "spatialdata_stage": (None, "chain", "micro", "nonrigid", "rigid")}
REQUIRED = ("name", "outdir", "reference", "moving")
IMAGE_KEYS = {"name", "path", "histo", "sample", "xenium", "scene", "channel", "channel_index", "um_per_px"}


def load(file):
    config = yaml.safe_load(Path(file).read_text())
    missing = [key for key in REQUIRED if key not in config]
    unknown = set(config) - set(REQUIRED) - set(DEFAULTS)
    if missing or unknown:
        raise ValueError(f"{file}: missing keys {missing}, unknown keys {sorted(unknown)}")
    config = {**DEFAULTS, **config}
    for key, allowed in CHOICES.items():
        if config[key] not in allowed:
            raise ValueError(f"{file}: {key} must be one of {allowed}, not {config[key]!r}")
    for role in ("reference", "moving"):
        image = config[role]
        located = [("path" in image), {"histo", "sample"} <= set(image), "xenium" in image].count(True) == 1
        located = located or bool(config["chain"] and set(image) == {"name"})
        if "name" not in image or not located or set(image) - IMAGE_KEYS:
            raise ValueError(f"{file}: {role} needs name and one of path, histo + sample, xenium; allowed keys are {sorted(IMAGE_KEYS)}")
        if "channel_index" in image and ("channel" in image or not isinstance(image["channel_index"], int)
                                         or isinstance(image["channel_index"], bool) or image["channel_index"] < 0):
            raise ValueError(f"{file}: {role} channel_index is a whole number >= 0, and not given together with channel")
    numbers = [n for n in (config["name"], config["reference"]["name"], config["moving"]["name"]) if not isinstance(n, str)]
    if numbers:
        raise ValueError(f"{file}: names are text, not {numbers}; quote them (YAML reads 1_2 as the number 12)")
    if config["reference"]["name"] == config["moving"]["name"]:
        raise ValueError(f"{file}: reference and moving need different names")
    micro = config["micro_um"]
    if not (micro is None or micro == "native" or (isinstance(micro, (int, float)) and micro > 0)):
        raise ValueError(f"{file}: micro_um must be a positive number, native, or absent")
    if config["placement"] == "landmarks" and not (config["landmarks"] and {"reference", "moving"} <= set(config["landmarks"])):
        raise ValueError(f"{file}: placement landmarks needs landmarks: reference: {{file: ...}}, moving: {{file: ...}}")
    if config["placement"] == "polygon" and not (config["polygon"] and "file" in config["polygon"]):
        raise ValueError(f"{file}: placement polygon needs polygon: {{file: ...}}")
    valis = config["valis"] or {}
    if set(valis) - set(VALIS_DEFAULTS):
        raise ValueError(f"{file}: valis keys are {sorted(VALIS_DEFAULTS)}, not {sorted(set(valis) - set(VALIS_DEFAULTS))}")
    valis = config["valis"] = {**VALIS_DEFAULTS, **valis}
    if not all(isinstance(valis[k], int) and valis[k] >= 250 for k in ("processed_px", "non_rigid_px")) \
            or valis["non_rigid_px"] < valis["processed_px"]:
        raise ValueError(f"{file}: valis processed_px and non_rigid_px are whole numbers >= 250, non_rigid_px >= processed_px")
    if valis["non_rigid"] not in NON_RIGID or valis["smoothing"] not in (None, "gauss"):
        raise ValueError(f"{file}: valis non_rigid is one of {NON_RIGID}; smoothing None or gauss")
    if valis["smoothing"] and valis["non_rigid"] in ("raft", "elastix"):
        raise ValueError(f"{file}: valis smoothing is for the optical flow methods only")
    config["run_dir"] = Path(config["outdir"]) / config["name"]
    return config


def code_version():
    """Git commit of this repository, with '-dirty' if there are uncommitted changes; in the VALIS image (no git),
    VALIS_PIPELINE_VERSION, which slurm/env.sh sets from the checkout outside the image."""
    repo = Path(__file__).resolve().parent.parent
    try:
        result = subprocess.run(["git", "-C", str(repo), "describe", "--always", "--dirty"], capture_output=True, text=True)
        found = result.stdout.strip()
    except FileNotFoundError:  # no git executable
        found = ""
    return found or os.environ.get("VALIS_PIPELINE_VERSION") or "unknown"
