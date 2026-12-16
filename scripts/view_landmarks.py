"""Look at the automatic landmarks on both input images in napari. A viewer, not a pipeline step; writes nothing.

    python view_landmarks.py RUN_DIR [--tier fine|coarse|all] [--mount /Volumes]
        (an environment with napari, tifffile, zarr, dask, pandas, pyyaml)

Reference left, moving right (shifted by the reference width + 1 mm), both in µm. A landmark and its partner carry the
same number. Layer "pairs" (hidden) draws a line between partners. Hovering a point shows its ncc, peak ratio and back
error. --mount: the run was made elsewhere and is read through a share; absolute paths get the prefix, e.g.
/data/... -> /Volumes/data/...
Coordinates: µm = full-resolution pixel index x pixel size (images.py), which is napari's pixel centre times the scale.
"""
import argparse
import json
from pathlib import Path

import dask.array as da
import numpy as np
import pandas as pd
import tifffile
import yaml
import zarr

COLOURS = {"fine": "cyan", "coarse": "orange"}
GAP_UM = 1000


def pyramid(frame, mount):
    """Full-resolution and reduced levels as lazy arrays: RGB (y, x, 3) or the nuclear channel (y, x)."""
    path = mount + frame["image"] if mount and frame["image"].startswith("/") else frame["image"]
    group = zarr.open(tifffile.imread(path, aszarr=True), mode="r")
    levels = [da.from_zarr(group[key]) for key in sorted(group.array_keys(), key=int)] if isinstance(group, zarr.Group) else [da.from_zarr(group)]
    if frame["kind"] == "fluorescence" and levels[0].ndim == 3:
        levels = [level[frame.get("channel_index", 0)] for level in levels]
    return levels


def main():
    parser = argparse.ArgumentParser(description="Automatic landmarks on both input images in napari")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--tier", choices=("fine", "coarse", "all"), default="fine")
    parser.add_argument("--mount", default="", help="prefix for absolute image paths, e.g. /Volumes for a mounted share")
    args = parser.parse_args()
    import napari

    config = yaml.safe_load((args.run_dir / "config.yml").read_text())
    frames = [json.loads((args.run_dir / "inputs" / f"{config[role]['name']}.json").read_text()) for role in ("reference", "moving")]
    table = pd.read_csv(args.run_dir / "qc" / "landmarks_auto.csv")
    table = table if args.tier == "all" else table[table.tier == args.tier]
    table = table.reset_index(drop=True)
    shift = np.array([0, frames[0]["width_px"] * frames[0]["um_per_px"] + GAP_UM])  # (y, x) µm

    viewer = napari.Viewer(title=f"{args.run_dir.name}: {len(table)} landmarks ({args.tier})")
    ends = []
    for frame, side, offset in zip(frames, ("reference", "moving"), (np.zeros(2), shift)):
        um = frame["um_per_px"]
        viewer.add_image(pyramid(frame, args.mount), multiscale=True, rgb=frame["kind"] == "brightfield", scale=(um, um),
                         translate=offset, name=f"{side}: {frame['name']}", blending="additive" if side == "moving" else "translucent")
        yx = table[[f"y_{side}_um", f"x_{side}_um"]].to_numpy() + offset
        ends.append(yx)
        viewer.add_points(yx, name=f"landmarks {frame['name']}", size=60, border_color=[COLOURS[t] for t in table.tier],
                          face_color="transparent", border_width=0.15, features=table[["tier", "ncc", "peak_ratio", "back_error_um"]],
                          text={"string": [str(i) for i in table.index], "color": "white", "size": 9, "anchor": "upper_left"})
    viewer.add_shapes(list(np.stack(ends, axis=1)), shape_type="line", edge_color="yellow", edge_width=8, name="pairs", visible=False)
    napari.run()


if __name__ == "__main__":
    main()
