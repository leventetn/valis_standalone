"""QuPath polygons on the moving image (placement: polygon): the part of the moving image that belongs to the registration.

place.py cuts the moving image to them for VALIS; landmarks.py, qc.py and to_spatialdata.py blank everything outside
them too (white H&E, 0 fluorescence), so tissue of other samples on the same slide is in no QC number, picture or output.
Annotations named or classified exclude / remove / cut are cut away; holes of kept polygons too.
Only numpy and matplotlib: imported by both environments.
"""
import json
from pathlib import Path

import numpy as np

EXCLUDE = {"exclude", "remove", "cut"}


def polygons(entry, image):
    """QuPath GeoJSON -> [(keep | exclude, [exterior, hole, ...] in µm)]."""
    data = json.loads(Path(entry["file"]).read_text())
    shapes = []
    for feature in data["features"] if isinstance(data, dict) else data:
        properties = feature.get("properties", {})
        names = {str(properties.get("name", "")).lower(), str(properties.get("classification", {}).get("name", "")).lower()}
        geometry = feature["geometry"]
        parts = {"Polygon": [geometry["coordinates"]], "MultiPolygon": geometry["coordinates"]}.get(geometry["type"], [])
        for rings in parts:
            um = entry.get("um_per_px", image["um_per_px"])
            shapes.append(("exclude" if names & EXCLUDE else "keep", [np.array(r, float) * um - image["um_per_px"] / 2 for r in rings]))
    if not any(kind == "keep" for kind, _ in shapes):
        raise SystemExit(f"{entry['file']}: no polygon to keep")
    return shapes


def of_moving(config, image):
    """The polygons of the config for the moving image, or None if the placement is not polygon."""
    return polygons(config["polygon"], image) if config["placement"] == "polygon" else None


def inside(shapes, xy_um):
    """Per point (n x 2, µm; NaN = nowhere): in a kept polygon but not in its holes, and in no excluded polygon."""
    from matplotlib.path import Path as Outline
    xy = np.asarray(xy_um, float)
    kept, excluded = np.zeros(len(xy), bool), np.zeros(len(xy), bool)
    for kind, rings in shapes:
        exterior = Outline(rings[0]).contains_points(xy)
        if kind == "keep":
            for hole in rings[1:]:
                exterior &= ~Outline(hole).contains_points(xy)
            kept |= exterior
        else:
            excluded |= exterior
    return kept & ~excluded


def blank(pixels, shapes, px_to_um, fill):
    """Copy of an image (y, x[, c]) with every pixel outside the polygons set to fill; px_to_um: 3 x 3, pixel index -> µm.
    Only pixels within the kept polygons' bounding box are tested."""
    kept = np.vstack([rings[0] for kind, rings in shapes if kind == "keep"])
    to_px = np.linalg.inv(px_to_um)
    corners = kept @ to_px[:2, :2].T + to_px[:2, 2]
    height, width = pixels.shape[:2]
    x0, y0 = np.clip(np.floor(corners.min(0)).astype(int), 0, [width, height])
    x1, y1 = np.clip(np.ceil(corners.max(0)).astype(int) + 1, 0, [width, height])
    keep = np.zeros((height, width), bool)
    if x1 > x0 and y1 > y0:
        rows, cols = np.mgrid[y0:y1, x0:x1]
        xy = np.c_[cols.ravel(), rows.ravel()] @ px_to_um[:2, :2].T + px_to_um[:2, 2]
        keep[y0:y1, x0:x1] = inside(shapes, xy).reshape(y1 - y0, x1 - x0)
    out = pixels.copy()
    out[~keep] = fill
    return out
