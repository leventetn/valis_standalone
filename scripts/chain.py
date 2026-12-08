"""Step 6. Chain registrations: compose the maps of existing runs, e.g. IF -> H&E of the IF section -> H&E of the
neighbouring section -> Xenium DAPI.

    python chain.py CONFIG.yml        (VALIS image; instead of prepare, place and register)

The config names the run folders in order from reference to moving (key chain). Links are joined by file, not by name:
the image where one link ends must be the same file, with the same pixel size, as an image of the next link. The
direction within each link follows from that; each link uses its finest map (micro > nonrigid > rigid).
Writes a folder that looks like a registration run, so qc.py and to_spatialdata.py work on it unchanged:
        RUN_DIR/inputs/<reference>.json, <moving>.json     copied from the first and last link
        RUN_DIR/maps/chain/<reference>_to_<moving>.npz     composed on a 5 µm grid over the reference
        RUN_DIR/maps/chain/<moving>_to_<reference>.npz     numerical inverse, with its round-trip check
        RUN_DIR/registration.json                          links, stages, map files
Errors add up along a chain: check the result with qc.py like any registration.
"""
import json
import sys
from pathlib import Path

import numpy as np

from config import code_version, load
from pointmap import PointMap, affine_apply
from register import NODE_UM, export, extent, invert

STAGES = ("micro", "nonrigid", "rigid")


def same_file(x, y):
    return x["source"] == y["source"] and np.isclose(x["um_per_px"], y["um_per_px"]) and x["source_origin_px"] == y["source_origin_px"]


def link_map(run_dir, a, b):
    """Finest map a -> b of one run: (stage, function µm -> µm)."""
    for stage in STAGES:
        if stage == "rigid" and (run_dir / "maps/rigid" / f"{a}_to_{b}.json").exists():
            matrix = np.array(json.loads((run_dir / "maps/rigid" / f"{a}_to_{b}.json").read_text())["matrix_um"])
            return stage, lambda xy: affine_apply(matrix, xy)
        if (run_dir / "maps" / stage / f"{a}_to_{b}.npz").exists():
            return stage, PointMap.load(run_dir / "maps" / stage / f"{a}_to_{b}.npz")
    raise SystemExit(f"{run_dir}: no map {a}_to_{b}")


def main():
    config = load(sys.argv[1])
    run_dir = config["run_dir"]
    if (run_dir / "registration.json").exists() and json.loads((run_dir / "registration.json").read_text())["state"] == "complete":
        print(f"skip: {run_dir} is complete", flush=True)
        return
    links, current, functions = [], None, []
    for number, link_dir in enumerate(Path(p) for p in config["chain"]):
        if json.loads((link_dir / "registration.json").read_text()).get("state") != "complete":
            raise SystemExit(f"{link_dir}: registration not complete")
        images = {p.stem: json.loads(p.read_text()) for p in (link_dir / "inputs").glob("*.json")}
        if number == 0:
            start = images.get(config["reference"]["name"])
            if start is None:
                raise SystemExit(f"{link_dir} has no image named {config['reference']['name']} (it has {sorted(images)})")
            current, first = start, start
        here = [name for name, image in images.items() if same_file(image, current)]
        if len(here) != 1:
            raise SystemExit(f"{link_dir}: none or several of its images are the file {current['source']}")
        a = here[0]
        b = next(name for name in images if name != a)
        stage, function = link_map(link_dir, a, b)
        functions.append(function)
        links.append(dict(run=str(link_dir), source=a, target=b, stage=stage))
        current = images[b]
    if links[-1]["target"] != config["moving"]["name"]:
        raise SystemExit(f"The chain ends at {links[-1]['target']}, not at moving: {config['moving']['name']}")

    reference, moving = dict(first, name=config["reference"]["name"]), dict(current, name=config["moving"]["name"])
    (run_dir / "inputs").mkdir(parents=True, exist_ok=True)
    for image in (reference, moving):
        (run_dir / "inputs" / f"{image['name']}.json").write_text(json.dumps(image, indent=2) + "\n")

    def composed(points_um):
        for function in functions:
            points_um = function(points_um)
        return points_um

    def as_seen(image):  # what register.export and invert need to know about an image
        u = image["um_per_px"]
        return dict(width=image["width_px"], height=image["height_px"], px_to_um=np.diag([u, u, 1.0]))

    folder = run_dir / "maps" / "chain"
    forward = export(composed, as_seen(reference), folder, reference["name"], moving["name"],
                     "map against the composed links at random points (interpolation)")
    invert(forward, as_seen(moving), folder)
    record = dict(state="complete", method="chain", links=links, node_um=NODE_UM, code_version=code_version(),
                  note="Composed maps; errors of the links add up. Check with qc.py.")
    (run_dir / "registration.json").write_text(json.dumps(record, indent=2) + "\n")
    (run_dir / "placement.json").write_text(json.dumps(dict(method="chain"), indent=2) + "\n")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
