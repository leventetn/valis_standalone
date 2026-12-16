"""Landmark-free evaluation of supplied registrations: four measurements of structural agreement, kept apart.

    python evaluation/evaluate.py EVALUATION.yml          (VALIS image; see evaluation/README.md)

Per pair (fixed = the run's reference, moving = its moving image) and candidate registration, on the fixed image's grid:
    surface_dice   outline agreement of the tissue mask and of every class, per tolerance          higher is better
    local_ncc      signed local correlation of the structural images, per smoothing scale         higher is better
    ngf            agreement of edge orientation, per scale                                         higher is better
    mind           local self-similarity descriptor error, per offset / patch configuration        lower is better
Nothing is combined: no overall score, no averaging over tolerances or scales, no choice of a best scale.
These measure structural agreement. Real differences between serial sections lower them even for a correct registration.

Writes  OUTDIR/results.csv, results.json   one record per pair, candidate, metric, configuration, class, region
        OUTDIR/aggregate.csv               pair-level values summarised over pairs (each pair counts once)
        OUTDIR/maps/<pair>/<candidate>/<metric>_<config>.npz     local map + its grid on the fixed image (µm)
        OUTDIR/pairs/<pair>.json           preprocessing of the pair: grid, structural images, normalisation, masks
        OUTDIR/evaluation.json             settings and code version
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_ncc  # noqa: E402
import mind  # noqa: E402
import ngf  # noqa: E402
from common import Collector, run_tiled, statistics  # noqa: E402
from inputs import fixed_extent_um, mounted, side, transformation, warp  # noqa: E402
from surface_dice import surface_dice  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from config import code_version  # noqa: E402

DEFAULTS = {
    "grid_um": 1.0,     # pixel of the evaluation grid (the fixed image, area-averaged); every filter is in µm on it
    "tile_px": 2048,    # tile core; each metric adds the halo its support needs
    "map_um": 20.0,     # pixel of the stored local maps (block mean of the grid values)
    "mount": "",        # prefix for absolute image paths, e.g. /Volumes for a mounted share
    "structural": {"percentiles": [1, 99]},
    "acquisition": {"min_fill_area_um2": 10000},
    "tissue_mask": {"smooth_um": 25, "min_object_um2": 10000, "min_hole_um2": 2500},
    "surface_dice": {"tolerances_um": [2, 5, 10, 25, 50], "censor_um": 2, "holes": "keep", "piece_px": 0.25},
    "local_ncc": {"sigmas_um": [0, 2, 10, 50, 100], "min_window_um": 64, "window_per_sigma": 6, "stride_fraction": 0.25,
                  "min_valid_fraction": 0.9, "min_fixed_variance": 1e-4, "moving_variance_floor": 1e-8},
    "ngf": {"sigmas_um": [2, 10, 50], "epsilon_fraction": 0.1, "epsilon_percentile": 90, "threshold_in_epsilon": 1.0},
    "mind": {"configs": [{"offset_um": 4, "patch_sigma_um": 2}, {"offset_um": 16, "patch_sigma_um": 8}],
             "variance_floor": 1e-6, "min_variation": 1e-4},
}
STATISTICS = ("score", "mean", "median", "p10", "p90")


def merged(defaults, given):
    out = dict(defaults)
    for key, value in (given or {}).items():
        out[key] = merged(defaults[key], value) if isinstance(defaults.get(key), dict) else value
    return out


def save_map(file, values, step_px, first_px, grid_um, reference_um, **about):
    """A local map with where it lies on the fixed image: value [i, j] centred at µm first + (i, j) x step."""
    file.parent.mkdir(parents=True, exist_ok=True)
    step = np.asarray(step_px, float) * grid_um
    first = (np.asarray(first_px, float) + 0.5) * grid_um - reference_um / 2
    np.savez_compressed(file, map=values, step_um_yx=step, first_centre_um_yx=first, about=json.dumps(about))


def pixel_records(collector, evaluated, percentile, area_um2):
    """Per region: statistics of the evaluated pixels and the count of every pixel status."""
    records = []
    for region in collector.regions:
        counts = collector.status_counts(region)
        tissue = sum(n for status, n in counts.items() if status != "not_tissue")
        done = sum(counts[s] for s in evaluated)
        record = dict(region=region, **statistics(collector.region_values(region), percentile),
                      **{f"pixels_{status}": n for status, n in counts.items() if status != "not_tissue"},
                      tissue_area_um2=tissue * area_um2, evaluated_area_um2=done * area_um2,
                      evaluated_fraction_of_tissue=done / tissue if tissue else math.nan)
        record["status"] = "ok" if done else ("undefined: no fixed tissue" if not tissue else "undefined: no pixel could be evaluated")
        records.append(record)
    return records


def evaluate_pair(pair, settings, outdir):
    started = time.time()
    run, grid = Path(pair["run"]), settings["grid_um"]
    config = yaml.safe_load((run / "config.yml").read_text())
    frames = {role: mounted(json.loads((run / "inputs" / f"{config[role]['name']}.json").read_text()), settings["mount"])
              for role in ("reference", "moving")}
    masks = pair.get("masks", {})
    fixed = side(frames["reference"], grid, settings, masks.get("reference"))
    moving = side(frames["moving"], grid, settings, masks.get("moving"))
    spacing, shape = (grid, grid), fixed["image"].shape
    area = grid * grid
    regions = {"whole": np.ones(shape, bool), **fixed["regions"]}
    block = max(1, round(settings["map_um"] / grid))
    core = block * max(1, settings["tile_px"] // block)
    reference_um = frames["reference"]["um_per_px"]
    s_ncc, s_ngf, s_mind, s_sd = settings["local_ncc"], settings["ngf"], settings["mind"], settings["surface_dice"]
    epsilons = {sigma: ngf.epsilon(fixed["image"], fixed["valid"], fixed["tissue"], spacing, sigma, s_ngf["epsilon_fraction"],
                                   s_ngf["epsilon_percentile"], core) for sigma in s_ngf["sigmas_um"]}
    preprocessing = dict(grid_um=grid, grid_shape=list(shape), fixed=fixed["used"], moving=moving["used"],
                         fixed_image=frames["reference"]["image"], moving_image=frames["moving"]["image"],
                         fixed_tissue_area_um2=float(fixed["tissue"].sum() * area), ngf_epsilon=epsilons)
    (outdir / "pairs").mkdir(parents=True, exist_ok=True)
    (outdir / "pairs" / f"{pair['name']}.json").write_text(json.dumps(clean(preprocessing), indent=2) + "\n")
    print(f"{pair['name']}: grid {shape} at {grid} µm, prepared in {time.time() - started:.0f} s", flush=True)

    transformations = {name: transformation(candidate, run, frames["reference"], frames["moving"], fixed_extent_um(frames["reference"]))
                       for name, candidate in pair["candidates"].items()}  # every candidate is checked before any is evaluated
    records = []
    for name, candidate in pair["candidates"].items():
        started = time.time()
        source = moving
        if "image" in candidate:  # an already warped moving image: same structural image and normalisation as moving
            warped_frame = dict(frames["moving"], image=candidate["image"], um_per_px=candidate["um_per_px"], reader="warped ome-tiff",
                                channel_index=candidate.get("channel_index", frames["moving"].get("channel_index", 0)))
            source = side(warped_frame, grid, settings, glass=moving["used"].get("glass"), percentiles_from=moving["used"]["normalisation"])
        function, used = transformations[name]
        warped = warp(source, function, frames["reference"], shape, grid)
        base = dict(pair=pair["name"], candidate=name, transformation=used, preprocessing=f"pairs/{pair['name']}.json")
        maps = outdir / "maps" / pair["name"] / name

        invalid = ~fixed["acquisition"] | ~warped["valid"] | fixed["artifacts"] | fixed["fiducials"] | warped["fiducials"]
        classes = {"tissue": (fixed["tissue"], warped["tissue"])}
        for cls in sorted(set(fixed["classes"]) | set(warped["classes"])):
            classes[cls] = (fixed["classes"].get(cls, np.zeros(shape, bool)) & fixed["acquisition"],
                            warped["classes"].get(cls, np.zeros(shape, bool)) & warped["valid"])
        for cls, (a, b) in classes.items():
            for record in surface_dice(a, b, invalid, spacing, s_sd["tolerances_um"], s_sd["censor_um"], s_sd["holes"],
                                       s_sd["piece_px"], regions):
                record["parameters"].update(censor_um=s_sd["censor_um"], holes=s_sd["holes"], piece_px=s_sd["piece_px"])
                records.append(dict(base, metric="surface_dice", direction="higher is better", **{"class": cls}, **record))

        for sigma in s_ncc["sigmas_um"]:
            r, status, lattice, parameters = local_ncc.local_ncc(
                fixed["image"], warped["image"], fixed["valid"], fixed["tissue"], warped["valid"], spacing, sigma,
                s_ncc["min_window_um"], s_ncc["window_per_sigma"], s_ncc["stride_fraction"], s_ncc["min_valid_fraction"],
                s_ncc["min_fixed_variance"], s_ncc["moving_variance_floor"], settings["tile_px"])
            parameters.update({k: s_ncc[k] for k in ("min_valid_fraction", "min_fixed_variance", "moving_variance_floor")})
            centres = np.ix_(np.arange(r.shape[0]) * lattice["step_px"][0] + lattice["first_px"][0],
                             np.arange(r.shape[1]) * lattice["step_px"][1] + lattice["first_px"][1])
            label = f"sigma={sigma:g}um"
            for region, mask in regions.items():
                record = local_ncc.summarise(r, status, mask[centres])
                records.append(dict(base, metric="local_ncc", direction="higher is better", config=label, parameters=parameters,
                                    **{"class": "tissue"}, region=region, **record))
            save_map(maps / f"local_ncc_{label}.npz", r, lattice["step_px"], lattice["first_px"], grid, reference_um,
                     metric="local_ncc", config=label, direction="higher is better", status_codes=list(local_ncc.STATUS))
            np.savez_compressed(maps / f"local_ncc_{label}_status.npz", status=status)

        for sigma in s_ngf["sigmas_um"]:
            label, eps = f"sigma={sigma:g}um", epsilons[sigma]
            parameters = dict(sigma_um=sigma, epsilon=eps, threshold=eps * s_ngf["threshold_in_epsilon"],
                              epsilon_rule=f"{s_ngf['epsilon_fraction']} x p{s_ngf['epsilon_percentile']} of |grad F| on fixed tissue",
                              variant="(gF.gW + eps^2)^2 / ((|gF|^2 + eps^2)(|gW|^2 + eps^2))")
            if not np.isfinite(eps):
                records += [dict(base, metric="ngf", direction="higher is better", config=label, parameters=parameters,
                                 **{"class": "tissue"}, region=region, status="undefined: no reference gradients") for region in regions]
                continue
            compute = ngf.ngf(fixed["image"], warped["image"], fixed["valid"], fixed["tissue"], warped["valid"], spacing, sigma,
                              eps, parameters["threshold"])
            collector = run_tiled(compute, shape, ngf.halo(sigma, spacing), core, Collector(regions, shape, block, ngf.STATUS))
            for record in pixel_records(collector, ("evaluated",), 10, area):
                records.append(dict(base, metric="ngf", direction="higher is better", config=label, parameters=parameters,
                                    **{"class": "tissue"}, **record))
            save_map(maps / f"ngf_{label}.npz", collector.local_map(), (block, block), ((block - 1) / 2, (block - 1) / 2), grid,
                     reference_um, metric="ngf", config=label, direction="higher is better")

        for configuration in s_mind["configs"]:
            offset, patch = configuration["offset_um"], configuration["patch_sigma_um"]
            label = f"offset={offset:g}um_patch={patch:g}um"
            parameters = dict(mind.used(offset, patch, spacing), variance_floor=s_mind["variance_floor"], min_variation=s_mind["min_variation"])
            compute = mind.mind(fixed["image"], warped["image"], fixed["valid"], fixed["tissue"], warped["valid"], spacing, offset, patch,
                                s_mind["variance_floor"], s_mind["min_variation"])
            collector = run_tiled(compute, shape, mind.halo(offset, patch, spacing), core, Collector(regions, shape, block, mind.STATUS))
            for record in pixel_records(collector, ("moving_flat", "evaluated"), 90, area):
                records.append(dict(base, metric="mind", direction="lower is better", config=label, parameters=parameters,
                                    **{"class": "tissue"}, **record))
            save_map(maps / f"mind_{label}.npz", collector.local_map(), (block, block), ((block - 1) / 2, (block - 1) / 2), grid,
                     reference_um, metric="mind", config=label, direction="lower is better")
        print(f"{pair['name']} / {name}: evaluated in {time.time() - started:.0f} s", flush=True)
    return records


def clean(value):
    """NaN -> None (JSON null), numpy -> Python."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def aggregate(table):
    """Pair-level values summarised over pairs, per candidate, metric, configuration, class, region and statistic."""
    keys = ["candidate", "metric", "config", "class", "region"]
    long = table.melt(id_vars=keys + ["pair"], value_vars=[c for c in STATISTICS if c in table], var_name="statistic").dropna(subset=["value"])
    return long.groupby(keys + ["statistic"], sort=False)["value"].agg(
        n_pairs="count", mean_over_pairs="mean", median_over_pairs="median", min="min", max="max").reset_index()


def check_names(given, file):
    """Pair and candidate names become folder and file names: they must be text (YAML reads 1_2 as the number 12)."""
    names = [pair.get("name") for pair in given["pairs"]] + [name for pair in given["pairs"] for name in pair.get("candidates", {})]
    numbers = [name for name in names if not isinstance(name, str)]
    if numbers:
        raise SystemExit(f"{file}: pair and candidate names are text, not {numbers}; quote them (YAML reads 1_2 as the number 12)")


def main():
    given = yaml.safe_load(Path(sys.argv[1]).read_text())
    check_names(given, sys.argv[1])
    settings = merged(DEFAULTS, {k: v for k, v in given.items() if k not in ("outdir", "pairs")})
    outdir = Path(given["outdir"])
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "evaluation.json").write_text(json.dumps(dict(settings=settings, code_version=code_version(),
                                                            pairs=given["pairs"]), indent=2) + "\n")
    records = []
    for pair in given["pairs"]:
        records += evaluate_pair(pair, settings, outdir)
    (outdir / "results.json").write_text(json.dumps(clean(records), indent=1) + "\n")
    table = pd.DataFrame([{k: (json.dumps(clean(v)) if isinstance(v, dict) else v) for k, v in r.items()} for r in records])
    table.to_csv(outdir / "results.csv", index=False)
    aggregate(table).to_csv(outdir / "aggregate.csv", index=False)
    print(f"{len(records)} records -> {outdir}", flush=True)


if __name__ == "__main__":
    main()
