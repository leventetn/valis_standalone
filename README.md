# valis_standalone

Whole-slide registration with [VALIS](https://github.com/MathOnco/valis), from raw inputs to point maps, QC and
SpatialData. One YAML file per registration; one output folder per registration. VALIS is
[josenimo/valis](https://github.com/josenimo/valis), a fork of VALIS 1.2.0 with our fixes in its source, run from its
image (`valis_image.txt`); this repository holds only the scripts, which run from a checkout inside that image.
Continues [valis_registration_pipeline](https://github.com/leventetn/valis_registration_pipeline) (`main` at
`5c66fe4`, without its history, benchmarks, nucleus metric and histo container).

| Case | Reference | Moving |
|---|---|---|
| H&E → H&E, serial sections | H&E (`.czi`, `.svs`, `.ome.tif`) | H&E |
| IF → H&E, same section | histo output (`histo:` + `sample:`) | H&E |
| Xenium → H&E | Xenium SpatialData store (`xenium:`) | H&E |
| chains, e.g. IF → H&E → H&E → Xenium | names of two images of finished runs | (`chain:` lists the runs) |

## Steps

| Step | Script | Runs in | Does |
|---|---|---|---|
| 1 | `prepare.py` | VALIS image | describes both images (`inputs/<name>.json`); converts only CZI (lossless) and Xenium stores (VALIS needs a file) |
| 2 | `place.py` | VALIS image | coarse placement: `none` (VALIS features), `landmarks`, `search`, `polygon` |
| 3 | `register.py` | VALIS image | VALIS rigid → non-rigid → micro (optional); point maps both directions |
| 4 | `landmarks.py`, `qc.py` | VALIS image | automatic landmarks; errors per stage, folds, round trip, overview and crops |
| 5 | `to_spatialdata.py` | valis_pipeline_spatialdata | moving image (and the elements of a moving store) on the reference grid, as SpatialData |
| 6 | `chain.py` | VALIS image | composes finished runs (replaces steps 1–3) |
| all | `run.py` | VALIS image | the steps of one config in order, each its own process; stops at the first failure |

Shared: `config.py`, `images.py` (reading, conventions), `polygon.py` (QuPath polygons, blank outside), `pointmap.py`
(map format), `tiffio.py`. From VALIS beyond its registration: `valis.histo` (`given_rigid`, `bilinear_points`,
`Hematoxylin`, `hematoxylin`). `evaluation/`: landmark-free comparison of finished runs ([evaluation/README.md](evaluation/README.md)).

## Install

Two parts: the VALIS image for steps 1–4 (and `evaluation/`), one conda environment for step 5. Step 5 cannot run in
the image: its tifffile and zarr are too old for spatialdata 0.8 (numpy 1.26 for VALIS, numpy 2 for spatialdata).

```bash
git clone <repo> && cd valis_standalone
apptainer pull valis_1.2.2.sif docker://$(cat valis_image.txt)     # ~5 GB; name the file after the VALIS version
mamba env create -f envs/spatialdata.yml                            # valis_pipeline_spatialdata (versions of histo v1.0.0)
apptainer exec valis_1.2.2.sif python scripts/tests.py              # steps 1-4 tests (step 5 tests skip here)
$(conda info --base)/envs/valis_pipeline_spatialdata/bin/python scripts/tests.py   # step 5 tests (VALIS tests skip)
```

Laptop (Docker, arm64 Macs emulate the linux/amd64 image, slowly):
`docker run --rm --platform linux/amd64 -v "$PWD:/work" -w /work $(cat valis_image.txt) python scripts/tests.py`.

Site settings for Slurm, exported before submitting (e.g. in `~/.bashrc`), described in `slurm/env.sh`:
`VALIS_SIF` (the pulled `.sif`), `SPATIALDATA_ENV` (folder of the step 5 environment), `SCRATCH_ROOT` (large temporary
space), `APPTAINER_BIND` (folders the image must see: inputs, outdir, scratch, this checkout, unless the site binds them)
and optionally `SBATCH_EXTRA` (e.g. `--partition=... --constraint=...`, added to every job).

### A new image

`valis_image.txt` names the image by digest, so a tag pushed again cannot change what runs. For a new release of the
fork (its README lists what changed):

1. Put the new digest into `valis_image.txt` (the digest is in the summary of the fork's release workflow, or
   `docker buildx imagetools inspect ghcr.io/josenimo/valis:<version>`), and pull it to a new `valis_<version>.sif`.
2. `apptainer exec valis_<version>.sif python scripts/tests.py` and `... python evaluation/tests.py`. The tests check
   what `register.py` uses of `valis.histo` and that the hematoxylin definition has not changed.
3. Repeat a known run under a new name and compare it with `evaluation/evaluate.py` before using the image for new
   results.
4. Commit `valis_image.txt` alone, so that the commit recorded by a run names the image it expects.

Every `registration.json` records `code_version`, `valis_image` (from `valis_image.txt`), `image_file` (the `.sif`
that ran) and `versions` (VALIS and the libraries, read inside the image).

## Run

```bash
bash slurm/submit.sh myproject/colon_1_to_2.yml      # all steps, chained; logs in myproject/logs/
```
Finished steps are skipped, so after a failure, or after confirming an ambiguous placement, submit the same config again.
Without Slurm, all steps in one call per environment:
```bash
apptainer exec $VALIS_SIF python scripts/run.py CONFIG.yml --steps prepare,place,landmarks,register,qc   # chain: chain,landmarks,qc
$SPATIALDATA_ENV/bin/python scripts/run.py CONFIG.yml --steps spatialdata --spatialdata-python $SPATIALDATA_ENV/bin/python
```
or one step at a time: `python scripts/<step>.py CONFIG.yml` in the right place, in the order of the table. Outside
`slurm/`, set `VALIS_PIPELINE_VERSION=$(git describe --always --dirty)` first: the image has no git, and without it a
run records the code version `unknown`.

## Config

```yaml
name: colon_1_to_2                   # output folder: outdir/name
outdir: /path/to/registrations
reference:                           # maps, SpatialData and QC are on the grid of this image
  name: he1                          # short name used in file names
  path: .../colon_HE_1.czi           # or  histo: <outdir> + sample: <sample>   or  xenium: <store.zarr>
  # scene: 0                         # CZI with several scenes
  # channel: DAPI_1                  # fluorescence: the nuclear channel (histo: Cellpose channel; Xenium: DAPI)
  # channel_index: 0                 #   or its position, for an OME-TIFF without channel names (Ashlar)
  # um_per_px: 0.25                  # only if the file has none; never overrides the file
moving:                              # the image that is moved onto the reference
  name: he2
  path: .../colon_HE_2.czi
```

| Key | Default | Meaning |
|---|---|---|
| `placement` | `none` | `none` VALIS feature matches (worked for H&E → H&E) · `landmarks` QuPath point pairs · `search` nuclei correlation over all angles · `polygon` search inside QuPath polygons on the moving image |
| `landmarks` | – | `{reference: {file: a.tsv, um_per_px: …}, moving: {file: b.tsv}}`, QuPath *export points*, paired by row; `um_per_px` of the image the points were set on |
| `polygon` | – | `{file: moving.geojson}`, QuPath GeoJSON; annotations named/classified `exclude`, `remove`, `cut` are cut away. Outside the polygons the moving image is blank in every step (registration, landmarks, QC, SpatialData), so other samples on the same slide never enter |
| `search_min_gap` | 0.1 | best minus best clearly different orientation; smaller = ambiguous |
| `placement_check` | `stop` | `stop` register refuses an ambiguous placement · `confirmed` you looked at `qc/placement.jpg` · `skip` run anyway |
| `margin_um` | 500 | crop of a much larger moving image around the placed reference |
| `micro_um` | none | micro-registration field pixel in µm, or `native` (the coarser image's pixel) |
| `inverse` | `invert` | moving → reference map: `invert` numerically · `register` a second VALIS run (`--swap`) |
| `validation_landmarks` | – | QuPath point pairs never used for placement; the only accuracy measure in QC |
| `same_section` | false | true: both images are of one section (IF, then H&E); QC warns when non-rigid moves 1 % of the tissue > 100 µm beyond rigid |
| `spatialdata_mode` | `copy` | `copy` copy of the reference store (or new store with both images) · `separate` new store with only the new elements · `original` write into the reference store · `none` only the moved image as OME-TIFF (a pipeline that writes its own store, e.g. histo) |
| `spatialdata_stage` | finest | map used for step 5: `chain`, `micro`, `nonrigid`, `rigid` |
| `moving_elements` | true | step 5 also carries the shapes, points, labels and tables of a moving store |
| `output_um` | reference pixel | step 5 image pixel; reference pixel / whole number |
| `chain` | – | list of finished run folders, reference → moving (`reference`/`moving` then need only `name`) |
| `valis` | see `config.VALIS_DEFAULTS` | other settings than the defaults: `processed_px` 2000 (rigid images), `non_rigid_px` 2000, `non_rigid` `deepflow` (VALIS' default) / `dis` / `farneback` / `raft` / `elastix`, `smoothing` of the optical flow |

Fixed on purpose (constants at the top of the scripts, with the reason): 1024 px micro tiles, 5 µm map grid, 16/8 µm
placement search, landmark thresholds of the colon benchmark. The 2000 px VALIS images and the non-rigid method are
defaults of the `valis` key (the benchmarks of valis_registration_pipeline chose 1000 / 4000 px).

## Output (`outdir/name/`)

```
config.yml  placement.json  registration.json        what was run, with which settings, code version, time, memory
inputs/     <name>.json (+ .ome.tif for CZI / Xenium, <moving>_crop.ome.tif for large moving images)
maps/       rigid/A_to_B.json (3×3 matrix)   nonrigid/ micro/ chain/  A_to_B.npz (+ .check.json)
qc/         placement.jpg  landmarks_auto.csv  landmark_errors.csv  summary.csv  overview_<stage>.jpg  crops_<stage>.jpg
spatialdata/ <name>.zarr  <moving>_on_<reference>.ome.tif  provenance.json  cells.jpg
valis/      VALIS working folder: delete once the maps exist
```

## Coordinates

* µm of an image = full-resolution pixel index × pixel size, 0 at the **centre** of the top-left pixel; every image has its
  own frame (no shared specimen frame).
* A map `A_to_B.npz` (`pointmap.py`): a regular grid on A (5 µm) with the position of every node on B, in µm; linear between
  nodes. `PointMap.load(f)(points_um)`. `A_to_B` moves points from A to B *and* pulls B's pixels onto A's grid.
* SpatialData `global` = reference pixels (pixel i covers [i, i + 1)), as in histo and Xenium stores: µm = (c − 0.5) × pixel size.
* QuPath coordinates are pixel edges: µm = x × pixel size − pixel size / 2.

## Reading the QC

* `summary.csv`, **manual** landmarks: accuracy. **auto** landmarks: agreement with independent patch matching, which can
  be better than the truth (both reward image similarity). The coarse tier (11 µm grid) cannot see errors below ~5 µm.
* `folded_tissue_percent`: tissue where the map turns inside out; `round_trip_tissue_*`: how exact the inverse is on tissue.
* `beyond_rigid_tissue_p99_um`: how far non-rigid / micro move tissue from the rigid map; covers tissue without landmarks.
  One section: tens of µm; hundreds of µm point to a failure. Serial sections move more
  (colon 1 → 2, good: 267 µm), so there it is a number to compare, not a test.
* H&E against fluorescence: the H&E is registered as hematoxylin with one fixed stain matrix (`valis.histo.Hematoxylin`),
  against its measured glass brightness (the Zeiss scans here: ~150–160, not VALIS' assumed 240); `registration.json` →
  `processors` records `glass` and the hematoxylin ceiling `h_max`.
* `crops_<stage>.jpg`: magenta reference nuclei, green moving nuclei moved by the map. Two serial sections never share all
  nuclei; look for shifted patterns, not for every nucleus.
* VALIS' own `error.csv` is not reported: with a given placement it measures nothing.
* A completed job is not a correct registration. Errors add up along chains.
* `scripts/view_landmarks.py RUN_DIR`: both input images side by side in napari with the automatic landmarks (numbered
  pairs); needs an environment with napari (neither the VALIS image nor the step 5 environment has it).

## Citation

The registration itself is VALIS. If you use this repository, cite the VALIS article:

> Gatenbee CD, Baker A-M, Prabhakaran S, Swinyard O, Slebos RJC, Mandal G, Mulholland E, Andor N, Marusyk A, Leedham S,
> Conejo-Garcia JR, Chung CH, Robertson-Tessi M, Graham TA, Anderson ARA. Virtual alignment of pathology image series
> for multi-gigapixel whole slide images. *Nature Communications* 14, 4502 (2023).
> [doi:10.1038/s41467-023-40218-9](https://doi.org/10.1038/s41467-023-40218-9)

and name the VALIS that ran: the fork [josenimo/valis](https://github.com/josenimo/valis) (Jose Nimo; VALIS 1.2.0 with
the fixes listed in its `README.histo.md`), release
[v1.2.2](https://github.com/josenimo/valis/releases/tag/v1.2.2), image digest from `valis_image.txt`. Every
`registration.json` records that digest and the code version of this repository, so a methods section can cite both
for each run.
