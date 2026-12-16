# evaluation

Landmark-free measurements of structural agreement for registrations that already exist, so that parameters and approaches
can be compared. This is an extension: it is not one of the pipeline's steps and changes nothing in a run folder. It
evaluates the supplied alignment as it is; it never searches for a better shift or refines a registration.

| Metric | What agrees | Configurations (separate results) | Direction |
|---|---|---|---|
| `surface_dice` | outlines of the tissue mask and of each class | tolerance 2, 5, 10, 25, 50 µm | higher is better |
| `local_ncc` | local intensity pattern (signed Pearson r in windows) | Gaussian σ 0, 2, 10, 50, 100 µm | higher is better |
| `ngf` | orientation of edges | σ 2, 10, 50 µm | higher is better |
| `mind` | local self-similarity (MIND descriptor) | offset 4 µm / patch 2 µm; 16 µm / 8 µm | lower is better |

Nothing is combined. There is no overall score, no averaging over tolerances or scales and no choice of a best scale
afterwards. The definitions, thresholds and pixel statuses are at the top of each module (`surface_dice.py`,
`local_ncc.py`, `ngf.py`, `mind.py`).

These are measurements of structural agreement, not accuracy. Real differences between serial sections (other nuclei,
tears, folds) lower them even when a registration is right. The landmarks of `qc.py` and visual checks are still needed.

## Run

```bash
apptainer exec "$VALIS_SIF" python evaluation/tests.py                     # synthetic tests, seconds
apptainer exec "$VALIS_SIF" python evaluation/evaluate.py EVALUATION.yml
# cluster, from the repository folder (site settings as for the pipeline: slurm/env.sh):
sbatch --job-name=evaluation --cpus-per-task=4 --mem=64G --time=12:00:00 --output=evaluation_%j.log \
       --export=ALL,REPO=$PWD slurm/step.sbatch image ../evaluation/evaluate.py EVALUATION.yml
```

```yaml
outdir: /path/to/registrations/evaluation/if_to_he
pairs:
  - name: if_to_he
    run: /path/to/registrations/if_to_he                            # fixed = its reference, moving = its moving image
    candidates:                                                     # each one is evaluated on the same fixed grid
      rigid: {stage: rigid}                                         # a map of this run
      micro: {stage: micro}
      micro_v2: {run: /path/.../if_to_he_v2, stage: micro}          # another run of the same two images
      other_tool: {map: other.npz, direction: moving_to_reference}  # a PointMap (.npz) or a matrix (.json, matrix_um)
      pulled: {image: .../spatialdata/he_on_if.ome.tif, um_per_px: 0.3458}   # an already warped moving image
    masks:                                                          # optional QuPath GeoJSON exports, per image
      reference: {tissue: t.geojson, classes: c.geojson, artifacts: a.geojson, fiducials: f.geojson, regions: r.geojson}
      moving: {tissue: ..., classes: ..., artifacts: ..., fiducials: ...}
# every setting below is optional (defaults shown)
grid_um: 1.0
tile_px: 2048
map_um: 20
mount: ""                    # prefix for absolute image paths, e.g. /Volumes for a mounted share
structural: {percentiles: [1, 99]}
acquisition: {min_fill_area_um2: 10000}
tissue_mask: {smooth_um: 25, min_object_um2: 10000, min_hole_um2: 2500}
surface_dice: {tolerances_um: [2, 5, 10, 25, 50], censor_um: 2, holes: keep, piece_px: 0.25}     # holes: keep | fill
local_ncc: {sigmas_um: [0, 2, 10, 50, 100], min_window_um: 64, window_per_sigma: 6, stride_fraction: 0.25,
            min_valid_fraction: 0.9, min_fixed_variance: 1.0e-4, moving_variance_floor: 1.0e-8}
ngf: {sigmas_um: [2, 10, 50], epsilon_fraction: 0.1, epsilon_percentile: 90, threshold_in_epsilon: 1.0}
mind: {configs: [{offset_um: 4, patch_sigma_um: 2}, {offset_um: 16, patch_sigma_um: 8}], variance_floor: 1.0e-6, min_variation: 1.0e-4}
```

Candidates from other runs must use the same two images (same source file, pixel size, scene and channel). They may
have them the other way round, in which case the run's other map direction is used.

Memory and time: the whole fixed image is held on the grid. A 19 × 15 mm section on the laptop at `grid_um: 2` used
3.7 GB peak and took 36 s to prepare plus ~2.3 min per candidate. At 1 µm that is four times the pixels, so about 15 GB and
~10 min per candidate: run it on the cluster. On the laptop the 2 µm tolerance and σ 0–2 µm lose their meaning.

## Conventions

* **Transformation:** T maps fixed µm to moving µm (target → source, the pipeline's `reference_to_moving` maps), and the
  warped image is W(x) = M(T(x)). Maps in the other direction are inverted (`direction: moving_to_reference`; PointMaps
  numerically, as in `register.py`). µm follow `scripts/images.py`.
* **Grid:** the fixed image, area-averaged to `grid_um` (anti-aliased), read once. The moving image is read once on its
  own `grid_um` grid and then sampled once through T: bilinear for intensities, nearest neighbour for masks. Lengths are
  converted to pixels per axis (anisotropic spacing works), and the lengths actually used are recorded.
* **Structural images:** for H&E, hematoxylin optical density against the measured glass brightness. For IF, the run's
  registration channel (the DNA channel), never another channel. Each is normalised to [0, 1] with percentiles 1–99
  over the valid tissue of the original image, once per image.
* **Validity:**
  * Unscanned areas (the fill value in large connected regions), artifacts and out-of-bounds warp are invalid.
  * A warped pixel is valid only when all four pixels of its bilinear support are valid. Out-of-bounds pixels never
    become background.
  * Every Gaussian, derivative, window, patch and descriptor must have fully valid support; otherwise the location gets
    a status instead of a value.
* **Tissue:** automatic (Otsu of the smoothed nuclear signal; for IF of its logarithm) unless a QuPath tissue export
  is given. Linear Otsu on a DNA channel finds only nucleus-dense tissue: on Orion CRC10 a quarter of the slide, Dice
  0.62 with the H&E mask, and the true map scored Surface Dice 0.33 at 50 µm. On a log scale it finds the tissue
  (Dice 0.92).
* **Surface Dice across modalities.** Even then, the outlines of an automatic Hoechst mask and an automatic
  hematoxylin mask differ by tens of µm everywhere. On Orion CRC10 the true map scored 0.017 at 2 µm and 0.52 at 50 µm,
  the same as a 11 µm/px non-rigid map. So for H&E against IF, Surface Dice ranks registrations only with QuPath
  annotations of the same structures on both images (`masks:`). The intensity metrics do rank them (local NCC σ 2 µm:
  true map 0.91, non-rigid 0.20, rigid 0.05). Intensity metrics
  are evaluated on the fixed tissue. Moving data must be valid there, but need not be called tissue, so that a
  misregistration onto glass is scored rather than hidden.
* **Surface Dice:**
  * It uses the fixed and the warped moving mask, both untrimmed.
  * Outline pieces near invalid data, crop edges, artifacts and fiducial holes are censored, and their length is
    reported.
  * Regions select outline pieces by their midpoint and never cut the masks.

## Output (`outdir/`)

```
results.csv / results.json   one record per pair x candidate x metric x configuration x class x region:
                             score (surface_dice) or mean / median / p10 (p90 for mind), direction, status,
                             evaluated area and fraction of the fixed tissue, counts per pixel or window status,
                             effective parameters, transformation used; NaN in the csv is null in the json
aggregate.csv                each pair-level value summarised over pairs (n_pairs, mean, median, min, max): every pair counts once
maps/<pair>/<candidate>/     local maps (.npz: map, step_um_yx, first_centre_um_yx on the fixed image, about)
pairs/<pair>.json            grid, structural images, glass, normalisation, tissue masks, NGF epsilon of each pair
evaluation.json              settings and code version
```

## Reading the results

* Compare candidates **within one pair and one configuration**. Values at different scales or tolerances are different
  measurements.
* Always read the coverage (`evaluated_fraction_of_tissue`, `windows_moving_support`, `pixels_moving_support`). A
  candidate that loses tissue to out-of-bounds warp is scored on less tissue.
* In `local_ncc`, `windows_moving_degenerate` are windows where the warped image is flat: they score r = 0.
* In `mind`, `pixels_moving_flat` are pixels where the warped image has no local structure: they are scored, not skipped.
* H&E against IF: hematoxylin and DAPI are both nuclear, but they are not the same signal (stroma, intensities), so
  absolute values are lower than for H&E against H&E. The ranking of candidates is the useful part.
