"""Tests of the four metrics on synthetic images (no pytest needed).

    python evaluation/tests.py          (VALIS image)
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_ncc  # noqa: E402
import mind  # noqa: E402
import ngf  # noqa: E402
from common import Collector, pixels, run_tiled, shifted  # noqa: E402
from inputs import warp  # noqa: E402
from surface_dice import surface_dice  # noqa: E402

SPACING = (1.0, 1.0)
TAUS = [2, 5, 10, 25, 50]


def blobs(shape=(240, 260), seed=0, sigma=3.0):
    """An asymmetric textured image in [0, 1]: random points smoothed, plus a gradient."""
    from scipy.ndimage import gaussian_filter
    image = gaussian_filter(np.random.default_rng(seed).random(shape), sigma)
    image += np.linspace(0, 0.02, shape[1])[None, :]
    return ((image - image.min()) / np.ptp(image)).astype(np.float32)


def disk(shape, centre, radius):
    y, x = np.ogrid[:shape[0], :shape[1]]
    return (y - centre[0]) ** 2 + (x - centre[1]) ** 2 <= radius ** 2


def everything(shape):
    return np.ones(shape, bool)


def ncc(fixed, warped, warped_valid=None, sigma=0, tile_px=2048, spacing=SPACING, **kwargs):
    ones = everything(fixed.shape)
    return local_ncc.local_ncc(fixed, warped, ones, ones, ones if warped_valid is None else warped_valid, spacing, sigma,
                               tile_px=tile_px, **kwargs)


def per_pixel(module, fixed, warped, warped_valid=None, tile_px=4096, **kwargs):
    ones = everything(fixed.shape)
    valid = ones if warped_valid is None else warped_valid
    if module is ngf:
        eps = ngf.epsilon(fixed, ones, ones, SPACING, kwargs["sigma"])
        compute, reach = ngf.ngf(fixed, warped, ones, ones, valid, SPACING, kwargs["sigma"], eps, eps), ngf.halo(kwargs["sigma"], SPACING)
    else:
        compute = mind.mind(fixed, warped, ones, ones, valid, SPACING, kwargs["offset"], kwargs["patch"])
        reach = mind.halo(kwargs["offset"], kwargs["patch"], SPACING)
    collector = run_tiled(compute, fixed.shape, reach, tile_px, Collector({"whole": ones}, fixed.shape, 4, module.STATUS))
    return collector.region_values("whole"), collector.status_counts("whole")


def sd(fixed, warped, invalid=None, spacing=SPACING, **kwargs):
    invalid = np.zeros(fixed.shape, bool) if invalid is None else invalid
    return {r["parameters"]["tolerance_um"]: r for r in surface_dice(fixed, warped, invalid, spacing, TAUS, **kwargs)}


# --- tests
def test_identical_images():
    image = blobs()
    r, status, _, _ = ncc(image, image, sigma=2)
    evaluated = status == local_ncc.STATUS.index("evaluated")
    assert evaluated.sum() > 10 and np.allclose(r[evaluated], 1, atol=1e-4), r[evaluated].min()
    values, _ = per_pixel(ngf, image, image, sigma=2)
    assert len(values) > 1000 and np.allclose(values, 1, atol=1e-5)
    values, counts = per_pixel(mind, image, image, offset=4, patch=2)
    assert counts["evaluated"] > 1000 and np.allclose(values, 0, atol=1e-6)


def test_identical_masks():
    mask = disk((200, 200), (100, 90), 60)
    results = sd(mask, mask)
    assert all(math.isclose(results[t]["score"], 1.0) for t in TAUS)


def test_known_separation_and_monotonic():
    a, b = disk((200, 200), (100, 100), 50), disk((200, 200), (100, 100), 56)  # outlines 6 µm apart everywhere
    scores = [sd(a, b)[t]["score"] for t in TAUS]
    assert scores[0] < 0.02 and scores[1] < 0.05 and scores[2] == 1.0 and scores[3] == 1.0, scores
    assert all(x <= y for x, y in zip(scores, scores[1:]))
    rows = np.arange(100)[:, None] * np.ones((1, 80))
    above, lower = rows < 40, rows < 46  # straight outlines, exactly 6 µm apart; ends at the array border are censored
    results = sd(above, lower)
    assert results[5]["score"] == 0.0 and results[10]["score"] == 1.0
    assert results[5]["censored_fixed_um"] > 0  # outline pieces at the crop edges


def test_anisotropic_spacing():
    rows = np.arange(100)[:, None] * np.ones((1, 80))
    a, b = rows < 40, rows < 43  # 3 rows apart
    assert sd(a, b, spacing=(2.0, 1.0))[5]["score"] == 0.0 and sd(a, b, spacing=(2.0, 1.0))[10]["score"] == 1.0  # 6 µm
    assert sd(a, b, spacing=(1.0, 2.0))[5]["score"] == 1.0  # 3 µm
    length = sd(a, a, spacing=(2.0, 1.0))[2]["outline_fixed_um"]
    assert abs(length - sd(a, a, spacing=(1.0, 2.0))[2]["outline_fixed_um"] / 2) < 3  # horizontal outline: x spacing counts
    assert pixels(8, (2.0, 1.0)) == (4, 8)
    assert mind.offsets(4, (2.0, 1.0))[4] == (2, 4)
    half, stride, used = local_ncc.geometry(10, (2.0, 1.0), 64, 6, 0.25)
    assert half == (16, 32) and stride == (8, 16) and used["window_um"] == [66.0, 65.0]


def test_empty_masks():
    empty, mask = np.zeros((100, 100), bool), disk((100, 100), (50, 50), 20)
    both = sd(empty, empty)[5]
    assert math.isnan(both["score"]) and both["status"].startswith("undefined")
    assert sd(mask, empty)[50]["score"] == 0.0 and sd(empty, mask)[2]["score"] == 0.0
    invalid = np.ones((100, 100), bool)
    assert sd(mask, mask, invalid=invalid)[5]["status"] == "undefined: no outline left after censoring"


def test_constant_images():
    image, flat = blobs(), np.full((240, 260), 0.5, np.float32)
    r, status, _, _ = ncc(flat, image)
    assert (status <= local_ncc.STATUS.index("fixed_variance")).all() and np.isnan(r).all()
    r, status, _, _ = ncc(image, flat)
    degenerate = status == local_ncc.STATUS.index("moving_degenerate")
    assert degenerate.sum() > 10 and (r[degenerate] == 0).all()
    assert math.isnan(ngf.epsilon(flat, everything(flat.shape), everything(flat.shape), SPACING, 2))
    values, counts = per_pixel(mind, flat, image, offset=4, patch=2)
    assert len(values) == 0 and counts["fixed_flat"] > 0
    values, counts = per_pixel(mind, image, flat, offset=4, patch=2)
    assert counts["moving_flat"] > 1000 and values.mean() > 0.05  # flagged, still evaluated, and it costs


def test_invalid_warp_and_overlap():
    image, shape = blobs(), (240, 260)
    moving = dict(frame=dict(um_per_px=1.0), image=image, valid=everything(shape), tissue=everything(shape),
                  artifacts=np.zeros(shape, bool), fiducials=np.zeros(shape, bool), classes={})
    shift = lambda xy: np.asarray(xy, float) + [100.0, 0.0]  # half the fixed grid maps beyond the moving image
    warped = warp(moving, shift, dict(um_per_px=1.0), shape, 1.0)
    assert not warped["valid"][:, 160:].any() and warped["valid"][:, :159].all()
    assert not warped["tissue"][:, 160:].any() and (warped["image"][:, 160:] == 0).all()  # out of bounds: no background
    nan_map = lambda xy: np.where(np.asarray(xy)[:, :1] > 50, np.nan, np.asarray(xy, float))
    assert not warp(moving, nan_map, dict(um_per_px=1.0), shape, 1.0)["valid"][:, 52:].any()
    r, status, _, _ = ncc(image, warped["image"], warped["valid"])
    assert (status == local_ncc.STATUS.index("moving_support")).sum() > 0
    values, counts = per_pixel(ngf, image, warped["image"], warped["valid"], sigma=2)
    assert sum(counts.values()) == 240 * 260 and counts["moving_support"] > 0.9 * 100 * 240  # every pixel accounted for
    tissue = disk(shape, (120, 130), 100)
    results = sd(tissue, warped["tissue"] & disk(shape, (120, 230), 100), invalid=~warped["valid"])
    assert results[5]["censored_warped_um"] > 0 and results[5]["censored_fixed_um"] > 0


def test_tiles_match_whole():
    image, other = blobs(), blobs(seed=1)
    for sigma in (0, 10):
        whole = ncc(image, other, sigma=sigma, tile_px=4096)
        tiled = ncc(image, other, sigma=sigma, tile_px=40)
        assert np.array_equal(whole[1], tiled[1]) and np.allclose(whole[0], tiled[0], equal_nan=True, atol=1e-6)
    for module, kwargs in ((ngf, dict(sigma=2)), (mind, dict(offset=16, patch=8))):
        whole = per_pixel(module, image, other, tile_px=4096, **kwargs)
        tiled = per_pixel(module, image, other, tile_px=36, **kwargs)
        assert whole[1] == tiled[1] and np.allclose(np.sort(whole[0]), np.sort(tiled[0]), atol=1e-5)


def test_tissue_mask_ignores_specks():
    from inputs import tissue_mask
    tissue = disk((300, 300), (150, 150), 100)
    signal = np.where(tissue, np.random.default_rng(0).uniform(0, 0.8, tissue.shape), 0).astype(np.float32)
    signal[100, :] = 5.2  # 0.33 % very dark specks (one Zeiss H&E scan: 0.28 %): unclipped Otsu puts the threshold above all tissue
    mask = tissue_mask(signal, everything(signal.shape), SPACING, smooth_um=0, min_object_um2=100, min_hole_um2=2000)
    outside = ~disk((300, 300), (150, 150), 101)
    outside[98:103] = False  # the specks themselves are bright
    assert mask[disk((300, 300), (150, 150), 80)].all() and not mask[outside].any()  # unclipped: no tissue at all


def test_fluorescence_tissue_on_log_scale():
    from inputs import tissue_mask
    tissue, dense = disk((300, 300), (150, 150), 120), disk((300, 300), (150, 110), 50)
    signal = np.where(dense, 5000.0, np.where(tissue, 300.0, 0.0)).astype(np.float32)  # DNA: tumour, stroma, glass at 0
    args = (everything(signal.shape), SPACING)
    linear = tissue_mask(signal, *args, smooth_um=0, min_object_um2=100, min_hole_um2=100)
    logged = tissue_mask(signal, *args, smooth_um=0, min_object_um2=100, min_hole_um2=100, log=True)
    assert np.array_equal(linear, dense) and np.array_equal(logged, tissue)  # linear Otsu: only the dense part


def test_sensitivity_to_shift():
    image = blobs(shape=(300, 300), seed=3)
    results = []
    for dx in (0, 2, 6):
        moved = shifted(image, 0, dx)
        valid = np.ones(image.shape, bool)
        if dx:
            valid[:, -dx:] = False
        r, status, _, _ = ncc(image, moved, valid, sigma=0)
        ngf_values, _ = per_pixel(ngf, image, moved, valid, sigma=2)
        mind_values, _ = per_pixel(mind, image, moved, valid, offset=4, patch=2)
        results.append((np.nanmedian(r), ngf_values.mean(), mind_values.mean()))
    (r0, n0, m0), (r2, n2, m2), (r6, n6, m6) = results
    assert r0 > r2 > r6 and n0 > n2 and n0 > n6 and m0 < m2 and m0 < m6, results


def test_names_are_text():
    import yaml
    from evaluate import check_names
    check_names(yaml.safe_load("pairs: [{name: '1_2', candidates: {rigid: {stage: rigid}}}]"), "e.yml")
    for text in ("pairs: [{name: 1_2, candidates: {rigid: {stage: rigid}}}]", "pairs: [{name: a, candidates: {1.20: {stage: rigid}}}]"):
        try:
            check_names(yaml.safe_load(text), "e.yml")
        except SystemExit as error:
            assert "names are text" in str(error), error
        else:
            raise AssertionError(f"no error for {text}")


if __name__ == "__main__":
    failed = 0
    for name, test in [(k, v) for k, v in globals().items() if k.startswith("test_")]:
        try:
            test()
            print(f"ok    {name}")
        except AssertionError as error:
            failed += 1
            print(f"FAIL  {name}: {error}")
    sys.exit(1 if failed else 0)
