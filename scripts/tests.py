"""Tests of the pipeline scripts on small synthetic files (no pytest needed).

    python scripts/tests.py          in both: the VALIS image (steps 1-4) and the valis_pipeline_spatialdata
                                     environment (step 5); a test that needs the other one says so and is skipped
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import load  # noqa: E402
from prepare import describe_tiff  # noqa: E402


def channels_tiff(folder, names=None, n=2):
    """A small CYX OME-TIFF, 0.5 µm per pixel; channel names only if given."""
    path = Path(folder) / "if.ome.tif"
    metadata = {"axes": "CYX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5}
    if names:
        metadata["Channel"] = {"Name": names}
    tifffile.imwrite(path, np.zeros((n, 64, 80), np.uint16), metadata=metadata)
    return path


def config_file(folder, reference):
    path = Path(folder) / "config.yml"
    path.write_text(yaml.safe_dump({"name": "t", "outdir": str(folder), "reference": {"name": "if", **reference},
                                    "moving": {"name": "he", "path": "he.svs"}}))
    return path


class Skip(Exception):
    pass


def needs_step5_environment():
    import zarr
    if tuple(int(v) for v in zarr.__version__.split(".")[:2]) < (3, 1):  # tifffile's zarr store fails on zarr 3.0
        raise Skip("step 5: valis_pipeline_spatialdata environment")


def raises(function, text):
    try:
        function()
    except (ValueError, SystemExit) as error:
        assert text in str(error), f"{text!r} not in {error}"
        return
    raise AssertionError(f"no error containing {text!r}")


def test_channel_index_without_names():
    with tempfile.TemporaryDirectory() as folder:
        frame = describe_tiff(channels_tiff(folder), {"channel_index": 1})
        assert frame["channel_index"] == 1 and frame["channel"] == "channel 1" and frame["kind"] == "fluorescence", frame
        assert (frame["width_px"], frame["height_px"], frame["um_per_px"]) == (80, 64, 0.5), frame


def test_channel_index_keeps_a_name():
    with tempfile.TemporaryDirectory() as folder:
        frame = describe_tiff(channels_tiff(folder, ["DAPI", "CD3"]), {"channel_index": 0})
        assert (frame["channel"], frame["channel_index"]) == ("DAPI", 0), frame


def test_channel_by_name_unchanged():
    with tempfile.TemporaryDirectory() as folder:
        frame = describe_tiff(channels_tiff(folder, ["DAPI", "CD3"]), {"channel": "CD3"})
        assert list(frame) == ["um_per_px", "width_px", "height_px", "kind", "channel", "channel_index"], frame
        assert (frame["channel"], frame["channel_index"]) == ("CD3", 1), frame


def test_channel_index_out_of_range():
    with tempfile.TemporaryDirectory() as folder:
        raises(lambda: describe_tiff(channels_tiff(folder), {"channel_index": 2}), "has 2 channels")


def test_unnamed_channels_need_an_index():
    with tempfile.TemporaryDirectory() as folder:
        raises(lambda: describe_tiff(channels_tiff(folder), {"channel": "DAPI"}), "or channel_index")


def test_config_channel_index_checks():
    with tempfile.TemporaryDirectory() as folder:
        assert load(config_file(folder, {"path": "if.ome.tif", "channel_index": 0}))["reference"]["channel_index"] == 0
        for bad in ({"channel_index": 0, "channel": "DAPI"}, {"channel_index": -1}, {"channel_index": "0"}, {"channel_index": True}):
            raises(lambda: load(config_file(folder, {"path": "if.ome.tif", **bad})), "channel_index is a whole number")


def test_config_names_are_text():
    with tempfile.TemporaryDirectory() as folder:
        path = config_file(folder, {"path": "if.ome.tif"})
        path.write_text(path.read_text().replace("name: t", "name: 1_2"))
        raises(lambda: load(path), "names are text")


def identity_run(folder, **settings):
    """A finished run of an RGB H&E onto a fluorescence image with an identity rigid map, both 0.5 µm per pixel."""
    import json
    folder = Path(folder)
    he = np.random.default_rng(0).integers(0, 255, (64, 80, 3), dtype=np.uint8)
    tifffile.imwrite(folder / "he.ome.tif", he, photometric="rgb", metadata={"axes": "YXS", "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5})
    config = {"name": "run", "outdir": str(folder), "reference": {"name": "if", "path": str(channels_tiff(folder)), "channel_index": 0},
              "moving": {"name": "he", "path": str(folder / "he.ome.tif")}, **settings}
    (folder / "config.yml").write_text(yaml.safe_dump(config))
    run = folder / "run"
    (run / "inputs").mkdir(parents=True)
    (run / "maps/rigid").mkdir(parents=True)
    frame = dict(um_per_px=0.5, width_px=80, height_px=64, source_origin_px=[0, 0])
    (run / "inputs/if.json").write_text(json.dumps(dict(frame, name="if", image=config["reference"]["path"], kind="fluorescence",
                                                         channel="channel 0", channel_index=0)))
    (run / "inputs/he.json").write_text(json.dumps(dict(frame, name="he", image=str(folder / "he.ome.tif"), kind="brightfield", channel=None)))
    (run / "maps/rigid/if_to_he.json").write_text(json.dumps({"matrix_um": np.eye(3).tolist()}))
    (run / "registration.json").write_text(json.dumps({"state": "complete"}))
    return folder / "config.yml", run, he


def test_spatialdata_mode_none_writes_only_the_tiff():
    import json
    needs_step5_environment()
    import to_spatialdata
    with tempfile.TemporaryDirectory() as folder:
        config, run, he = identity_run(folder, spatialdata_mode="none")
        argv, sys.argv = sys.argv, ["to_spatialdata.py", str(config)]
        try:
            to_spatialdata.main()
        finally:
            sys.argv = argv
        moved = tifffile.imread(run / "spatialdata/he_on_if.ome.tif")
        assert np.array_equal(moved, he), "an identity map must return the H&E unchanged"
        provenance = json.loads((run / "spatialdata/provenance.json").read_text())
        assert (provenance["state"], provenance["mode"], provenance["store"], provenance["elements"]) == ("complete", "none", None, []), provenance
        assert sorted(p.name for p in (run / "spatialdata").iterdir()) == ["he_on_if.ome.tif", "provenance.json"]
        assert "spatialdata" not in sys.modules and "dask" not in sys.modules


def test_spatialdata_mode_separate_still_writes_a_store():
    needs_step5_environment()
    import spatialdata as sd
    import to_spatialdata
    with tempfile.TemporaryDirectory() as folder:
        config, run, he = identity_run(folder, spatialdata_mode="separate")
        argv, sys.argv = sys.argv, ["to_spatialdata.py", str(config)]
        try:
            to_spatialdata.main()
        finally:
            sys.argv = argv
        sdata = sd.read_zarr(run / "spatialdata/run.zarr")
        assert list(sdata.images) == ["he_registered"], list(sdata.images)
        assert np.array_equal(np.asarray(to_spatialdata.full_resolution(sdata.images["he_registered"])).transpose(1, 2, 0), he)


def histo_output(folder, elements, segmented=None, cellpose_channels="DAPI"):
    """A histo outdir: <sample>.zarr with image elements (metadata only), the segmented one's OME-TIFF, and params."""
    import json
    outdir = Path(folder) / "histo"
    store = outdir / "s.zarr"
    attributes = {"cell_segmentation_image": segmented} if segmented else {}
    store.mkdir(parents=True)
    (store / "zarr.json").write_text(json.dumps({"attributes": attributes}))
    for name in elements:
        (store / "images" / name / "0").mkdir(parents=True)
        multiscale = {"datasets": [{"path": "0"}], "coordinateTransformations": [{"type": "identity", "output": {"name": "global"}}]}
        (store / "images" / name / "zarr.json").write_text(json.dumps({"attributes": {"ome": {"multiscales": [multiscale]}}}))
        (store / "images" / name / "0" / "zarr.json").write_text(json.dumps({"shape": [2, 64, 80]}))
    (outdir / "preprocessing/registration").mkdir(parents=True)
    channels_tiff(outdir, ["DAPI", "CD3"]).rename(outdir / "preprocessing/registration" / f"{segmented or elements[0]}.ome.tif")
    (outdir / "pipeline_info").mkdir()
    (outdir / "pipeline_info/params_2026-11-10_10-00-00.json").write_text(json.dumps({"cellpose_channels": cellpose_channels}))
    return {"name": "if", "histo": str(outdir), "sample": "s"}


def test_histo_store_with_a_second_image():
    from prepare import describe_histo
    with tempfile.TemporaryDirectory() as folder:
        path, frame = describe_histo(histo_output(folder, ["s", "s_he"], segmented="s"))
        assert (path.name, frame["spatialdata_image"], frame["channel"]) == ("s.ome.tif", "s", "DAPI"), (path, frame)
    with tempfile.TemporaryDirectory() as folder:
        raises(lambda: describe_histo(histo_output(folder, ["s", "s_he"])), "expected one image element")


def test_histo_channel_without_one_cellpose_channel():
    from prepare import describe_histo
    for value in (None, "DAPI,CD3", ["DAPI", "CD3"]):
        with tempfile.TemporaryDirectory() as folder:
            raises(lambda: describe_histo(histo_output(folder, ["s"], cellpose_channels=value)), "set channel or channel_index")
    with tempfile.TemporaryDirectory() as folder:
        _, frame = describe_histo({**histo_output(folder, ["s"], cellpose_channels=None), "channel_index": 1})
        assert (frame["channel"], frame["channel_index"]) == ("CD3", 1), frame


def test_code_version_outside_git():
    import shutil
    import subprocess
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "scripts").mkdir()
        shutil.copy(Path(__file__).resolve().parent / "config.py", Path(folder) / "scripts")
        command = [sys.executable, "-c", "import sys; sys.path.insert(0, 'scripts'); import config; print(config.code_version())"]
        found = subprocess.run(command, cwd=folder, capture_output=True, text=True, env={**os.environ, "VALIS_PIPELINE_VERSION": "abc1234"})
        assert found.stdout.strip() == "abc1234", found
    from config import code_version
    if shutil.which("git"):  # the VALIS image has none
        assert code_version() not in ("abc1234", "unknown")  # in the repository: git wins


def needs_valis():
    try:
        from valis import histo  # noqa: F401
    except ImportError:
        raise Skip("VALIS image (valis.histo of the josenimo/valis fork)")


def test_images_does_not_load_valis():
    import subprocess
    needs_valis()  # the other environment cannot import them at all (cv2)
    command = [sys.executable, "-c", "import sys; sys.path.insert(0, 'scripts'); import images, place, qc, landmarks; "
               "print(sorted({'valis', 'torch'} & set(sys.modules)))"]
    found = subprocess.run(command, cwd=Path(__file__).resolve().parent.parent, capture_output=True, text=True)
    assert found.returncode == 0 and found.stdout.strip() == "[]", found


def test_hematoxylin_as_before_the_fork():
    """images.hematoxylin (now valis.histo's) against the definition of the October and November runs."""
    needs_valis()
    from skimage.color import hed_from_rgb
    from images import hematoxylin
    rgb = np.random.default_rng(0).integers(0, 256, (200, 3), dtype=np.uint8)
    for glass in (150.0, 240.0):
        od = np.maximum(-np.log(np.maximum(rgb.astype(np.float32), 1) / glass), 0)
        before = np.maximum(od @ hed_from_rgb[:, 0].astype(np.float32), 0)
        found = hematoxylin(rgb, glass)
        assert found.dtype == np.float32 and np.allclose(found, before, rtol=1e-6, atol=1e-7), np.abs(found - before).max()


def test_valis_histo_as_register_uses_it():
    """The parts of valis.histo that register.py calls, with the arguments it passes: a newer image must keep them."""
    needs_valis()
    import inspect
    from valis import histo, preprocessing
    assert list(inspect.signature(histo.given_rigid).parameters) == ["px_to_um", "size_px", "fixed_um_to_other_um", "fixed", "other"]
    assert issubclass(histo.Hematoxylin, preprocessing.ImageProcesser)
    assert {"glass", "h_max"} <= set(inspect.signature(histo.Hematoxylin.process_image).parameters)
    from valis import warp_tools
    spline = warp_tools.warp_xy_non_rigid
    with histo.bilinear_points():
        assert warp_tools.warp_xy_non_rigid is not spline
    assert warp_tools.warp_xy_non_rigid is spline


STUB = '''import json, os, sys
from pathlib import Path
import yaml
config = yaml.safe_load(Path(sys.argv[1]).read_text())
run = Path(config["outdir"]) / config["name"]
run.mkdir(exist_ok=True)
with open(run / "calls.txt", "a") as log:
    log.write(" ".join([Path(sys.argv[0]).stem] + sys.argv[2:]) + "\\n")
if Path(sys.argv[0]).stem == "prepare":
    (run / "inputs").mkdir(exist_ok=True)
    for role, kind in (("reference", "fluorescence"), ("moving", os.environ.get("STUB_MOVING", "brightfield"))):
        (run / "inputs" / (config[role]["name"] + ".json")).write_text(json.dumps({"kind": kind}))
if Path(sys.argv[0]).stem == "place":
    (run / "placement.json").write_text(json.dumps({} if config.get("placement", "none") == "none" else {"reference_um_to_moving_um": 1}))
sys.exit(int(os.environ.get("STUB_FAIL_" + Path(sys.argv[0]).stem, 0)))
'''


def run_with_stubs(folder, settings, *arguments, environment=None):
    """run.py and config.py next to stub step scripts that log their calls; returns (exit code, calls)."""
    import shutil
    import subprocess
    folder = Path(folder)
    scripts = folder / "scripts"
    scripts.mkdir()
    for name in ("run.py", "config.py"):
        shutil.copy(Path(__file__).resolve().parent / name, scripts / name)
    for name in ("prepare", "place", "landmarks", "register", "qc", "to_spatialdata", "chain"):
        (scripts / f"{name}.py").write_text(STUB)
    config = config_file(folder, {"path": "if.ome.tif", "channel_index": 0})
    config.write_text(yaml.safe_dump({**yaml.safe_load(config.read_text()), **settings}))
    env = {**os.environ, "VALIS_PIPELINE_SPATIALDATA_PYTHON": sys.executable, **(environment or {})}
    code = subprocess.run([sys.executable, str(scripts / "run.py"), str(config), *arguments], env=env, capture_output=True).returncode
    calls = folder / "t" / "calls.txt"
    return code, calls.read_text().splitlines() if calls.exists() else []


def test_run_order_and_swap():
    with tempfile.TemporaryDirectory() as folder:
        code, calls = run_with_stubs(folder, {"placement": "search", "inverse": "register"})
        assert code == 0 and calls == ["prepare", "place", "landmarks", "register", "register --swap", "qc", "to_spatialdata"], (code, calls)


def test_run_skips_landmarks_without_a_placement_across_modalities():
    with tempfile.TemporaryDirectory() as folder:
        code, calls = run_with_stubs(folder, {})
        assert code == 0 and calls == ["prepare", "place", "register", "qc", "to_spatialdata"], (code, calls)
    with tempfile.TemporaryDirectory() as folder:  # same modality: SIFT start, landmarks run
        code, calls = run_with_stubs(folder, {}, environment={"STUB_MOVING": "fluorescence"})
        assert "landmarks" in calls, calls


def test_run_stops_at_a_failing_step():
    with tempfile.TemporaryDirectory() as folder:
        code, calls = run_with_stubs(folder, {"placement": "search"}, environment={"STUB_FAIL_register": "3"})
        assert code == 3 and calls == ["prepare", "place", "landmarks", "register"], (code, calls)


def test_run_steps_subset_and_errors():
    with tempfile.TemporaryDirectory() as folder:
        code, calls = run_with_stubs(folder, {"placement": "search"}, "--steps", "qc,prepare")
        assert code == 0 and calls == ["prepare", "qc"], (code, calls)
    with tempfile.TemporaryDirectory() as folder:
        code, calls = run_with_stubs(folder, {}, "--steps", "prepare,warp")
        assert code == 2 and calls == [], (code, calls)
    with tempfile.TemporaryDirectory() as folder:
        code, calls = run_with_stubs(folder, {}, environment={"VALIS_PIPELINE_SPATIALDATA_PYTHON": ""})
        assert code == 2 and calls == [], (code, calls)


if __name__ == "__main__":
    failed = 0
    for name, test in [(k, v) for k, v in globals().items() if k.startswith("test_")]:
        try:
            test()
            print(f"ok    {name}")
        except Skip as reason:
            print(f"skip  {name}: {reason}")
        except AssertionError as error:
            failed += 1
            print(f"FAIL  {name}: {error}")
    sys.exit(1 if failed else 0)
