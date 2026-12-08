"""Run the steps of one config in order, each as its own process (one VALIS registration per process: memory).

    python run.py CONFIG.yml [--steps prepare,place,...]        (VALIS image)

Order as slurm/submit.sh: prepare, place, landmarks, register (and register --swap with inverse: register), qc,
spatialdata; a chain config: chain, landmarks, qc, spatialdata. Every step skips what is finished, so calling run.py
again continues after a failure. It stops at the first failing step and exits with its code.
Step 5 (spatialdata) runs in the valis_pipeline_spatialdata environment, which is not in the VALIS image: its python
from --spatialdata-python or VALIS_PIPELINE_SPATIALDATA_PYTHON. From the image, run the other steps with --steps and
then `run.py CONFIG --steps spatialdata` with that python (README). Automatic landmarks across modalities start from
the placement; without one they are skipped, and qc reports without them.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from config import load

SCRIPTS = Path(__file__).resolve().parent
STEPS = {"chain": "chain.py", "prepare": "prepare.py", "place": "place.py", "landmarks": "landmarks.py",
         "register": "register.py", "qc": "qc.py", "spatialdata": "to_spatialdata.py"}


def order(config):
    """[(step, arguments)] in the order the steps depend on each other."""
    if config["chain"]:
        return [("chain", []), ("landmarks", []), ("qc", []), ("spatialdata", [])]
    swap = [("register", ["--swap"])] if config["inverse"] == "register" else []
    return [("prepare", []), ("place", []), ("landmarks", []), ("register", [])] + swap + [("qc", []), ("spatialdata", [])]


def landmarks_start(config):
    """None if landmarks.py has a start (as its main() decides), otherwise why not."""
    run_dir = config["run_dir"]
    kinds = {json.loads((run_dir / "inputs" / f"{config[role]['name']}.json").read_text())["kind"] for role in ("reference", "moving")}
    placement = json.loads((run_dir / "placement.json").read_text())
    if len(kinds) == 2 and "reference_um_to_moving_um" not in placement:
        return "H&E against fluorescence without a placement"
    return None


def main():
    parser = argparse.ArgumentParser(description="All steps of one config, in order")
    parser.add_argument("config")
    parser.add_argument("--steps", help=f"comma-separated subset of {', '.join(STEPS)}; run in the usual order")
    parser.add_argument("--spatialdata-python", default=os.environ.get("VALIS_PIPELINE_SPATIALDATA_PYTHON"),
                        help="python of the valis_pipeline_spatialdata environment, for step 5")
    args = parser.parse_args()
    config = load(args.config)
    steps = order(config)
    if args.steps:
        wanted = args.steps.split(",")
        unknown = [s for s in wanted if s not in STEPS]
        if unknown:
            parser.error(f"unknown steps {unknown}; steps are {list(STEPS)}")
        steps = [(step, extra) for step, extra in steps if step in wanted]
    if any(step == "spatialdata" for step, _ in steps) and not args.spatialdata_python:
        parser.error("step 5 needs --spatialdata-python or VALIS_PIPELINE_SPATIALDATA_PYTHON")
    for step, extra in steps:
        if step == "landmarks" and (reason := landmarks_start(config)):
            print(f"run.py: landmarks skipped: {reason}", flush=True)
            continue
        python = args.spatialdata_python if step == "spatialdata" else sys.executable
        command = [python, str(SCRIPTS / STEPS[step]), args.config] + extra
        print(f"run.py: {' '.join(command)}", flush=True)
        clock = time.time()
        code = subprocess.run(command).returncode
        print(f"run.py: {step}{' ' + ' '.join(extra) if extra else ''} exit {code} after {(time.time() - clock) / 60:.1f} min", flush=True)
        if code:
            sys.exit(code)


if __name__ == "__main__":
    main()
