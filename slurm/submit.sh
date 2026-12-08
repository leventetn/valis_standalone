#!/bin/bash
# Submit every step for one config; each step waits for the previous one.
#   bash slurm/submit.sh CONFIG.yml            logs: logs/ next to CONFIG
# Finished steps are skipped, so after a failure (or after setting placement_check: confirmed) submit again.
# Resources: measured on the test runs (see README); raise --mem for micro_um: native on large slides.
# prepare: a CZI conversion holds 1/3 of the RGB scene in memory (an H&E scene of ~26 GB RGB: ~11 GB).
# Site settings: slurm/env.sh. SBATCH_EXTRA is added to every job (e.g. "--partition=... --constraint=...").
set -euo pipefail
CONFIG=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
REPO=$(cd "$(dirname "$0")/.." && pwd)
LOGS=$(dirname "$CONFIG")/logs
mkdir -p "$LOGS"

submit() {  # submit NAME AFTER RESOURCES... -- ENVIRONMENT SCRIPT [ARGUMENTS]
  local name=$1 after=$2; shift 2
  sbatch --parsable --job-name="$name" --output="$LOGS/%x_%j.log" --export=ALL,REPO="$REPO" ${SBATCH_EXTRA:-} \
         ${after:+--dependency=afterok:$after} "$@"
}
STEP="$REPO/slurm/step.sbatch"
if grep -Eq '^chain:' "$CONFIG"; then  # composed from finished runs: no prepare, place or register
  chain=$(submit chain "" --cpus-per-task=4 --mem=32G --time=4:00:00 "$STEP" image chain.py "$CONFIG")
  landmarks=$(submit landmarks "$chain" --cpus-per-task=2 --mem=32G --time=2:00:00 "$STEP" image landmarks.py "$CONFIG")
  qc=$(submit qc "$chain:$landmarks" --cpus-per-task=2 --mem=32G --time=2:00:00 "$STEP" image qc.py "$CONFIG")
  spatialdata=$(submit spatialdata "$chain" --cpus-per-task=8 --mem=64G --time=12:00:00 "$STEP" spatialdata to_spatialdata.py "$CONFIG")
  echo "chain $chain -> landmarks $landmarks -> qc $qc, spatialdata $spatialdata"
  exit 0
fi
prepare=$(submit prepare "" --cpus-per-task=4 --mem=32G --time=4:00:00 "$STEP" image prepare.py "$CONFIG")
place=$(submit place "$prepare" --cpus-per-task=2 --mem=16G --time=2:00:00 "$STEP" image place.py "$CONFIG")
landmarks=$(submit landmarks "$place" --cpus-per-task=2 --mem=32G --time=2:00:00 "$STEP" image landmarks.py "$CONFIG")
register=$(submit register "$place" --cpus-per-task=8 --mem=256G --time=24:00:00 "$STEP" image register.py "$CONFIG")
before_qc="$register:$landmarks"
if grep -Eq '^inverse:[[:space:]]*register' "$CONFIG"; then  # the moving -> reference maps from a second VALIS run
  swap=$(submit register_swap "$place" --cpus-per-task=8 --mem=256G --time=24:00:00 "$STEP" image register.py "$CONFIG" --swap)
  before_qc="$before_qc:$swap"
fi
qc=$(submit qc "$before_qc" --cpus-per-task=2 --mem=32G --time=2:00:00 "$STEP" image qc.py "$CONFIG")
spatialdata=$(submit spatialdata "$register" --cpus-per-task=8 --mem=64G --time=12:00:00 "$STEP" spatialdata to_spatialdata.py "$CONFIG")
echo "prepare $prepare -> place $place -> landmarks $landmarks + register $register ${swap:++ swap $swap }-> qc $qc, spatialdata $spatialdata"
