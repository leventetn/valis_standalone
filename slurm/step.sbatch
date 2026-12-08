#!/bin/bash
# One step of the pipeline. Submitted by submit.sh, which sets the resources and REPO.
#   step.sbatch image|spatialdata SCRIPT CONFIG [ARGUMENTS]
set -euo pipefail
source "$REPO/slurm/env.sh" "$1"
"${PYTHON[@]}" "$REPO/scripts/$2" "${@:3}"
