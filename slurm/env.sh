# Sourced by every job:  source env.sh image|spatialdata        sets PYTHON, the interpreter of that step
#   image        steps 1-4: python of the VALIS image (Apptainer), the image named in valis_image.txt
#   spatialdata  step 5: python of the environment of envs/spatialdata.yml
# Site settings, exported before submit.sh (e.g. in ~/.bashrc); nothing here is a default for one cluster:
#   VALIS_SIF        the pulled image:  apptainer pull valis_<version>.sif docker://$(cat valis_image.txt)
#   SPATIALDATA_ENV  folder of the valis_pipeline_spatialdata environment (conda env create -f envs/spatialdata.yml)
#   SCRATCH_ROOT     a large folder for temporary files: libvips and VALIS write many GB, a node's /tmp is too small
#   APPTAINER_BIND   folders the image must see (inputs, outdir, SCRATCH_ROOT, this checkout), unless the site binds them
case "$1" in
  image)
    : "${VALIS_SIF:?export VALIS_SIF, the image pulled from valis_image.txt (README)}"
    [ -f "$VALIS_SIF" ] || { echo "VALIS_SIF $VALIS_SIF does not exist" >&2; exit 1; }
    PYTHON=(apptainer exec "$VALIS_SIF" python) ;;
  spatialdata)
    : "${SPATIALDATA_ENV:?export SPATIALDATA_ENV, the folder of the valis_pipeline_spatialdata environment}"
    PYTHON=("$SPATIALDATA_ENV/bin/python") ;;
  *) echo "env.sh: image or spatialdata, not '$1'" >&2; exit 1 ;;
esac
: "${SCRATCH_ROOT:?export SCRATCH_ROOT, a large folder for temporary files}"
# The image has no git: the commit of this checkout and the image it should be are handed in (registration.json)
export VALIS_PIPELINE_VERSION=$(git -C "$REPO" describe --always --dirty)
export VALIS_IMAGE=$(cat "$REPO/valis_image.txt")
# One thread per numerical library; libvips and VALIS use the job's CPUs themselves. Apptainer passes all of these on.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/matplotlib
export VIPS_CONCURRENCY=${SLURM_CPUS_PER_TASK:-4}
export TMPDIR=$SCRATCH_ROOT/${SLURM_JOB_ID:-local}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
echo "host $(hostname), job ${SLURM_JOB_ID:-local}, code $VALIS_PIPELINE_VERSION, $1: ${VALIS_SIF:-$SPATIALDATA_ENV}"
