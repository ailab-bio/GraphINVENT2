#!/bin/bash -l
# The first thing to submit on a new cluster. Runs in well under ten minutes
# and stops at the first failure, naming it.
#
#   # containerized, which is the default way to run on a cluster:
#   GRAPHINVENT_SIF=$PWD/graphinvent.sif sbatch -A <your-project> \
#       scripts/cluster_selftest.sbatch
#
#   # or against a native venv:
#   sbatch -A <your-project> scripts/cluster_selftest.sbatch
#
# The account is passed on the command line rather than written here, because
# it is the one value that differs per person. Everything else matches the
# slurm: block in config/defaults.yaml; edit both together if you change one.
#
# No `#SBATCH -p`: Berzelius has one default partition and its own documented
# batch script names none. On Arrhenius add `-p gpu` here and raise `-c` to 72.
#SBATCH -J gi2-selftest
#SBATCH -t 00:20:00
#SBATCH -n 1
#SBATCH -c 14
#SBATCH --gpus=1
#SBATCH -o selftest-%j.out
#SBATCH -e selftest-%j.err

set -euo pipefail

export MPLBACKEND=Agg
export QT_QPA_PLATFORM=offscreen

cd "${SLURM_SUBMIT_DIR:-$PWD}"

echo "node:    $(hostname)"
echo "job:     ${SLURM_JOB_ID:-none}"
nvidia-smi || echo "nvidia-smi unavailable"
echo

# Containerized when GRAPHINVENT_SIF names an image, native otherwise. The
# whole point of this job is to find out whether the environment works, so it
# has to exercise the same one the real jobs will use.
if [ -n "${GRAPHINVENT_SIF:-}" ]; then
    echo "image:   $GRAPHINVENT_SIF"
    srun apptainer exec --nv -B "$PWD" "$GRAPHINVENT_SIF" \
        python scripts/cluster_selftest.py --require-cuda
else
    echo "image:   none; using .venv"
    source .venv/bin/activate
    srun python scripts/cluster_selftest.py --require-cuda
fi
