#!/bin/bash -l
# The first thing to submit on a new cluster. Runs in well under ten minutes
# and stops at the first failure, naming it.
#
# Submit it from $PROJ_ROOT, after `source scripts/cluster-env.sh`:
#
#   GRAPHINVENT_SIF=$PROJ_SIF sbatch -A $BZ_PROJECT scripts/cluster_selftest.sbatch
#
# or, against a native venv instead of the image:
#
#   sbatch -A $BZ_PROJECT scripts/cluster_selftest.sbatch
#
# The account comes from the command line rather than from this file: it
# identifies a funded project and this repository is public. Everything else
# matches the slurm: block in config/defaults.yaml; edit both together.
#
# WHAT THIS PROVES, and the reason to run it before anything expensive: the
# account is chargeable, the image exists and its imports work, --nv reaches a
# real GPU, and /proj is readable AND WRITABLE from inside the container. Those
# four are what every later job assumes and none of them is checked anywhere
# else.
#
# No `#SBATCH -p`: a GPU job needs none on Berzelius, where the default
# partition is correct. `-C thin` picks the 40 GB A100, which is ample here and
# costs half of fat. On Hopper drop the -C line and set -c 14.
#SBATCH -J gi2-selftest
#SBATCH -t 00:20:00
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gpus=1
#SBATCH -C "thin"
#SBATCH -o selftest-%j.out
#SBATCH -e selftest-%j.err

set -euo pipefail

export MPLBACKEND=Agg
export QT_QPA_PLATFORM=offscreen

cd "${SLURM_SUBMIT_DIR:-$PWD}"

echo "node:    $(hostname)"
echo "job:     ${SLURM_JOB_ID:-none}"
echo "cwd:     $(pwd -P)"
nvidia-smi || echo "nvidia-smi unavailable"
echo

# Check 0: the right filesystem. Everything downstream writes here, and a clone
# in $HOME fails on the 20 GB quota hours later rather than now.
case "$(pwd -P)" in
    /proj/*) echo "storage: OK, running from the project filesystem" ;;
    *)  echo "FATAL: submitted from $(pwd -P), which is not under /proj." >&2
        echo "The clone, the image and all output belong on the project" >&2
        echo "filesystem. See scripts/cluster-env.sh for the three areas." >&2
        exit 1 ;;
esac

# Check 0b: /proj is writable from inside the container. Apptainer binds /proj
# automatically on Berzelius, so this should pass without any -B -- and if the
# automatic bind ever stops happening, every job fails at its first write
# instead of here.
if [ -n "${GRAPHINVENT_SIF:-}" ]; then
    _probe="$(pwd -P)/.selftest-write-probe.$$"
    if srun apptainer exec --nv "$GRAPHINVENT_SIF" \
            sh -c "echo ok > '$_probe' && cat '$_probe'" >/dev/null 2>&1; then
        echo "bind:    OK, /proj is writable from inside the image"
        rm -f "$_probe"
    else
        echo "FATAL: cannot write to $(pwd -P) from inside the image." >&2
        echo "Berzelius binds /proj, /scratch, /tmp, \$HOME and \$PWD" >&2
        echo "automatically; if that has changed, add -B /proj to the" >&2
        echo "apptainer exec line in submit.py." >&2
        rm -f "$_probe"
        exit 1
    fi
fi
echo

# Containerized when GRAPHINVENT_SIF names an image, native otherwise. The
# whole point of this job is to find out whether the environment works, so it
# has to exercise the same one the real jobs will use.
if [ -n "${GRAPHINVENT_SIF:-}" ]; then
    echo "image:   $GRAPHINVENT_SIF"
    # -B "$PWD" is redundant on Berzelius, which binds $PWD and /proj already,
    # and is kept because it costs nothing and makes the script portable to a
    # cluster that does not.
    srun apptainer exec --nv -B "$PWD" "$GRAPHINVENT_SIF" \
        python scripts/cluster_selftest.py --require-cuda
else
    echo "image:   none; using .venv"
    source .venv/bin/activate
    srun python scripts/cluster_selftest.py --require-cuda
fi
