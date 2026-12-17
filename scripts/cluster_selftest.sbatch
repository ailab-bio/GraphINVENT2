#!/bin/bash -l
# The first thing to submit on a new cluster. Runs in well under ten minutes
# and stops at the first failure, naming it.
#
# Submit it from $GI2_ROOT, after `source scripts/cluster-env.sh`:
#
#   mkdir -p logs   # sbatch resolves -o before the script runs
#   GRAPHINVENT_SIF=$GI2_SIF_GPU sbatch -A "$ARR_GPU" scripts/cluster_selftest.sbatch
#
# or, against a native venv instead of the image:
#
#   sbatch -A "$ARR_GPU" scripts/cluster_selftest.sbatch
#
# THE GPU ACCOUNT, NOT THE CPU ONE: Arrhenius charges the GPU nodes to
# <project>-gpu and the CPU and fat nodes to <project>-cpu, and the account has
# to agree with the partition. `$ARR_GPU` holds that whole string (RUN.md step
# A1); `"${NAISS_PROJECT}-gpu"` is the same thing if you keep only the base.
# Either way it comes from the command line rather than from this file, because
# it identifies a funded allocation and this repository is public. Everything
# else matches the slurm: block in config/defaults.yaml; edit both together.
#
# WHAT THIS PROVES, and the reason to run it before anything expensive: the
# account is chargeable, the image exists and its imports work on the GPU
# partition's aarch64 nodes, --nv reaches a real GH200, and project storage is
# readable AND WRITABLE from inside the container. Those four are what every
# later job assumes and none of them is checked anywhere else.
#
# `-p gpu` IS REQUIRED: `cpu` is Arrhenius' default partition, so a job that
# names none gets x86-64 CPU nodes and no GPU -- which here would fail check 2
# confusingly rather than obviously. No `-C`: the documentation names no node
# features on this cluster. `-c 16` matches config/defaults.yaml: one GPU's
# share of a 4-GPU, 72-core Grace node is 18, so 16 sits just under it, and the
# `-c 72` in the Arrhenius example goes with an 8-GPU whole-machine job.
#SBATCH -J gi2-selftest
#SBATCH -t 00:20:00
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gpus=1
#SBATCH -p gpu
#SBATCH -o logs/selftest-%j.out
#SBATCH -e logs/selftest-%j.err

set -euo pipefail

export MPLBACKEND=Agg
export QT_QPA_PLATFORM=offscreen
# Matplotlib writes a font cache on first import and defaults to
# $HOME/.config/matplotlib. Inside the image that resolved to /root during the
# build -- "is not a writable directory", observed 2026-12-16 -- and in a job it
# lands in a 30 GiB home with a 500,000-file quota. Point it somewhere local and
# writable instead: this costs nothing, removes the warning from every job log,
# and is set HERE rather than in the image, so it needs no rebuild.
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-${USER}-${SLURM_JOB_ID:-local}"

cd "${SLURM_SUBMIT_DIR:-$PWD}"

echo "node:    $(hostname)"
echo "job:     ${SLURM_JOB_ID:-none}"
echo "cwd:     $(pwd -P)"
nvidia-smi || echo "nvidia-smi unavailable"
echo

# Check 0: the right filesystem. Everything downstream writes here; a clone in
# $HOME fails on a 30 GiB quota NSC does not grow, hours later rather than
# now, and Apptainer on Arrhenius refuses to run an image stored there at all.
case "$(pwd -P)" in
    /nobackup/*) echo "storage: OK, running from project storage" ;;
    *)  echo "FATAL: submitted from $(pwd -P), not under /nobackup." >&2
        echo "The clone, both images and all output belong on project" >&2
        echo "storage. See scripts/cluster-env.sh for the three areas." >&2
        exit 1 ;;
esac

# Check 0b: project storage is writable from inside the container. The bind is
# explicit here rather than assumed -- Arrhenius documents no automatic bind
# list -- so if it ever stops working, this fails rather than every job at its
# first write.
if [ -n "${GRAPHINVENT_SIF:-}" ]; then
    _probe="$(pwd -P)/.selftest-write-probe.$$"
    if srun apptainer exec --nv -B "$(pwd -P)" "$GRAPHINVENT_SIF" \
            sh -c "echo ok > '$_probe' && cat '$_probe'" >/dev/null 2>&1; then
        echo "bind:    OK, project storage is writable from inside the image"
        rm -f "$_probe"
    else
        echo "FATAL: cannot write to $(pwd -P) from inside the image." >&2
        echo "Add -B /nobackup to the apptainer exec line in submit.py if" >&2
        echo "the bind below is not enough; Arrhenius documents no automatic" >&2
        echo "bind list, so nothing here relies on one." >&2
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
    # -B "$PWD" explicitly: Arrhenius documents no automatic bind list, and it
    # costs nothing where one exists.
    srun apptainer exec --nv -B "$PWD" "$GRAPHINVENT_SIF" \
        python scripts/cluster_selftest.py --require-cuda
else
    echo "image:   none; using .venv"
    source .venv/bin/activate
    srun python scripts/cluster_selftest.py --require-cuda
fi
