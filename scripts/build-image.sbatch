#!/bin/bash -l
# Build one of the two Apptainer images as a BATCH job, so it queues instead of
# holding an interactive session. Submit it from $GI2_ROOT, after `gi2`:
#
#   mkdir -p logs
#   sbatch -A "$ARR_GPU" -p gpu --gpus=1 -t 03:00:00 scripts/build-image.sbatch gpu
#   sbatch -A "$ARR_CPU" -p cpu -n 1 -c 16 -t 03:00:00 scripts/build-image.sbatch cpu
#
# The account, partition and resources come from the command line because they
# differ between the two builds and an account identifies a funded allocation,
# which this public repository does not carry. Everything that is the same for
# both -- the definition, the cache location, the checks -- is below.
#
# WHY A BATCH JOB AT ALL. The build needs a node of the target architecture, not
# a human: `apptainer build` reads container/graphinvent.def, runs %post and
# writes a .sif. An interactive session gives the same thing while you wait for
# it, and on a busy cluster the wait is the expensive part.
#
# `mkdir -p logs` FIRST: sbatch resolves -o and -e before the script runs, so a
# missing directory means the output goes nowhere.
#SBATCH -J gi2-build
#SBATCH -o logs/build-%j.out
#SBATCH -e logs/build-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"

TARGET="${1:-}"
case "${TARGET}" in
    gpu) SIF="${GI2_SIF_GPU:-}"; SIF_VAR="GI2_SIF_GPU"; WANT_ARCH="aarch64" ;;
    cpu) SIF="${GI2_SIF_CPU:-}"; SIF_VAR="GI2_SIF_CPU"; WANT_ARCH="x86_64"  ;;
    *)
        echo "FATAL: say which image to build: gpu or cpu." >&2
        echo >&2
        echo "  sbatch -A \"\$ARR_GPU\" -p gpu --gpus=1 -t 03:00:00 \\" >&2
        echo "      scripts/build-image.sbatch gpu" >&2
        echo "  sbatch -A \"\$ARR_CPU\" -p cpu -n 1 -c 16 -t 03:00:00 \\" >&2
        echo "      scripts/build-image.sbatch cpu" >&2
        exit 1 ;;
esac

# No `${TARGET^^}` anywhere in this script: parameter-case expansion is a bash 4
# feature, and a laptop reading it under macOS's bash 3.2 gets `bad
# substitution` in place of the message it was meant to print.
if [ -z "${SIF}" ]; then
    echo "FATAL: \$${SIF_VAR} is not set in this job's environment." >&2
    echo "sbatch copies your shell's environment, so either it is set in" >&2
    echo "~/.bashrc (RUN.md step A1) or it is set nowhere." >&2
    exit 1
fi

# THE ARCHITECTURE CHECK, and it is the reason this script takes an argument
# rather than guessing. The gpu partition is aarch64 and cpu/fat are x86-64, so
# submitting the gpu build to the cpu partition would quietly write an x86-64
# image to $GI2_SIF_GPU -- an image that then fails every training job with
# `exec format error`, hours later, on a node nobody is watching.
HAVE_ARCH="$(uname -m)"
if [ "${HAVE_ARCH}" != "${WANT_ARCH}" ]; then
    echo "FATAL: asked for the ${TARGET} image, which must be ${WANT_ARCH}," >&2
    echo "but this node is ${HAVE_ARCH}." >&2
    echo >&2
    echo "  the gpu partition is aarch64 (GH200 with Arm Grace)" >&2
    echo "  the cpu and fat partitions are x86-64 (AMD Turin)" >&2
    echo >&2
    echo "Check the -p and the argument agree, and resubmit." >&2
    exit 1
fi

# Apptainer's cache defaults to ~/.apptainer, and a 19 GiB image against a
# 30 GiB home quota fails partway through. Set here rather than sourced from
# scripts/cluster-env.sh, which is written to `return` on a bad session and
# would abort this script under `set -e` for reasons that have nothing to do
# with the build.
export APPTAINER_TMPDIR="/scratch/local/${USER}-apptainer"
export APPTAINER_CACHEDIR="${APPTAINER_TMPDIR}/cache"
mkdir -p "${APPTAINER_CACHEDIR}"

echo "node:     $(hostname)  (${HAVE_ARCH})"
echo "job:      ${SLURM_JOB_ID:-none}"
echo "target:   ${TARGET} -> ${SIF}"
echo "cache:    ${APPTAINER_CACHEDIR}"
echo "started:  $(date -Is)"
echo

# --fakeroot is the unprivileged build, and Arrhenius permits it: the aarch64
# image was built this way on a gpu node on 2026-12-17. The x86-64 build has not
# been tried. If it ever stops with a permission error, try the same line without
# --fakeroot before concluding anything.
apptainer build --fakeroot "${SIF}" container/graphinvent.def

echo
echo "finished: $(date -Is)"
ls -l "${SIF}"

# The same check RUN.md step A3 asks for, run here while a node of the right
# architecture is still under us -- the aarch64 image cannot be checked from a
# login node at all.
apptainer exec "${SIF}" python -c "
import platform, torch
print('image:', platform.machine(), 'torch', torch.__version__, 'cuda', torch.version.cuda)
assert torch.version.cuda is not None, 'CPU-only torch: see container/graphinvent.def'
"
echo "PASS: ${TARGET} image built and imports a CUDA-enabled torch."
