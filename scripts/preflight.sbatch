#!/bin/bash -l
# The two pre-flights, as a job. Kekulize every built corpus, then resolve every
# job config. Needs no GPU and no network, and runs on either partition.
#
#   mkdir -p logs
#   sbatch -A "$ARR_CPU" scripts/preflight.sbatch
#
# or, if a GPU allocation is what you can get:
#
#   sbatch -A "$ARR_GPU" -p gpu --gpus=1 scripts/preflight.sbatch
#
# WHY THIS IS A JOB AND NOT A LOGIN-NODE COMMAND. Kekulization parses every
# molecule of every corpus with RDKit, which at 1.33M degraders is minutes of
# solid CPU; the Arrhenius documentation reserves the login nodes for editing,
# submitting and small work, so this belongs on a compute node even though it
# finishes quickly. scripts/build-corpora.sbatch runs the same two checks at the
# end of a corpus build, and this script exists because they are also needed on
# their own: RUN.md B4 asks for kekulization before EVERY preprocess job, and a
# corpus build that fails part way through -- as the 2026-12-17 one did, at
# battslm -- takes both checks down with it under `set -e` and leaves good
# corpora unchecked.
#
# THE IMAGE COMES FROM `uname -m`, not from a flag, which is what lets one
# command serve both partitions: cpu and fat are x86-64 and gpu is aarch64, and
# an image built for one gives `exec format error` on the other. Nothing here
# wants a GPU, so no --nv is emitted even in a GPU allocation.
#
# Half an hour against about six minutes of measured work. Kekulization costs
# 0.07 ms per drug-like molecule and 0.17 ms per degrader-sized one (measured
# 2026-12-16), so ZINC250k is about 20 s and the combined PROTAC corpus about
# four minutes; check-experiments.py is seconds. RAISE IT IF A CAGE CORPUS IS ON
# DISK: those structures parse orders of magnitude more slowly and no
# measurement of them has ever finished.
#SBATCH -J gi2-preflight
#SBATCH -p cpu
#SBATCH -t 00:30:00
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -o logs/preflight-%j.out
#SBATCH -e logs/preflight-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

ARCH="$(uname -m)"
case "${ARCH}" in
    x86_64)  SIF="${GI2_SIF_CPU:-}"; SIF_VAR="GI2_SIF_CPU" ;;
    aarch64) SIF="${GI2_SIF_GPU:-}"; SIF_VAR="GI2_SIF_GPU" ;;
    *)
        echo "FATAL: unknown architecture ${ARCH}. This cluster is x86-64 on" >&2
        echo "the cpu and fat partitions and aarch64 on gpu." >&2
        exit 1 ;;
esac

echo "node:    $(hostname)  (${ARCH})"
echo "job:     ${SLURM_JOB_ID:-none}"
echo "started: $(date -Is)"

# The repository is bind-mounted rather than baked in, so an edited corpus or
# config takes effect with no rebuild. $GI2_DATA is bound too, for a data_root
# set outside the clone.
if [ -n "${SIF}" ] && [ -f "${SIF}" ]; then
    BINDS=(-B "$(pwd -P)")
    [ -n "${GI2_DATA:-}" ] && [ -d "${GI2_DATA}" ] && BINDS+=(-B "${GI2_DATA}")
    PY=(apptainer exec "${BINDS[@]}" "${SIF}" python)
    echo "python:  ${SIF}"
elif [ -x .venv/bin/python ]; then
    PY=(.venv/bin/python)
    echo "python:  .venv/bin/python (native route)"
else
    echo "FATAL: no interpreter. \$${SIF_VAR} must point at the ${ARCH} image" >&2
    echo "(RUN.md step A3), or .venv/bin/python must exist for the native" >&2
    echo "route. This node is ${ARCH}; the other partition's image will not" >&2
    echo "run here." >&2
    exit 1
fi
echo

# The edge vocabulary is SINGLE/DOUBLE/TRIPLE/DATIVE with no aromatic channel,
# so preprocessing kekulizes every molecule and one RDKit cannot kekulize stops
# the run. Four minutes here against forty hours into a 1.3M-molecule job. It
# exits non-zero on a failure, which `set -e` turns into a failed job rather
# than a line in a log nobody reads.
echo "== kekulization pre-flight"
"${PY[@]}" scripts/check-kekulization.py
echo

# `|| true` because this one REPORTS rather than gates: most of its findings are
# split directories that do not exist until the preprocess job writing them has
# run, which is the normal state of a tree mid-run and not a defect. Read the
# summary lines; see RUN.md B5 for which of them mean something.
echo "== config resolution"
"${PY[@]}" scripts/check-experiments.py || true
echo
echo "finished: $(date -Is)"
