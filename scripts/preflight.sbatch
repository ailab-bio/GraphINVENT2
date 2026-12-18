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
# TWO HOURS, and the order below is what the first run got wrong rather than the
# number. Measured on a cpu node 2026-12-18: the eight non-cage corpora are
# 1,760,582 molecules and were all checked inside 30 minutes, so under about
# 1 ms per molecule -- some five times the 0.07-0.17 ms measured on a laptop,
# which is the figure to distrust. `cage_organic` is next in the script's order
# and ran until the 30-minute wall without finishing: 6,018
# stereochemistry-bearing 180-heavy-atom structures, whose parse cost is
# UNMEASURED and known to exceed 35 minutes. Two hours is therefore sized for the
# organic corpora with room to spare and is NOT a claim that the cages fit in it.
#SBATCH -J gi2-preflight
#SBATCH -p cpu
#SBATCH -t 02:00:00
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

# CHEAP CHECK FIRST, and that ordering is load-bearing rather than tidy. This one
# is seconds; kekulization is minutes to hours depending on which corpora are on
# disk. With kekulization first, the 2026-12-18 run spent its whole walltime in
# `cage_organic` and was killed before this ever ran -- so a timeout in the
# expensive check cost the cheap one too, and the job reported nothing about the
# configs at all.
#
# `|| true` because this REPORTS rather than gates: most of its findings are
# split directories that do not exist until the preprocess job writing them has
# run, which is the normal state of a tree mid-run and not a defect. Read the
# summary lines; see RUN.md B5 for which of them mean something.
echo "== config resolution"
"${PY[@]}" scripts/check-experiments.py || true
echo

# The edge vocabulary is SINGLE/DOUBLE/TRIPLE/DATIVE with no aromatic channel,
# so preprocessing kekulizes every molecule and one RDKit cannot kekulize stops
# the run. Minutes here against forty hours into a 1.3M-molecule job. It exits
# non-zero on a failure, which `set -e` turns into a failed job rather than a
# line in a log nobody reads.
#
# It walks the corpora in the order `CORPORA` lists them, cages LAST, so a
# timeout inside a cage parse leaves every organic corpus already reported. Read
# the per-corpus lines rather than only the exit status: a job killed in
# `cage_organic` has still answered the question every preprocess job before the
# cage program depends on.
echo "== kekulization pre-flight"
"${PY[@]}" scripts/check-kekulization.py
echo

# REPORTS, does not gate -- there is nothing a corpus can get WRONG here.
# Stereochemistry in a corpus is information; the number that matters is how much
# of it the current `use_chirality: false` throws away, and whether two
# stereoisomers of one molecule are therefore the same training example twice.
# Measured 2026-12-18: 63.1% of ZINC250k molecules carry stereochemistry and
# 0.66% of its rows collapse to a graph another row already supplies; for
# `tpddb_protac` that collapse is 7.04%. Last, because it is the only step here
# whose output is a decision for the maintainer rather than a pass or a failure.
echo "== stereochemistry report"
"${PY[@]}" scripts/check-stereochemistry.py || true
echo
echo "finished: $(date -Is)"
