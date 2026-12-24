#!/bin/bash -l
# Fit every surrogate this repository trains: the three experiments/surrogate_*/
# fit.sh scripts, in one job. Needs no GPU. Runs on either partition.
#
#   mkdir -p logs
#   sbatch -A "$ARR_CPU" scripts/fit-surrogates.sbatch
#
# or, if a GPU allocation is what you can get:
#
#   sbatch -A "$ARR_GPU" -p gpu --gpus=1 scripts/fit-surrogates.sbatch
#
# WHAT IT PRODUCES, and none of it is in a clone: `*.pickle` is gitignored
# without exception, so every surrogate arrives by running this. The artifacts of
# record are the `.log` beside each pickle and each directory's PERFORMANCE.md,
# and those ARE committed -- see AGENTS.md, "No model artifact is committed".
#
# IT NEEDS OUTBOUND NETWORK. Each fit.sh re-pulls the TPDdb tables with
# `download_data.py --source tpddb` before building its labels, which Arrhenius
# permits from a compute node. TPDdb is updated in place, so expect
# `!! tpddb HAS MOVED` if the snapshot has changed since the corpora were built;
# that is reported, not fatal, and it means the LABELS are newer than the
# corpora. Rebuild the corpora before reading a fit against them as final.
#
# THE IMAGE COMES FROM `uname -m`, not from a flag: cpu and fat are x86-64 and
# gpu is aarch64, and the wrong image gives `exec format error` inside an
# allocation already waited for. Nothing here wants a GPU, so no --nv.
#
# Two hours. These are not the "minutes each" the checklist used to call them:
# the three scripts are 157, 206 and 38 lines and run about forty
# RandomForest fits between them -- per target and endpoint, the pooled
# warhead-scaffold-grouped and POI-grouped ensembles that are the actual reward,
# and the MG chemotype-selectivity classifier with its two ablations. Each fit is
# seconds to a minute on label tables of a few thousand rows at most, which is
# what makes the whole set cheap in absolute terms. 16 cores because the forests
# parallelize and the rest of a 128-core node would be billed and idle.
#SBATCH -J gi2-surrogates
#SBATCH -p cpu
#SBATCH -t 02:00:00
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -o logs/surrogates-%j.out
#SBATCH -e logs/surrogates-%j.err

set -uo pipefail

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

if [ -n "${SIF}" ] && [ -f "${SIF}" ]; then
    BINDS=(-B "$(pwd -P)")
    [ -n "${GI2_DATA:-}" ] && [ -d "${GI2_DATA}" ] && BINDS+=(-B "${GI2_DATA}")
    RUN=(apptainer exec "${BINDS[@]}" "${SIF}" bash)
    echo "python:  ${SIF}"
elif [ -x .venv/bin/python ]; then
    RUN=(bash)
    echo "python:  .venv/bin/python (native route)"
else
    echo "FATAL: no interpreter. \$${SIF_VAR} must point at the ${ARCH} image" >&2
    echo "(RUN.md step A3), or .venv/bin/python must exist for the native" >&2
    echo "route. This node is ${ARCH}; the other partition's image will not" >&2
    echo "run here." >&2
    exit 1
fi
echo

# NOT `set -e` across the three, deliberately, which is the one place this script
# departs from scripts/build-corpora.sbatch. The three fits are independent --
# different label tables, different experiments, no shared output -- so stopping
# at the first failure would throw away the other two and cost a second
# allocation to learn what one run could have told us. Each fit.sh carries its own
# `set -euo pipefail`, so a failure inside one still stops THAT script at the
# first bad step. The job still fails loudly: the status of each is printed and a
# non-zero exit is carried to the end.
# Fit all four surrogate experiments (completely separate from generative
# model training; run on CPU in parallel with GPU prior training and before any
# RL / goal_directed optimization jobs). Generative corpora retain all SMILES
# regardless of missing activity labels, so generative datasets are larger than
# the labeled surrogate tables fitted here.
failed=""
for e in surrogate_protac_optimization surrogate_protac_evaluation \
         surrogate_mg_optimization surrogate_mg_evaluation; do
    echo "== ${e}"
    if "${RUN[@]}" "experiments/${e}/fit.sh"; then
        echo "   ok"
    else
        status=$?
        echo "   FAILED, exit ${status}" >&2
        failed="${failed} ${e}"
    fi
    echo
done

echo "finished: $(date -Is)"
if [ -n "${failed}" ]; then
    echo >&2
    echo "FATAL: these fits failed:${failed}" >&2
    echo "Their own stderr is above. A fit that cannot build its label table is" >&2
    echo "a different problem from one that fits and scores badly -- the second" >&2
    echo "is a RESULT, reported in PERFORMANCE.md, not a job failure." >&2
    exit 1
fi

echo
echo "C3 IS A KILL POINT. Read the held-out within-target R-squared in"
echo "experiments/surrogate_protac_optimization/PERFORMANCE.md against the"
echo "mean-prediction baseline, NOT the pooled column -- the pooled figure is"
echo "mostly between-target variance and is worth nothing when the POI is fixed,"
echo "which it is in every campaign. If it does not beat the baseline then"
echo "protac_goal_directed and protac_selectivity do not run, and that is the"
echo "finding rather than something to retry."
