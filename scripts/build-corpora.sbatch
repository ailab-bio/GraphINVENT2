#!/bin/bash -l
# Build every corpus from the raw downloads, then kekulize all of them as a
# pre-flight. Needs the x86-64 image; needs no GPU and no network.
#
#   mkdir -p logs
#   sbatch -A "$ARR_CPU" scripts/build-corpora.sbatch
#
# Run scripts/download-data.sbatch, or download_data.py on the login node,
# first: this job checks for the manifests and stops if any is missing.
#
# It does NOT preprocess anything. Building a corpus writes the shared .smi that
# everyone trains from; preprocessing turns one corpus into one split set and
# one HDF5 at one max_n_nodes, which is per experiment and belongs to whoever
# runs it. ZINC250k alone is preprocessed three times, once per prior.
#
# -A must carry -cpu to match -p cpu, and is passed on the command line because
# it names a funded allocation and this repository is public. The cpu partition
# is x86-64 while gpu is aarch64, so this job runs $GI2_SIF_CPU and a training
# job runs $GI2_SIF_GPU. 16 cores: the builders are single-threaded RDKit
# loops, and the rest of a 128-core node would be billed and idle.
#
# Three hours against about half an hour of measured work, as the walltime
# procedure asks. Measured 2026-12-16: the curation path costs 0.24 ms per
# degrader-sized molecule, so the 1.33M-molecule combined corpus is about six
# minutes and every other corpus is smaller, and kekulization costs 0.07 ms per
# drug-like molecule and 0.17 ms per degrader-sized one. If a cage corpus is on
# disk the pre-flight will dominate: those structures parse orders of magnitude
# more slowly, and no measurement of them has finished.
#SBATCH -J gi2-corpora
#SBATCH -p cpu
#SBATCH -t 03:00:00
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -o logs/corpora-%j.out
#SBATCH -e logs/corpora-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

echo "node:    $(hostname)"
echo "job:     ${SLURM_JOB_ID:-none}"
echo "started: $(date -Is)"

# The repository is bind-mounted into the image instead of baked into it, so an
# edited config or source file takes effect without a rebuild. $GI2_DATA is bound
# too, for a data_root set outside the clone. No --nv: there is no GPU here and
# nothing wants one.
if [ -n "${GI2_SIF_CPU:-}" ] && [ -f "${GI2_SIF_CPU}" ]; then
    BINDS=(-B "$(pwd -P)")
    [ -n "${GI2_DATA:-}" ] && [ -d "${GI2_DATA}" ] && BINDS+=(-B "${GI2_DATA}")
    PY=(apptainer exec "${BINDS[@]}" "${GI2_SIF_CPU}" python)
    echo "python:  ${GI2_SIF_CPU}"
elif [ -x .venv/bin/python ]; then
    PY=(.venv/bin/python)
    echo "python:  .venv/bin/python (native route)"
else
    echo "FATAL: no interpreter. Build the x86-64 image (RUN.md step A3) so" >&2
    echo "that \$GI2_SIF_CPU points at a file, or make the native .venv" >&2
    echo "described in the same step. The architecture matters: this job runs" >&2
    echo "on the x86-64 cpu partition, and the aarch64 image built for the gpu" >&2
    echo "partition will not run here." >&2
    exit 1
fi

missing=""
for source in tpddb autotpd zinc battslm protac_splitter; do
    [ -f "data/raw/${source}/MANIFEST.json" ] || missing="${missing} ${source}"
done
if [ -n "${missing}" ]; then
    echo "FATAL: no MANIFEST.json for:${missing}" >&2
    echo "Download first, on the login node or as a job:" >&2
    echo "    python3 scripts/download_data.py" >&2
    echo "    sbatch -A \"\$ARR_CPU\" scripts/download-data.sbatch" >&2
    exit 1
fi
echo

# ---------------------------------------------------------------------------
# the corpora
# ---------------------------------------------------------------------------
#
# ZINC250k first: all three priors name data/datasets/zinc250k/zinc250k.smi as
# their smiles_file, so without it every job in RUN.md section D fails on a
# missing input. The output filename is derived from the directory name, so the
# directory has to be `zinc250k` exactly.
echo "== zinc250k"
"${PY[@]}" scripts/zinc-create-dataset.py --output data/datasets/zinc250k

# --max-heavy-atoms is each program's max_n_nodes, so the corpus and the model's
# cap agree and an oversized molecule is excluded by the builder, with the count
# in PROVENANCE.json, rather than silently inside a preprocess run.
echo "== tpddb_protac_combined (real degraders + the enumerated library)"
"${PY[@]}" scripts/tpddb-create-dataset.py --modality protac \
    --max-heavy-atoms 150 \
    --enumerated-zip data/raw/protac_splitter/Datasets.zip \
    --output data/datasets/tpddb_protac_combined/

echo "== tpddb_protac (real degraders alone)"
"${PY[@]}" scripts/tpddb-create-dataset.py --modality protac \
    --max-heavy-atoms 150 --output data/datasets/tpddb_protac/

echo "== tpddb_glue"
"${PY[@]}" scripts/tpddb-create-dataset.py --modality glue \
    --max-heavy-atoms 75 --output data/datasets/tpddb_glue/

# The conditional corpora are separate datasets, not a flag on the ones above:
# the class columns change the HDF5. The names and their ORDER have to match
# conditioning.properties in the experiment config, because the condition vector
# is built positionally from these columns.
echo "== tpddb_protac_cond"
"${PY[@]}" scripts/tpddb-create-dataset.py --modality protac --max-heavy-atoms 150 \
    --conditioning-classes SMARCA2,AR,KRAS \
    --output data/datasets/tpddb_protac_cond/

echo "== tpddb_glue_cond"
"${PY[@]}" scripts/tpddb-create-dataset.py --modality glue --max-heavy-atoms 75 \
    --conditioning-classes GSPT1,VAV1,CSNK1A1 \
    --output data/datasets/tpddb_glue_cond/

# battp30k ONLY. `battslm-create-dataset.py` was called here until 2026-12-18
# with no arguments, which it refuses -- correctly, and the refusal took the two
# pre-flights below down with it under `set -e`, so six good corpora reported as
# a failed job with nothing checked.
#
# IT CANNOT BE BUILT HERE AT ALL, and that is the point of the refusal rather
# than a missing flag. Batt-P30K is a subset of Batt-SLM, 29,513 of 29,519, so
# the conditional experiment's test molecules have to be subtracted from this
# corpus or every conditional number is measured against its own training set;
# 403 of KBS-409's 409 known solvents are in it too, which is the rediscovery
# half of the same problem. Those test molecules do not exist until
# `battery_conditional/jobs/preprocess_conditional` has run, and that job reads
# `battp30k_dipole.smi`, which the line below writes. So the order is
# battp30k -> preprocess_conditional -> battslm, spanning two SLURM jobs, and no
# single corpus-build script can hold it. RUN.md B2 carries the invocation.
echo "== battp30k"
"${PY[@]}" scripts/battp30k-create-dataset.py
echo

# ---------------------------------------------------------------------------
# the pre-flights
# ---------------------------------------------------------------------------
#
# Kekulization before any preprocess job: the edge vocabulary has no aromatic
# channel, so preprocessing kekulizes every molecule and one RDKit cannot
# kekulize stops the run. Minutes here against 40 hours into a 1.3M-molecule
# job. Non-zero exit, which `set -e` turns into a failed job rather than a line
# in a log nobody reads.
echo "== kekulization pre-flight"
"${PY[@]}" scripts/check-kekulization.py
echo

echo "== config resolution"
"${PY[@]}" scripts/check-experiments.py || true
echo
echo "finished: $(date -Is)"
echo
echo "Check the counts above against RUN.md section B, then preprocess the"
echo "datasets your own experiments need."
