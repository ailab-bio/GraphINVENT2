#!/bin/bash -l
# Section B of RUN.md as one CPU job: download every raw source, build every
# corpus, and kekulize all of them as a pre-flight. Nothing here touches a GPU.
#
# Submit it from $GI2_ROOT, after `source scripts/cluster-env.sh`:
#
#   mkdir -p logs
#   sbatch -A "${NAISS_PROJECT}-cpu" scripts/fetch-and-build-data.sbatch
#
# `mkdir -p logs` FIRST: sbatch resolves the -o and -e paths before the script
# runs, so a missing directory means the job's output goes nowhere.
#
# THE `-cpu` SUFFIX IS NOT OPTIONAL: Arrhenius charges the CPU and fat nodes to
# <project>-cpu and the GPU nodes to <project>-gpu, and the account has to agree
# with the partition. The account comes from the command line rather than from
# this file, because it identifies a funded allocation and this repository is
# public.
#
# ON THE `cpu` PARTITION, WHICH IS ALSO WHERE THE RIGHT ARCHITECTURE IS. Nothing
# in this job touches a GPU, and on Arrhenius that is not merely a placement
# question: `cpu` and `fat` are x86-64 AMD Turin while `gpu` is aarch64 Grace,
# so this job runs the x86-64 image and a training job runs the aarch64 one.
# `cpu` is the default partition, so `-p` here is belt and braces rather than a
# requirement -- unlike on a GPU job, where omitting it silently gets CPU nodes.
# No `-C`: Arrhenius documents no node features.
#
# Charging: cores are billed individually on a shared CPU node and RAM arrives
# in proportion, with whichever is larger dictating the bill. 16 cores is what
# the builders can use -- they are single-threaded RDKit loops, so the rest of a
# 128-core node would be billed and idle.
#SBATCH -J gi2-data
#SBATCH -p cpu
#SBATCH -t 04:00:00
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -o logs/data-%j.out
#SBATCH -e logs/data-%j.err

# WHERE 4 HOURS COMES FROM. Measured 2026-12-16 on a laptop, per RUN.md's
# walltime procedure: the builders' curation path (parse, canonicalize, count
# heavy atoms, check elements) costs 0.24 ms per degrader-sized molecule, so the
# 1.33M-molecule combined corpus is about 6 minutes of CPU and every other
# corpus is smaller; kekulization costs 0.07 ms per drug-like molecule and
# 0.17 ms per degrader-sized one, about 5 minutes over every drug-like and
# degrader corpus -- plus the cage corpus, whose 6,018 stereochemistry-bearing
# 180-atom structures had not finished parsing after 35 minutes on a laptop and
# are the one part of this job with no measured cost at all. Call the compute an
# hour and a half with the x1.5 margin the procedure asks for, and expect the
# cage line to be where it sits.
# THE DOWNLOADS ARE THE UNPREDICTABLE PART: 223.6 MB from Zenodo, 177 MB of
# Batt-SLM through git-lfs, and the ZINC and TPDdb tables, over links whose
# bandwidth nobody here has measured. The rest of the 4 hours is that, and a
# job that finishes early is charged for what it used rather than what it asked
# for.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

echo "node:    $(hostname)"
echo "job:     ${SLURM_JOB_ID:-none}"
echo "cwd:     $(pwd -P)"
echo "started: $(date -Is)"
echo

# How to run Python. Inside the image on a cluster, the native interpreter on a
# laptop. The repository is bind-mounted INTO the image rather than baked into
# it, so an edited config or source file takes effect without a rebuild. No
# `--nv`: there is no GPU in this allocation and nothing here wants one.
if [ -n "${GI2_SIF_CPU:-}" ] && [ -f "${GI2_SIF_CPU}" ]; then
    PY=(apptainer exec -B "$(pwd -P)" "${GI2_SIF_CPU}" python)
    echo "python:  ${GI2_SIF_CPU}"
elif [ -x .venv/bin/python ]; then
    PY=(.venv/bin/python)
    echo "python:  .venv/bin/python (native route)"
else
    echo "FATAL: no interpreter. Build the x86-64 image (RUN.md step A3) so" >&2
    echo "that \$GI2_SIF_CPU points at a file, or make the native .venv" >&2
    echo "described in the same step. THE ARCHITECTURE MATTERS: this job runs" >&2
    echo "on the x86-64 cpu partition, and the aarch64 image built for the gpu" >&2
    echo "partition will not run here." >&2
    exit 1
fi
echo

# ---------------------------------------------------------------------------
# 1. the downloads
# ---------------------------------------------------------------------------
#
# `download_data.py` is stdlib-only and shells out to git and git-lfs, so it
# runs under the system python3 rather than inside the image -- git-lfs is not
# in the image and Batt-P30K.h5 is an LFS object.
#
# WHETHER A COMPUTE NODE CAN REACH THE INTERNET AT ALL IS UNVERIFIED on
# Berzelius, and this repository's container design assumes it cannot. So this
# stage probes first: reachable, and it downloads; unreachable, and it checks
# that a previous login-node download left every MANIFEST.json in place and
# carries on, or stops and says which is missing. Either way nothing silently
# builds a corpus from a half-fetched source.
SOURCES=(tpddb autotpd zinc battslm protac_splitter)

if curl -fsS --max-time 20 -o /dev/null https://zenodo.org/ 2>/dev/null; then
    echo "== network reachable from this node; downloading"
    for source in "${SOURCES[@]}"; do
        python3 scripts/download_data.py --source "${source}"
    done
else
    echo "== no outbound network from this node; using what is already in data/raw"
    missing=""
    missing_flags=""
    for source in "${SOURCES[@]}"; do
        if [ ! -f "data/raw/${source}/MANIFEST.json" ]; then
            missing="${missing} ${source}"
            missing_flags="${missing_flags} --source ${source}"
        fi
    done
    if [ -n "${missing}" ]; then
        echo >&2
        echo "FATAL: these sources have no MANIFEST.json and cannot be" >&2
        echo "fetched from a compute node:${missing}" >&2
        echo >&2
        echo "Run the downloads on the LOGIN node, which does have network:" >&2
        echo "  python3 scripts/download_data.py${missing_flags}" >&2
        echo "then resubmit this job. RUN.md step B1 has the detail." >&2
        exit 1
    fi
    echo "   every source has a manifest; nothing to fetch"
fi
echo

# AutoTPD+ IS A LIVING DATABASE, updated monthly, and the manifest is the only
# record of which release a corpus was built from. Two pulls hours apart on
# 2026-12-15 returned different files, different sha256 and different row
# counts. Print it so the job log carries the release the corpora below came
# from.
echo "== AutoTPD+ release in use"
"${PY[@]}" -c "
import json
m = json.load(open('data/raw/autotpd/MANIFEST.json'))
print('   retrieved', m.get('retrieved_utc'))
for name, rec in sorted(m.get('files', {}).items()):
    print(f\"   {name}  {rec.get('bytes')} bytes  {str(rec.get('sha256'))[:16]}\")
"
echo

# ---------------------------------------------------------------------------
# 2. the corpora
# ---------------------------------------------------------------------------
#
# ZINC250k FIRST. All three priors name data/datasets/zinc250k/zinc250k.smi as
# their smiles_file, so without it every job in RUN.md section D fails on a
# missing input -- three preprocess jobs and three multi-day training runs. The
# output filename is derived from the directory name, so the directory has to
# be `zinc250k` exactly.
echo "== zinc250k"
"${PY[@]}" scripts/zinc-create-dataset.py --output data/datasets/zinc250k

# --max-heavy-atoms is each program's max_n_nodes, so the corpus and the model's
# cap agree and an oversized molecule is excluded by the builder, with the count
# in PROVENANCE.json, rather than silently inside a preprocess run.
echo "== tpddb_protac_combined (the PROTAC task corpus: real + enumerated)"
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

# The conditional corpora are different datasets rather than a flag on the ones
# above: the class columns change the HDF5. The names and their ORDER have to
# match conditioning.properties in the experiment config, because the condition
# vector is built positionally from these columns.
echo "== tpddb_protac_cond"
"${PY[@]}" scripts/tpddb-create-dataset.py --modality protac --max-heavy-atoms 150 \
    --conditioning-classes SMARCA2,AR,KRAS \
    --output data/datasets/tpddb_protac_cond/

echo "== tpddb_glue_cond"
"${PY[@]}" scripts/tpddb-create-dataset.py --modality glue --max-heavy-atoms 75 \
    --conditioning-classes GSPT1,VAV1,CSNK1A1 \
    --output data/datasets/tpddb_glue_cond/

echo "== battslm and battp30k"
"${PY[@]}" scripts/battslm-create-dataset.py
"${PY[@]}" scripts/battp30k-create-dataset.py
echo

# ---------------------------------------------------------------------------
# 3. the pre-flights
# ---------------------------------------------------------------------------
#
# Kekulization before any preprocess job: the edge vocabulary has no aromatic
# channel, so preprocessing kekulizes every molecule and one that RDKit cannot
# kekulize raises and stops the run. Minutes here against 40 hours into a
# 1.3M-molecule job. Non-zero exit if anything fails, which `set -e` turns into
# a failed job rather than a line in a log nobody reads.
echo "== kekulization pre-flight"
"${PY[@]}" scripts/check-kekulization.py
echo

echo "== config resolution"
"${PY[@]}" scripts/check-experiments.py || true
echo
echo "finished: $(date -Is)"
echo
echo "Next: the counts above against RUN.md section B2's table, then section C"
echo "and section D. Nothing in this job needed a GPU; everything after it does."
