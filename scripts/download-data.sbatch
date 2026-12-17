#!/bin/bash -l
# Download every raw source into data/raw/. Needs no image and no GPU:
# download_data.py imports nothing outside the standard library and shells out
# to git and git-lfs.
#
#   mkdir -p logs
#   sbatch -A "$ARR_CPU" scripts/download-data.sbatch
#
# The login node is the quicker route, because it needs no queue and is the one
# place outbound network is documented to work:
#
#   python3 scripts/download_data.py
#
# Submit this instead when you would rather queue the wait than hold a terminal.
# It is separate from scripts/build-corpora.sbatch for two reasons: the
# downloads can run before the x86-64 image exists, and rebuilding one corpus
# should not re-fetch 400 MB.
#
# The account is passed on the command line rather than written here, because it
# names a funded allocation and this repository is public. It must carry -cpu to
# match -p cpu; $ARR_CPU holds that whole string (RUN.md step A1).
#
# Two hours is the download, not the compute: a 223.6 MB Zenodo archive, 177 MB
# of Batt-SLM through git-lfs, and the ZINC and TPDdb tables, over links whose
# bandwidth nobody here has measured. A job that finishes early is charged for
# what it used.
#SBATCH -J gi2-download
#SBATCH -p cpu
#SBATCH -t 02:00:00
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -o logs/download-%j.out
#SBATCH -e logs/download-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

echo "node:    $(hostname)"
echo "job:     ${SLURM_JOB_ID:-none}"
echo "started: $(date -Is)"
echo

# Whether an Arrhenius compute node can reach the internet is undocumented, and
# the container design assumes it cannot. Probe rather than discover it halfway
# through: a failure here costs the queue wait and nothing else.
if ! curl -fsS --max-time 20 -o /dev/null https://zenodo.org/ 2>/dev/null; then
    echo "FATAL: no outbound network from this node." >&2
    echo "Run the downloads on the login node instead:" >&2
    echo "    python3 scripts/download_data.py" >&2
    exit 1
fi

python3 scripts/download_data.py

# AutoTPD+ is a living database on a monthly release cycle, and the manifest is
# the only record of which release a corpus was built from. Two pulls hours
# apart on 2026-12-15 returned different files and different row counts, so
# print it: the job log is then the provenance of everything built next.
echo
echo "== AutoTPD+ release in use"
python3 -c "
import json
m = json.load(open('data/raw/autotpd/MANIFEST.json'))
print('   retrieved', m.get('retrieved_utc'))
for name, rec in sorted(m.get('files', {}).items()):
    print(f\"   {name}  {rec.get('bytes')} bytes  {str(rec.get('sha256'))[:16]}\")
"

echo
echo "finished: $(date -Is)"
echo "Next: scripts/build-corpora.sbatch, which needs the x86-64 image."
