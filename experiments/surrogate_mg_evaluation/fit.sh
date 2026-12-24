#!/bin/bash
# surrogate_mg_evaluation: the oracle that rescores final glue molecules, refitted on all the data.
#
#   bash experiments/surrogate_mg_evaluation/fit.sh
#
# THIS CANNOT BE FITTED FROM TPD-DB AS IT STANDS. Measured 2026-10-19 by
# running scripts/tpddb-activity-labels.py --modality glue over every
# neosubstrate the conditional panel names:
#
#     target   pDC50 compounds   Dmax compounds
#     GSPT1    30                30
#     IKZF1     5                 5
#     IKZF3     1                 0
#     RBM39     0                 0
#
# The experiment plan's floor is about a hundred compounds. The largest glue
# target has thirty. A surrogate fitted on thirty compounds and held out by
# scaffold has a test set in the single digits, so its held-out number is not
# an estimate of anything, and by the kill criterion in this experiment's
# instructions it cannot drive mg_goal_directed.
#
# The script is written and runnable so the counts reproduce in one command,
# and so it works unchanged the day a larger glue activity set exists. It is
# deliberately not named in any goal-directed config.
# PANEL updated 2026-10-26 to the settled GSPT1/VAV1/CK1a trio from AGENTS.md;
# it looped over GSPT1/IKZF1/IKZF3/RBM39, which were chosen on molecule count.
# All three settled targets sit below the ~100-compound floor, which is why
# these fits are reported with their denominators and named in no reward.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

HERE=experiments/surrogate_mg_evaluation
# BOTH databases: merged TPDdb + AutoTPD+.
python scripts/download_data.py --source tpddb --source autotpd

mkdir -p "$HERE/pooled"

# Independent pooled evaluation surrogates for molecular glues (ExtraTrees,
# seed 42, Morgan radius 2 / 2048 bits + one-hot poi, ligase, cell_line).
for ENDPOINT in pdc50 dmax activity; do
  python scripts/tpddb-activity-labels.py --modality glue \
      --target all --endpoint "$ENDPOINT" \
      --output "data/surrogates/glue_pooled_${ENDPOINT}.tsv"

  THRESH_FLAG=()
  if [ "$ENDPOINT" = "activity" ]; then
    THRESH_FLAG=(--threshold 0.5)
  fi

  python scripts/train-surrogate.py \
      --input "data/surrogates/glue_pooled_${ENDPOINT}.tsv" \
      --smiles-column smiles --label-column "$ENDPOINT" \
      "${THRESH_FLAG[@]}" \
      --model-type et --radius 2 --n-bits 2048 \
      --split random --test-fraction 0.0001 --seed 42 \
      --count-fingerprint \
      --categorical cell_line --categorical ligase --categorical poi \
      --augment-unspecified cell_line --augment-unspecified ligase \
      --output "$HERE/pooled/${ENDPOINT}.pickle" \
      | tee "$HERE/pooled/${ENDPOINT}.log"
done

for PAIR in "GSPT1:gspt1" "VAV1:vav1" "CSNK1A1:ck1a"; do
  TARGET="${PAIR%%:*}"
  LOWER="${PAIR##*:}"
  for ENDPOINT in pdc50 dmax; do
    python scripts/tpddb-activity-labels.py --modality glue \
        --target "$TARGET" --endpoint "$ENDPOINT" \
        --output "data/surrogates/glue_${LOWER}_${ENDPOINT}.tsv" || continue

    python scripts/train-surrogate.py \
        --input "data/surrogates/glue_${LOWER}_${ENDPOINT}.tsv" \
        --smiles-column smiles --label-column "$ENDPOINT" \
        --model-type et --radius 2 --n-bits 2048 \
        --split random --test-fraction 0.0001 --seed 42 \
        --count-fingerprint --categorical cell_line --categorical ligase \
        --output "$HERE/${LOWER}_${ENDPOINT}.pickle" \
        | tee "$HERE/${LOWER}_${ENDPOINT}.log" || true
  done
done
