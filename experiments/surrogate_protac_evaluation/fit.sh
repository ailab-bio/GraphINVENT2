#!/bin/bash
# surrogate_protac_evaluation: the oracle that RESCORES final molecules and is
# never used for optimization.
#
#   bash experiments/surrogate_protac_evaluation/fit.sh
#
# The same featurization and model class as surrogate_protac_optimization,
# refitted on ALL the data including the test split. A large gap between the
# two on optimized molecules, when they agree on held-out real molecules, is
# evidence of exploitation rather than success. Feeding this model back into an
# optimization run would destroy that evidence, so it exists as its own
# experiment and its pickle is never named in a goal_directed `oracles:` block.
# PANEL updated 2026-10-26 to the settled SMARCA2/AR/KRAS trio; it looped over
# SMARCA2/AR/BTK before. No --cv here on purpose: this arm refits on all the
# data with --test-fraction 0.0001, so there is no held-out set and a grouped
# k-fold over it would report an in-sample number under a held-out name.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

HERE=experiments/surrogate_protac_evaluation
# BOTH databases: the labels are built from TPDdb and AutoTPD+ MERGED, since
# 2026-12-18. Both are living and updated in place, so both are re-pulled
# rather than reused from cache.
python scripts/download_data.py --source tpddb --source autotpd

mkdir -p "$HERE/pooled"

# Independent pooled evaluation surrogates for PROTACs (ExtraTrees, seed 42,
# Morgan radius 8 / 2048 bits + one-hot poi, ligase, cell_line). Rescores
# final generated molecules without depending on external TACK ensembles.
for ENDPOINT in pdc50 dmax activity; do
  python scripts/tpddb-activity-labels.py \
      --target all --endpoint "$ENDPOINT" \
      --output "data/surrogates/pooled_${ENDPOINT}.tsv"

  THRESH_FLAG=()
  if [ "$ENDPOINT" = "activity" ]; then
    THRESH_FLAG=(--threshold 0.5)
  fi

  python scripts/train-surrogate.py \
      --input "data/surrogates/pooled_${ENDPOINT}.tsv" \
      --smiles-column smiles --label-column "$ENDPOINT" \
      "${THRESH_FLAG[@]}" \
      --model-type et --radius 8 --n-bits 2048 \
      --split random --test-fraction 0.0001 --seed 42 \
      --count-fingerprint \
      --categorical cell_line --categorical ligase --categorical poi \
      --augment-unspecified cell_line --augment-unspecified ligase \
      --output "$HERE/pooled/${ENDPOINT}.pickle" \
      | tee "$HERE/pooled/${ENDPOINT}.log"
done

for TARGET in SMARCA2 AR KRAS BCL2L1 PARP1; do
  LOWER=$(echo "$TARGET" | tr '[:upper:]' '[:lower:]')
  for ENDPOINT in pdc50 dmax; do
    if ! python scripts/tpddb-activity-labels.py \
        --target "$TARGET" --endpoint "$ENDPOINT" \
        --output "data/surrogates/${LOWER}_${ENDPOINT}.tsv"; then
      echo "== SKIPPING ${TARGET} ${ENDPOINT}: no such measurements in TPDdb" >&2
      continue
    fi

    python scripts/train-surrogate.py \
        --input "data/surrogates/${LOWER}_${ENDPOINT}.tsv" \
        --smiles-column smiles --label-column "$ENDPOINT" \
        --model-type et --radius 8 --n-bits 2048 \
        --split random --test-fraction 0.0001 --seed 42 \
        --count-fingerprint --categorical cell_line --categorical ligase \
        --output "$HERE/${LOWER}_${ENDPOINT}.pickle" \
        | tee "$HERE/${LOWER}_${ENDPOINT}.log"
  done
done
