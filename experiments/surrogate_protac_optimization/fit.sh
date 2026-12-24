#!/bin/bash
# surrogate_protac_optimization: the reward for experiments/protac_goal_directed
# and experiments/protac_selectivity.
#
#   bash experiments/surrogate_protac_optimization/fit.sh
#
# Run from the repository root.
#
# WHAT THIS FIT SEES. It used to claim here that it fits "on the TRAINING AND
# VALIDATION SPLITS ONLY" with "no test molecule anywhere in it". That was
# false: scripts/train-surrogate.py reads the whole label table and makes its
# own 80/20 warhead-scaffold split for its own held-out estimate, and it has no
# knowledge of data/datasets/tpddb_protac/split_warhead_scaffold/ at all. So
# the reward surrogate may have been fitted on molecules that sit in the
# generative model's test split, and on the known actives the active-holdout
# rule removes from the generator's corpus.
#
# That is not leakage into the generator -- the two models share no weights --
# but it has two consequences that must be stated wherever these numbers are
# used: rediscovery is scored by structural match and never by oracle score,
# because the oracle has seen the holdout; and the held-out number below is
# the surrogate's own warhead-scaffold estimate, not an estimate on the
# generator's test molecules.
#
# Two endpoints, because potency and extent are different questions. A degrader
# can be potent and still only ever remove half the protein, and an
# optimization that reads one as the other chases the wrong molecule.
#
# THE PANEL. SMARCA2, AR and KRAS, which is the settled trio in AGENTS.md,
# chosen to span data volumes rather than to maximize them. This script looped
# over SMARCA2, AR and BTK until 2026-10-26; BTK and EGFR are the tempting
# alternatives on molecule count and fail on pairing, and SMARCA4 is reserved
# for protac_selectivity rather than being a fourth target.
#
# CROSS-VALIDATION. Each fit runs a grouped k-fold as well as its single
# held-out split, and keeps the fold models in the pickle. Two reasons, and
# they are different. First, one 80/20 split at one seed gives a point estimate
# with no spread: on SMARCA2 pDC50 the five warhead-scaffold folds range from
# R^2 0.137 to 0.784 around a mean of 0.540, so the single split's 0.416 was
# never a number to quote alone. Second, the fold models ARE the
# reward-hacking detector AGENTS.md specifies: their per-molecule disagreement
# is evidence that RL has pushed a molecule outside the data, which the spread
# across one forest's trees cannot show because every tree saw the same rows.
#
# --group-by warhead_scaffold estimates the error on novel molecules for a
# target the model has seen, which is what the reward does. The pooled table
# and --group-by poi estimate the error for a target it has never seen; see
# the pooled fit at the bottom of this script.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# WHERE THE ARTIFACTS GO, and which one is the reward. Four paths used to claim
# to be the reward: this script wrote one name, protac_goal_directed's
# experiment.yaml named a second, its rl_smarca2 job overrode to a third that
# does not exist, and the committed pickles' own logs name a fourth. One name
# per (target, endpoint) now, written here, and nothing else renames it.
#
# NO PICKLE IS COMMITTED: `*.pickle` is gitignored with no exceptions since
# 2026-12-16, so a clone has none of these and this script is how they exist at
# all. RUN.md section C and its "Model artifacts" table are the instructions.
# `smarca2/{optimization,evaluation}.pickle`, the superseded names, are written
# by nothing and loaded by nothing -- both configs were repointed at
# pooled/pdc50.pickle and surrogate_protac_evaluation/smarca2_pdc50.pickle --
# so delete them from any working copy that still has them.
#
# OPEN: AGENTS.md says the two endpoints are "combined, equally weighted" into
# one composite reward, manuscript/experiment-plan.md says Dmax is descriptive
# only, and ScoringFunction combines declared components as a product. The
# configs declare the pDC50 component alone. The combination rule is a
# pharmacological decision and is not settled here.
HERE=experiments/surrogate_protac_optimization
# BOTH databases: the labels are built from TPDdb and AutoTPD+ MERGED, since
# 2026-12-18. Both are living and updated in place, so both are re-pulled
# rather than reused from cache.
python scripts/download_data.py --source tpddb --source autotpd

for TARGET in SMARCA2 AR KRAS BCL2L1 PARP1; do
  LOWER=$(echo "$TARGET" | tr '[:upper:]' '[:lower:]')
  # A clone carries a directory only where a file is committed, and the
  # artifacts of record here are the `.log` files -- so `smarca2/`, `ar/` and
  # `kras/` arrive with the repository while `bcl2l1/` and `parp1/`, added
  # 2026-11-15, do not. Without this the fifth and fourth targets died on
  # `tee: .../bcl2l1/pdc50.log: No such file or directory` after three targets
  # had already been fitted.
  mkdir -p "$HERE/${LOWER}"
  for ENDPOINT in pdc50 dmax; do
    # THE GRID IS RAGGED AND THAT IS THE DATA, NOT A FAILURE.
    # `tpddb-activity-labels.py` exits non-zero on a target-endpoint pair with no
    # measurements rather than writing a header-only table. Skip it and keep
    # going, rather than taking the other nine fits down with it; the message is
    # printed because a bare `|| continue` is how a real failure hides.
    #
    # PARP1 Dmax was the live case and is not any more: TPDdb has none of it, all
    # twelve PARP1 rows being pDC50, while AutoTPD+ has 12, and the two are
    # merged since 2026-12-18. BTK and EGFR keep the guard earning its place.
    if ! python scripts/tpddb-activity-labels.py \
        --target "$TARGET" --endpoint "$ENDPOINT" \
        --output "data/surrogates/${LOWER}_${ENDPOINT}.tsv"; then
      echo "== SKIPPING ${TARGET} ${ENDPOINT}: no such measurements in TPDdb" >&2
      continue
    fi

    # Held out by WARHEAD scaffold. A whole-molecule Bemis-Murcko scaffold of a
    # PROTAC is nearly unique per compound, so a scaffold split degenerates
    # into a random one and the held-out number would be an analogue lookup.
    python scripts/train-surrogate.py \
        --input "data/surrogates/${LOWER}_${ENDPOINT}.tsv" \
        --smiles-column smiles --label-column "$ENDPOINT" \
        --radius 8 --n-bits 2048 \
        --split warhead_scaffold --test-fraction 0.2 --seed 1 \
        --cv grouped --group-by warhead_scaffold --folds 5 \
        --count-fingerprint --categorical cell_line --categorical ligase \
        --output "$HERE/${LOWER}/${ENDPOINT}.pickle" \
        | tee "$HERE/${LOWER}/${ENDPOINT}.log"
  done
done

# THE POOLED FIT, and the POI-grouped estimate only it can give.
#
# This is THE reward: AGENTS.md specifies one pooled ensemble per endpoint per
# program, fitted across every target at once, with the target selected at
# scoring time by the POI one-hot in the input. The per-target fits above are
# diagnostics, not rewards -- a per-target model cannot use the fact that a
# degrader's chemistry informs potency against a different protein, which is
# the whole reason to pool.
#
# TWO CROSS-VALIDATION SCHEMES FROM THE ONE ENSEMBLE, because they estimate
# different things and only the first is the reward's job:
#
#   warhead_scaffold  the error on novel molecules for a target the model HAS
#                     seen. This is what the reward does, and it is the number
#                     that governs whether the reward is usable.
#   poi               the error on a target the model has NEVER seen. This is
#                     what <program>_conditional_esm2 needs to interpret its
#                     held-out target. It is not the reward's job and a poor
#                     value here does not disqualify the reward.
#
# Confusing the two is easy and was done here: the POI-grouped -0.150 was read
# as "the pooled surrogate does not work", when it says only that it cannot
# score a protein absent from its training data.
#
# CELL LINE AUGMENTATION. A generated molecule has no assay context, so
# inference must fill the indicator block with something. Without augmentation
# the only available filler is the modal training value, so every generated
# molecule would be scored as though assayed in LNCaP. --augment-unspecified
# duplicates every row that names a cell line with a copy reading
# `unspecified`, so that reading is one the model has actually been trained on
# and scoring without a cell line is a prediction rather than an extrapolation.
# The copy is the same measurement read a second way, so it is excluded from
# the label-noise floor.
# THREE POOLED PROTAC SURROGATES: pDC50 (regression), Dmax (regression),
# and activity (binary classification, used as a continuous-probability gate).
# All three use Morgan radius 8, length 2048 count fingerprints + physicochemical
# descriptors + one-hot embeddings for poi, ligase, and cell_line (augmented with
# `unspecified` cell_line and ligase for assay-free generation scoring).
mkdir -p "$HERE/pooled"   # not in a clone: only the committed .log files make one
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
      --radius 8 --n-bits 2048 \
      --split warhead_scaffold --test-fraction 0.2 --seed 1 \
      --count-fingerprint \
      --categorical cell_line --categorical ligase --categorical poi \
      --augment-unspecified cell_line --augment-unspecified ligase \
      --cv grouped --group-by warhead_scaffold --folds 5 \
      --output "$HERE/pooled/${ENDPOINT}.pickle" \
      | tee "$HERE/pooled/${ENDPOINT}.log"

  # The unseen-target estimate, from the same table and the same settings.
  # Reported only; nothing is wired to this pickle, and --no-store-folds keeps
  # it small because no oracle loads it.
  python scripts/train-surrogate.py \
      --input "data/surrogates/pooled_${ENDPOINT}.tsv" \
      --smiles-column smiles --label-column "$ENDPOINT" \
      "${THRESH_FLAG[@]}" \
      --radius 8 --n-bits 2048 \
      --split warhead_scaffold --test-fraction 0.2 --seed 1 \
      --count-fingerprint \
      --categorical cell_line --categorical ligase --categorical poi \
      --augment-unspecified cell_line --augment-unspecified ligase \
      --cv grouped --group-by poi --folds 5 --no-store-folds \
      --output "$HERE/pooled/${ENDPOINT}_poi_grouped.pickle" \
      | tee "$HERE/pooled/${ENDPOINT}_poi_grouped.log"
done
