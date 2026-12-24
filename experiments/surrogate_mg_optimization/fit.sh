#!/bin/bash
# surrogate_mg_optimization: the reward for experiments/mg_goal_directed, fitted on the training and validation splits only.
#
#   bash experiments/surrogate_mg_optimization/fit.sh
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
#
# No --cv grouped: a glue has no warhead to group by, and with 30 compounds for
# the largest target a five-fold grouped k-fold would report five numbers from
# six molecules each. The single split's denominator is already the finding.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

HERE=experiments/surrogate_mg_optimization
# BOTH databases: the labels are built from TPDdb and AutoTPD+ MERGED, since
# 2026-12-18. Both are living and updated in place, so both are re-pulled
# rather than reused from cache.
python scripts/download_data.py --source tpddb --source autotpd

# The target string must match TPDdb's `Target Symbols` value exactly, and
# TPDdb writes casein kinase 1 alpha with a Greek alpha. The path slug is
# separate and ASCII, so no artifact filename carries a non-ASCII character.
# Selection resolves through data/surrogates/target_symbol_map.tsv, so --target
# takes the canonical HGNC symbol rather than the raw TPDdb spelling: CK1alpha
# is CSNK1A1, and asking for the raw string now fails loudly rather than
# matching one of its several spellings. The lowercase half of each pair is the
# artifact name and stays as it was, so no committed path moves.
for PAIR in "GSPT1:gspt1" "VAV1:vav1" "CSNK1A1:ck1a"; do
  TARGET="${PAIR%%:*}"
  LOWER="${PAIR##*:}"
  for ENDPOINT in pdc50 dmax; do
    python scripts/tpddb-activity-labels.py --modality glue \
        --target "$TARGET" --endpoint "$ENDPOINT" \
        --output "data/surrogates/glue_${LOWER}_${ENDPOINT}.tsv" || continue

    # A glue has no warhead, so there is nothing to hold out by: the
    # warhead_scaffold split the PROTAC surrogates use has no meaning here,
    # and that is one of the four reasons the two are never pooled.
    python scripts/train-surrogate.py \
        --input "data/surrogates/glue_${LOWER}_${ENDPOINT}.tsv" \
        --smiles-column smiles --label-column "$ENDPOINT" \
        --radius 2 --n-bits 2048 \
        --split scaffold --test-fraction 0.2 --seed 1 \
        --count-fingerprint --categorical cell_line --categorical ligase \
        --output "$HERE/${LOWER}_${ENDPOINT}.pickle" \
        | tee "$HERE/${LOWER}_${ENDPOINT}.log" || true
  done
done

# THE POOLED ENSEMBLES, which are the reward.
#
# AGENTS.md specifies one pooled ensemble per endpoint per program, fitted
# across every target at once, with the target selected at scoring time by the
# POI one-hot in the input rather than baked into the artifact. For glues this
# is not a refinement but the only way the fit exists at all: the three panel
# targets hold 30, 49 and 10 distinct labeled compounds, every one of them
# below the ~100-compound floor, and the per-target loops above are kept only
# as diagnostics. Pooling over all canonical glue targets gives 117 pDC50 rows
# over 10 POIs and 188 Dmax rows over 8, which is still small and is stated
# with its denominators rather than presented as comfortable.
#
# TWO SCHEMES, as for the degraders, but the seen-target one is grouped by
# whole-molecule SCAFFOLD rather than by warhead: a glue has no warhead, so
# warhead_scaffold has no meaning here. The schemes estimate:
#
#   scaffold   error on novel chemistry for a target the model HAS seen. This
#              is what the reward does.
#   poi        error on a target the model has NEVER seen, which is what
#              mg_conditional_esm2 needs. Not the reward's job.
#
# Cell line is augmented with an `unspecified` reading for the same reason as
# the degraders: a generated molecule has never been in an assay, and without
# it inference would score every molecule as though run in the modal cell line.
# THREE POOLED MOLECULAR GLUE SURROGATES: pDC50, Dmax, and activity.
# All three use Morgan radius 2, length 2048 count fingerprints + physicochemical
# descriptors + one-hot embeddings for poi, ligase, and cell_line (augmented with
# `unspecified` cell_line and ligase for assay-free generation scoring).
mkdir -p "$HERE/pooled"   # not in a clone: only the committed .log files make one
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
      --radius 2 --n-bits 2048 \
      --split scaffold --test-fraction 0.2 --seed 1 \
      --count-fingerprint \
      --categorical cell_line --categorical ligase --categorical poi \
      --augment-unspecified cell_line --augment-unspecified ligase \
      --cv grouped --group-by scaffold --folds 5 \
      --output "$HERE/pooled/${ENDPOINT}.pickle" \
      | tee "$HERE/pooled/${ENDPOINT}.log"

  # The unseen-target estimate. Reported only; nothing is wired to it.
  python scripts/train-surrogate.py \
      --input "data/surrogates/glue_pooled_${ENDPOINT}.tsv" \
      --smiles-column smiles --label-column "$ENDPOINT" \
      "${THRESH_FLAG[@]}" \
      --radius 2 --n-bits 2048 \
      --split scaffold --test-fraction 0.2 --seed 1 \
      --count-fingerprint \
      --categorical cell_line --categorical ligase --categorical poi \
      --augment-unspecified cell_line --augment-unspecified ligase \
      --cv grouped --group-by poi --folds 5 --no-store-folds \
      --output "$HERE/pooled/${ENDPOINT}_poi_grouped.pickle" \
      | tee "$HERE/pooled/${ENDPOINT}_poi_grouped.log"
done

# THE GSPT1 CHEMOTYPE-SELECTIVITY CLASSIFIER, which is what mg_goal_directed
# actually scores on. Its three rl_gspt1 jobs have named
# `mg_gspt1_classifier_oracle.pickle` since the experiment was drafted and no
# script wrote it, so the campaign was unrunnable; this section is that script.
#
# WHAT THE LABEL IS. Not a measurement. TPDdb's MG main table annotates each
# molecule with the protein(s) it was reported against, and the label is 1
# when that set is exactly {GSPT1} and 0 when it names anything else. A
# molecule annotated against GSPT1 AND another neo-substrate is a 0, because
# the objective is degrading GSPT1 RATHER THAN another neo-substrate and a
# promiscuous degrader does not do that. 1,342 positives against 4,639
# negatives over 5,981 molecules, of which 1,084 negatives do degrade GSPT1
# non-selectively.
#
# WHY IT IS FITTED THREE TIMES. A sole annotation records what was tested, not
# what is selective, and the positive class is dominated by a few patent
# series. Two things can therefore make this look good for the wrong reason,
# and each has its own arm:
#
#   series-grouped, fingerprint     THE SHIPPED ARTIFACT. A whole source
#                                   publication is held out, which is the
#                                   number that says whether the model works
#                                   on chemistry it has no relative of.
#   scaffold-grouped, fingerprint   the comparability arm, because the other
#                                   MG fits are scaffold-grouped. A Murcko
#                                   scaffold does NOT separate a congeneric
#                                   series, so read it as an upper bound.
#
# NONE of the three pickles is committed: `*.pickle` is gitignored with no
# exceptions since 2026-12-16, so every one of them is produced by running this
# script and the .log beside each IS the artifact of record. The first is
# `mg_goal_directed`'s reward and so has to be refit before that campaign can
# run at all -- RUN.md section C4 and its "Model artifacts" table. The other two
# are read from their logs and nothing loads them.
#   series-grouped, descriptors     the ablation: no fingerprint, so size and
#                                   polarity only. The arm above has to beat
#                                   THIS, not the majority class. Two classes
#                                   that differ in molecular weight are
#                                   separable by a model that knows no
#                                   substructure, and an RL policy can reach
#                                   that the easy way.
#
# THE SERIES-GROUPED FIT IS THE ONE SHIPPED, even though the other MG fits are
# scaffold-grouped, and the choice costs nothing: `model` is the all-rows
# refit in both cases, so the two artifacts score every molecule
# bit-identically. What differs is the metadata, and both differences favor
# this one. The stored fold models are the oracle's per-molecule
# disagreement, and five models trained on disjoint publications disagree
# over a far wider range in-domain than five trained on a near-random
# scaffold split (mean fold SD 0.068 against 0.015 over 300 training
# molecules). And the out-of-fold threshold table is what success_threshold
# is read off: scaffold-grouped it reaches 90% precision at 0.30, which is an
# artifact of analogues on both sides of the fold, while series-grouped it
# reaches it at 0.70.
python scripts/tpddb-activity-labels.py --modality glue \
    --endpoint selectivity --target GSPT1 \
    --output data/surrogates/glue_gspt1_selectivity.tsv

python scripts/train-surrogate.py \
    --input data/surrogates/glue_gspt1_selectivity.tsv \
    --smiles-column smiles --label-column selective --threshold 0.5 \
    --split scaffold --test-fraction 0.2 --seed 1 \
    --count-fingerprint \
    --cv grouped --group-by series --group-column source --folds 5 \
    --output "$HERE/gspt1_selectivity.pickle" \
    | tee "$HERE/gspt1_selectivity.log"

python scripts/train-surrogate.py \
    --input data/surrogates/glue_gspt1_selectivity.tsv \
    --smiles-column smiles --label-column selective --threshold 0.5 \
    --split scaffold --test-fraction 0.2 --seed 1 \
    --count-fingerprint \
    --cv grouped --group-by scaffold --folds 5 \
    --no-store-folds \
    --output "$HERE/gspt1_selectivity_scaffold_grouped.pickle" \
    | tee "$HERE/gspt1_selectivity_scaffold_grouped.log"

python scripts/train-surrogate.py \
    --input data/surrogates/glue_gspt1_selectivity.tsv \
    --smiles-column smiles --label-column selective --threshold 0.5 \
    --split scaffold --test-fraction 0.2 --seed 1 \
    --features descriptors \
    --cv grouped --group-by series --group-column source --folds 5 \
    --no-store-folds \
    --output "$HERE/gspt1_selectivity_descriptors_only.pickle" \
    | tee "$HERE/gspt1_selectivity_descriptors_only.log"
