# mg_goal_directed

*Last updated: October 27th, 2026.*

## What this demonstrates

Optimization toward a chemotype-selectivity objective for GSPT1 degradation. **This is a weaker claim than an
activity surrogate and the text must say so.** pDC50 is unavailable: the glue activity data has 100 numeric DC50
rows in total across all targets and RBM39 has zero, so a potency regression is not trainable. The objective here
is a one-versus-rest classifier for "degrades GSPT1 rather than another neosubstrate", which is closer to
chemotype selectivity than to potency.

**Whether to run this at all is question 1 in the report.** The alternative is to drop it and run two job classes
for glues. This directory drafts the default so it is submittable either way.

## GATE: do not submit until L1, L2 and L3 are closed

See `protac_goal_directed/instructions.md` for the checks.

## Prerequisites

`mg_transfer/jobs/transfer_arm`, and the reward, which is
`experiments/surrogate_mg_optimization/gspt1_selectivity.pickle`, written by that directory's
`fit.sh`. The three `rl_gspt1` jobs named `data/surrogates/mg_gspt1_classifier_oracle.pickle` until
27 October 2026 and no script wrote it, so this campaign was unrunnable; the path now points at an
artifact that exists.

## Submit

    python submit.py experiments/mg_goal_directed/jobs/rl_gspt1 --slurm

## What to check

`results/metrics.json`: `quality_filtered_top10_mean`, gated on SA score because glues are drug-like.
`top100_scaffold_count` works here, unlike for PROTACs. `vs_delta_top10_at_10k` against the screen.

## Core metrics come from

`generate_best_agent`, a fresh sample from the best agent.

## The reward, and the one way it is known to be gameable

Read `experiments/surrogate_mg_optimization/PERFORMANCE.md` before reading any number this campaign
produces. Three things from it belong here:

**The label is an annotation, not a measurement.** 1 when the only protein TPDdb reports a molecule
against is GSPT1, 0 otherwise -- including the 1,084 molecules that degrade GSPT1 *non-selectively*,
which are negatives because the objective is degrading GSPT1 rather than another neo-substrate. A
sole annotation records what was tested. A molecule never counter-screened looks exactly like one
counter-screened and found clean, so this is a chemotype model and the text must keep saying so.

**Its honest number is 0.946, not 0.999.** Scaffold-grouped cross-validation gives ROC-AUC 0.999
(SD 0.002), but a Murcko scaffold does not separate a congeneric series, so that is an upper bound.
Holding out a whole source publication gives 0.946 (SD 0.061), worst fold 0.851.

**Nine descriptors with no fingerprint reach 0.909.** That is the ablation, and it is the baseline
this reward actually has to clear. The GSPT1-selective molecules of TPDdb are systematically larger
and more polar -- TPSA 129 against 93, MW 558 against 460 -- and TPSA is the single strongest
feature.

**The fold-disagreement detector is not usable on this reward.** A classifier
probability saturates, so the five fold models agree *most* where the model is
most out of its depth: 300 battery solvents score a mean fold SD of 0.008
against 0.068 for 300 training molecules. A low `top100` fold SD here does not
mean the policy is staying in-domain. Read `top100_outside_domain_rate`
instead, which is Tanimoto-based and has its `surrogate_training_set`
declared.

## Failure mode

Two, and the second is specific to this oracle rather than generic.

The classifier probability saturating at 1.0 for a single chemotype is reward hacking against a
classifier, which is easier to hack than a regressor; `top100_scaffold_count` collapsing is the
signal.

**Drift to large polar molecules is the cheap hack here**, because of the ablation above: a policy
can collect most of this reward without learning any pharmacophore. `property_window` in
`experiment.yaml` is bounded on the 5th-95th percentile of the 1,342 GSPT1-selective molecules
themselves, so `property_window_rate` measures it. A run whose `quality_filtered_top10_mean` rises
while `property_window_rate` falls has hacked the oracle, and that is the expected failure rather
than a surprising one.

## BCL2L1 (BCL-xL) and PARP1 were requested here and cannot be built

Asked on 2026-11-15 to add glue optimization campaigns for BCL-xL/BCL2L1 and
PARP1 alongside the PROTAC ones. **There is no glue data for either target —
not thin data, zero rows.** Measured with this repository's own label builder
against `data/raw/tpddb/MG_activity.txt`:

    python scripts/tpddb-activity-labels.py --target BCL2L1 --endpoint pdc50 \
        --modality glue --output /tmp/x.tsv      # 0 rows
    python scripts/tpddb-activity-labels.py --target PARP1  --endpoint dmax  \
        --modality glue --output /tmp/x.tsv      # 0 rows

All four combinations (two targets x pDC50/Dmax) return nothing. Neither
protein appears in the molecular-glue activity table at all, which is a
statement about degrader pharmacology rather than about curation: both are
addressed by heterobifunctional degraders in TPDdb and neither has a reported
glue series there.

This is not a modeling problem and no amount of pooling fixes it. The pooled
MG ensembles are fitted on 117 pDC50 rows over 10 canonical POIs and 188 Dmax
rows over 8, and adding a target with no rows adds no column the model could
condition on — the POI one-hot would have no level for it, and
`SklearnOracle` refuses an `assay_context.poi` the fit never saw rather than
defaulting it.

The PROTAC campaigns for both targets were added instead; see
`experiments/protac_goal_directed/instructions.md`. If MolGlue-DB is merged
later (it is the blocked input recorded in `CLAUDE.md` § Status), re-run the
two commands above before assuming this entry still holds.
