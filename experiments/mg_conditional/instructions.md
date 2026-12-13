# mg_conditional

*Last updated: October 18th, 2026.*

## What this demonstrates

Conditioning a glue generator on which neosubstrate is degraded, with a hard pair and a positive control built
in on purpose.

## The panel: GSPT1, VAV1, CK1-alpha, and two of the three are thin

CLAUDE.md's settled trio, replacing the IKZF / GSPT1 / RBM39 panel on 2026-12-13 so that a conditional class and
a surrogate label set name the same target. The column is `is_csnk1a1` and not `is_ck1a`, because that is the
canonical symbol `data/surrogates/target_symbol_map.tsv` resolves CK1-alpha onto. Measured on the rebuilt corpus,
unique flat canonical molecules per class:

| class | molecules | |
|---|---|---|
| `is_gspt1` | 1,634 | ok |
| `is_csnk1a1` | 260 | **below 300** |
| `is_vav1` | 196 | **below 300** |

2,158 rows, 2,090 unique once flattened, and a further **731 molecules dropped for carrying more than one of the
three** — against 0 on the PROTAC panel, because cereblon neosubstrates are routinely annotated against several
degraded proteins at once.

**This is a worse panel than the one it replaces and it is the right one anyway.** IKZF / GSPT1 / RBM39 gave 1,493
/ 2,358 / 526 molecules, all clearing the floor; the settled trio gives two classes under 300. The reason to take
the trade is that the program has to be internally consistent: `mg_goal_directed` optimizes a GSPT1-selectivity
reward, the pooled glue surrogates are fitted over these targets, and a conditional panel naming three others
produces a result that cannot be read against either. CLAUDE.md names this cost in advance — VAV1 and CK1-alpha
below 300 for a conditional class, reported with their denominators rather than omitted — and that is how it is
handled: every per-class key carries `n_unique_valid_<class>` beside it, and a class with fewer than two unique
warheads reports a categorized null rather than 0.0.

GSPT1 is the large easy class and the one the campaign also optimizes. CK1-alpha is likewise a cereblon
neosubstrate reached by glutarimide-containing molecules, so GSPT1 against CK1-alpha is the hard contrast that
tests whether conditioning does anything. VAV1 is the positive control at 196 molecules: it is degraded through a
distinct series, so a model that cannot separate it has a broken mechanism rather than a hard task — but read that
contrast against its denominator before concluding anything from it.

## Prerequisites

`mg_transfer/jobs/transfer_arm`, and the curated set with the three one-hot columns.

## Submit

    python submit.py experiments/mg_conditional/jobs/preprocess_conditional --slurm

## What to check

Each `jobs/generate_*/results/metrics.json`. The VAV1 contrast should be clean; the CK1-alpha against GSPT1
contrast is the real test.

Read `class_selectivity_margin` first, then `novelty` beside `class_match_*`, then the two baselines. The
headline is not the conditional number: it is the gap between `class_selectivity_margin` and
`baseline_posthoc_class_selectivity_margin`. If an unconditional model plus a one-line reranking reaches the
same margin, the conditioning bought nothing and that is the result. `baseline_lookup_*` scores
`class_match_median` 1.0 at `novelty` 0.0 by construction; a conditional model matching it on both is
retrieving, not conditioning. The per-class table is in `results/condition_per_class.json` and the bars are in
`results/conditioning.png`.

`delta_nll` is the one number that does not depend on the generated sample, so it is present even for a run that
generated nothing valid. Positive means a held-out molecule is more likely under its own condition.

## Core metrics come from

`generate_panel` and its two seed siblings, for every macro-averaged key: a job that pins one class cannot produce a macro-average over the panel. `generate_gspt1`, `generate_vav1` and `generate_csnk1a1` for the per-class breakdown only. The baselines are `baseline_lookup_` (the retrieval ceiling) and `baseline_posthoc_`, built from `generate_unconditional`'s sample; that job cannot emit a categorical metric itself, because an all-zeros condition has no requested label to group by.

## Failure mode

VAV1 failing to separate means the conditioning mechanism is not working at all. All three separating equally
well suggests the model keyed on something other than the label; check `condition_vector` is non-constant.
