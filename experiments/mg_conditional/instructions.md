# mg_conditional

*Last updated: December 15th, 2026.*

## What this demonstrates

Conditioning a glue generator on which neosubstrate is degraded, with a hard pair and a positive control built
in on purpose.

## The panel: GSPT1, VAV1, CK1-alpha, and two of the three are thin

CLAUDE.md's settled trio, replacing the IKZF / GSPT1 / RBM39 panel on 2026-12-13 so that a conditional class and
a surrogate label set name the same target. The column is `is_csnk1a1` and not `is_ck1a`, because that is the
canonical symbol `data/surrogates/target_symbol_map.tsv` resolves CK1-alpha onto. Measured on the rebuilt corpus,
unique flat canonical molecules per class:

Re-measured 2026-12-15 on the corpus rebuilt from TPDdb merged with AutoTPD+:

| class | molecules | |
|---|---|---|
| `is_gspt1` | 1,730 | ok |
| `is_csnk1a1` | 327 | **now clears 300**, and did not before AutoTPD+ was merged |
| `is_vav1` | 204 | **below 300, kept deliberately — see below** |

2,261 rows, and a further **731 molecules dropped for carrying more than one of the three** — against 0 on the
PROTAC panel, because cereblon neosubstrates are routinely annotated against several degraded proteins at once.

The previous counts here were 1,634 / 260 / 196 of 2,158 rows, measured before AutoTPD+ was merged. **One of the
two sub-floor classes was fixed by data rather than by argument**: CK1-alpha rose from 260 to 327 and now clears
the floor, which leaves VAV1 as the only exception to justify.

**This panel was a worse one than it replaced and is no longer.** IKZF / GSPT1 / RBM39 gave 1,493 / 2,358 / 526
molecules, all clearing the floor, while the settled trio gave two classes under 300 when it was adopted on
2026-12-13. It now gives **one**, because merging AutoTPD+ lifted CK1-alpha to 327 and GSPT1 to 1,730; the
remaining exception is VAV1, and the section below argues it on its merits rather than on the trade.

The reason the trade was worth taking in the first place stands unchanged: the program has to be internally
consistent. `mg_goal_directed` optimizes a GSPT1-selectivity reward, the pooled glue surrogates are fitted over
these targets, and a conditional panel naming three others produces a result that cannot be read against either.

## Why VAV1 stays in the panel at 204 molecules

**Decided by the maintainer on 2026-12-15.** This is a ratified exception to the
300-molecule floor, not an open question and not an oversight. If you are about
to flag it as one, read this section first.

GSPT1 is the large easy class and the one the campaign also optimizes. CK1-alpha is likewise a cereblon
neosubstrate reached by glutarimide-containing molecules, so GSPT1 against CK1-alpha is the hard contrast that
tests whether conditioning does anything. **VAV1 is the positive control**, and until 2026-12-15 that rested on
an assertion — "it is degraded through a distinct series" — that nothing had measured. It is measured now, by
`scripts/measure-mg-panel-separation.py`, and it holds:

| | median max ECFP4 Tanimoto to the nearest molecule of | | | shared Murcko scaffolds |
|---|---|---|---|---|
| | GSPT1 | CK1-alpha | VAV1 | |
| **GSPT1** | 0.846 | 0.456 | 0.283 | 3 with CK1-alpha, **0** with VAV1 |
| **CK1-alpha** | 0.534 | 0.809 | 0.326 | 3 with GSPT1, **0** with VAV1 |
| **VAV1** | 0.356 | 0.329 | 0.780 | **0 of its 102**, with either |

So the panel has the structure it claims to have. GSPT1 and CK1-alpha genuinely overlap — cross-similarity 0.456
to 0.534, three shared scaffolds — which is what makes them the hard contrast. VAV1 shares **no ring system at
all** with either, which is what makes it the control.

**Three reasons it keeps its place below the floor, in the order they matter.**

1. **A positive control makes no conditional claim, so the floor does not govern it.** The 300-molecule floor
   exists so that a per-class conditional *result* rests on enough molecules. The control's job is the opposite:
   to fail loudly if the mechanism is broken. That needs separability, not count, and VAV1 is the most separable
   class in the panel on both measures above. Note also that the floor itself is a stated convention in
   `CLAUDE.md` and is nowhere derived, so it is not a threshold an exception violates so much as a default.
2. **Dropping it would cost the panel its only control.** All three classes are cereblon — 2,426, 997 and 203
   annotated records, no other ligase for any of them — so a replacement control cannot come from a different
   recruitment mechanism, the way the superseded RBM39 class did. It would have to come from chemistry, and VAV1
   is the chemistry that is available.
3. **VAV1 is the best-measured glue target on the axis this project selects for.** It is the only one whose two
   potency endpoints are measured on the same compounds, 49 of 49, against GSPT1's 18 of 30 and CK1-alpha's 9 of
   29 — and endpoint pairing is an explicit selection criterion, which is why BTK and EGFR were rejected for the
   degrader panel. It also carries the widest label spread of any target in the pooled fit, 1.079 against GSPT1's
   0.479.

**What this does not license.** VAV1's per-class conditional numbers are still read against a denominator of 204
and are not quoted as a conditional result on their own; every per-class key carries `n_unique_valid_<class>`
beside it, and a class with fewer than two unique warheads reports a categorized null rather than 0.0. The
decision recorded here is that the class stays, not that its numbers are as strong as GSPT1's.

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
