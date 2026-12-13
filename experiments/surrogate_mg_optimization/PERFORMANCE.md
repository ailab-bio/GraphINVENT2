# surrogate_mg_optimization: the GSPT1 chemotype-selectivity classifier

Fitted 2026-10-27 by `fit.sh`. This file covers `gspt1_selectivity.pickle`, the
reward for `experiments/mg_goal_directed`. The pooled pDC50 and Dmax ensembles
have their own file in `pooled/PERFORMANCE.md`, and every arm of those fails;
the per-target `{gspt1,vav1,ck1a}_{pdc50,dmax}` fits are diagnostics kept for
their denominators and are named in no reward.

## Verdict

**Kept as the reward for `mg_goal_directed`, decided 2026-10-27.** It clears
its kill criterion comfortably, and at the threshold the campaign actually
runs at it clears the ablation by much more than the headline AUC suggests.
The failure mode below is still real and is not hypothetical.

| fit | split | ROC-AUC, mean (SD) over 5 folds | worst fold |
|---|---|---|---|
| fingerprint + descriptors | scaffold-grouped | 0.999 (0.002) | 0.995 |
| **fingerprint + descriptors** | **series-grouped** | **0.946 (0.061)** | 0.851 |
| descriptors only (9 features) | series-grouped | 0.909 (0.024) | 0.874 |

Majority-class baseline is ROC-AUC 0.500.

**The shipped artifact is the series-grouped fit**, `gspt1_selectivity.pickle`,
refitted on all 5,981 rows with its five fold models stored. That is a
departure from the other MG fits, which are scaffold-grouped, and it costs
nothing: `model` is the all-rows refit either way, so the two artifacts score
every molecule **bit-identically** (verified over 400 molecules, maximum
absolute difference 0.0). Only the metadata differs, and both differences
favor this one -- the stored threshold table is the honest one, and the fold
models disagree over a far wider range.

The other two fits are **not committed as pickles**. They are never loaded by
any oracle, `fit.sh` regenerates them in seconds, and a tracked pickle costs
its full size in git history on every refit -- these two were 17 MB of the 50
MB this classifier first added. Their numbers live in
`gspt1_selectivity_scaffold_grouped.log` and
`gspt1_selectivity_descriptors_only.log`, which **are** committed and are the
artifact of record for a diagnostic. `.gitignore` carries the patterns and
the reason.

## What the label is, and what it is not

Built by `scripts/tpddb-activity-labels.py --endpoint selectivity --target
GSPT1`, from the `Target Symbol` column of TPDdb's MG main table. Annotations
are unioned per canonical SMILES across every row, then:

- **1** when the resolved symbol set is exactly `{GSPT1}` — 1,342 molecules;
- **0** when it names anything else — 4,639 molecules, of which **1,084 do
  degrade GSPT1 non-selectively** and are negatives for that reason. The
  objective is degrading GSPT1 *rather than* another neo-substrate, and a
  promiscuous degrader does not satisfy it.

23 rows were dropped: 6 unparseable SMILES and 17 whose only annotation
resolves to no human protein.

**This is an annotation, not a measurement, and the distinction is the whole
caveat.** A sole annotation records what was *tested*. A molecule screened
against GSPT1 and never counter-screened is indistinguishable here from one
counter-screened against twenty proteins and found clean. Nothing in TPDdb
separates them. So the positive class is "molecules the literature reports as
GSPT1 degraders and reports nothing else for", and the model is a chemotype
model. `mg_goal_directed/instructions.md` already says the objective is weaker
than an activity surrogate; this is the specific sense in which it is weaker,
and the text must keep saying so.

## Why three fits instead of one

A Bemis-Murcko scaffold does not separate a congeneric series. The members of
one patent's SAR campaign differ at the periphery and so carry *different*
Murcko scaffolds, which puts near analogues on both sides of a
scaffold-grouped fold. With 2,829 scaffold groups over 5,981 molecules and a
median group size of 1, the scaffold-grouped number is close to a random
split's, and 0.999 should be read as an upper bound rather than as a result.

Holding out a whole **source publication** — 225 groups, largest 436
molecules — is the strictest split this data supports. It costs 0.053 AUC and
quadruples the fold spread, from SD 0.002 to 0.061. That difference is the
part of the scaffold-grouped number that was series memorization.

## The ablation, which is the number to argue with

Nine physicochemical descriptors with **no fingerprint at all** reach
series-grouped ROC-AUC **0.909 (0.024)**. The real model reaches 0.946. The
fingerprint is worth 0.037 AUC, and the fingerprint model's worst fold (0.851)
is *below* the ablation's worst (0.874).

**But read that gap at the operating point, not as an AUC.** ROC-AUC
integrates over every threshold, including the ones nobody uses. At 0.70,
which is where `success_threshold` sits, the two models separate much
further. Both figures are per PUBLICATION, for the reason set out in the next
section:

| model | per-group precision at 0.70 | 95% CI | groups entirely wrong |
|---|---|---|---|
| fingerprint + descriptors | **0.706** | [0.471, 0.882] | 5 of 17 |
| descriptors only | **0.405** | [0.262, 0.548] | 25 of 42 |

0.706 against 0.405, with intervals that barely overlap, is a wider margin
than the 3.7 points of AUC suggests. So the fingerprint carries real
substructure information at the point of use, and an earlier reading of this
file that called the margin thin was reading the wrong number.

The per-molecule versions of the same two numbers are 0.926 and 0.745. They
are not the estimate and are recorded here only because an earlier version of
this file quoted them as one.

The reason the ablation does as well as it does is still visible in the class
means, and it is still the thing to watch:

| descriptor | GSPT1-selective | everything else |
|---|---|---|
| TPSA | 128.6 ± 22.5 | 92.8 ± 24.5 |
| MolWt | 557.7 ± 90.7 | 460.3 ± 101.1 |
| HeavyAtomCount | 40.5 ± 6.9 | 32.6 ± 7.6 |
| NumHDonors | 2.33 ± 0.74 | 1.66 ± 0.96 |
| MolLogP | 3.22 ± 1.32 | 3.24 ± 1.18 |

TPSA is the single most important feature of the descriptors-only fit (0.247
of the importance), then molecular weight (0.137) and heavy-atom count
(0.120). The GSPT1-selective chemotypes in this database are systematically
larger and more polar than the rest of the glue corpus.

**So the predictable reward-hacking route for this campaign is not an exotic
substructure: it is drift to high TPSA and high molecular weight.** A policy
cannot take *all* of this reward that way -- the precision table above says
the fingerprint is doing real work at 0.70 -- but it can take a large part of
it, and 0.745 precision from nine descriptors is a lot of reward available
for free. Two things follow, both of them now in place:

1. `mg_goal_directed/experiment.yaml` declares a `property_window` covering
   the positive class's own range on five properties, so
   `property_window_rate` measures the drift rather than leaving it
   invisible. The bounds are the 1st to 99th percentile of the 1,342 real
   positives and **95.3% of them clear all five windows at once**, measured,
   so the metric has an attainable ceiling. At the 5th-95th percentile, which
   is what these bounds were first set to, only 81.1% did -- the windows
   combine with AND, so the joint rate is far below any single window's.
2. `top100_scaffold_count` is the collapse detector named in that
   experiment's `instructions.md`, and it stays the thing to read first.

A campaign whose `quality_filtered_top10_mean` rises while
`property_window_rate` falls has hacked this oracle, and the descriptors-only
number above is the reason to expect it rather than a surprise to explain
afterward.

## The fold-disagreement detector does not work on this fit

`CLAUDE.md` makes per-molecule disagreement across the fold models *the*
reward-hacking detector, on the reasoning that RL driving molecules into
regions where the folds disagree is exploitation. That reasoning holds for a
regressor. **It does not hold for a classifier probability, because the
probability saturates.**

Measured on this fit: 300 battery-solvent molecules, which are about as far
outside a glue's chemistry as anything on disk, score a mean probability of
0.008 with a maximum of 0.060, and a mean fold SD of **0.008**. 300 training
molecules score a mean fold SD of **0.068**. Disagreement is *lower* far
outside the data, not higher, because every fold model confidently returns
zero. Binned by score, the fold SD is 0.044 below 0.1, about 0.22 in the
middle, and 0.17 above 0.9.

So the quantity is boundary proximity, not distance from the data. A low
`top100` fold SD during an RL run must **not** be read as "the policy is not
extrapolating"; it is equally consistent with the policy being confidently
nowhere near anything the fit has seen.

What detects extrapolation here is `top100_outside_domain_rate`, the maximum
ECFP4 Tanimoto to the surrogate's training set, which is why
`surrogate_training_set` is declared in `mg_goal_directed/experiment.yaml`
and points at both classes of this label table. Read that, with
`top100_scaffold_count` and `property_window_rate`. The series-grouped folds
are still the right ones to ship -- their in-domain dynamic range is four
times the scaffold-grouped folds' -- but what they rank is borderline
molecules, not novel ones.

## Where success_threshold comes from, and the unit it has to be read on

**`success_threshold: 0.7` is a stated choice, not a derivation.** A previous
version of this section called it "the lowest threshold reaching 90%
precision", on a figure of 0.926. That figure was per molecule, and the
independent unit of this label is the source publication: **all 225
publications in the table are single-class**, so a publication is one
observation and not *n*. The 499 molecules called at 0.70 come from **17
publications**, one patent (`WO-2022073469-A1`) is **48%** of them, and five
of the seventeen are entirely misclassified. 0.926 was one patent's
correctness repeated 240 times.

| threshold | called | groups | per molecule | **per group** | 95% CI | groups all wrong |
|---|---|---|---|---|---|---|
| 0.50 | 956 | 33 | 0.829 | 0.667 | [0.485, 0.818] | 11 of 33 |
| 0.60 | 695 | 25 | 0.886 | 0.680 | [0.480, 0.840] | 8 of 25 |
| **0.70** | **499** | **17** | 0.926 | **0.706** | **[0.471, 0.882]** | **5 of 17** |
| 0.80 | 393 | 10 | 0.934 | 0.800 | [0.500, 1.000] | 2 of 10 |
| 0.90 | 201 | 7 | 0.915 | 0.714 | [0.286, 1.000] | 2 of 7 |

**No threshold reaches 90% per-group precision.** 0.80 is the best at 0.800
but rests on ten publications; 0.90 is worse on both. 0.7 is kept because it
holds seventeen publications' worth of support and because per-group
precision gains little above it.

So `success_rate` for this campaign means "roughly seven in ten of the
programmes these molecules resemble would carry a GSPT1-only annotation, with
an interval from under a half to nearly nine in ten". Any write-up quoting it
has to carry that, not "nine in ten".

**Why the interval is the one to look at.** Bootstrapping molecules gives
[0.904, 0.948]; bootstrapping publications gives [0.471, 0.882]. These do not
overlap. The second is not a more conservative estimate of the first -- the
first is an interval for a sample size this data does not have.
`clustered_bootstrap_margin` has always done this for the regression path,
for the far milder case of one compound measured in several cell lines; the
classifier path did not, and that is what produced the wrong claim.

These are **publication-grouped out-of-fold** predictions: every molecule was
scored by a fold model that never saw its publication. A threshold read off
the shipped model instead would be meaningless, because that model is
refitted on all 5,981 rows and scores its own training molecules at 0.0 and
1.0 with almost nothing in between. The scaffold-grouped table in
`gspt1_selectivity_scaffold_grouped.log` reaches 0.999 per group there, but
its groups are 720 scaffolds of median size 1, so per-group and per-molecule
weighting coincide and neither corrects for the series structure -- which is
the second reason that split is not the one shipped. The table above is the
one stored in `gspt1_selectivity.pickle` under `cv.out_of_fold_thresholds`.

## What was ruled out

The 0.946 is high, and three cheap controls say it is not an artifact of the
cross-validation:

- **Labels shuffled globally give ROC-AUC 0.489.** The folds and the metric
  are sound; there is no leakage across the publication split.
- **1-nearest-neighbour by ECFP4 Tanimoto, on the same folds, gives 0.776**
  against the model's 0.946. The fit is not retrieval of analogues.
- **Every molecule carries exactly one source publication**, so the
  publication grouping is a clean partition and no compound straddles folds.

What the controls leave standing is not leakage but structure: the label is a
property of the publication, so the task discriminates between programmes
rather than within them, and 225 programmes is the sample size. The AUC
itself spreads those 225 over five folds, about 45 each, so it is far better
supported than the precision at 0.70, which rests on 17.

Precision rather than recall, because `success_rate` asks what fraction of
the molecules the reward calls good the label would agree with. A campaign
generating fresh molecules has no interest in how many good ones it missed.

## Reproduce

    bash experiments/surrogate_mg_optimization/fit.sh

Seconds-scale random forests. The label table, its provenance and the SHA-256
of the target map are written beside the labels at
`data/surrogates/glue_gspt1_selectivity{.tsv,_PROVENANCE.json}`.
