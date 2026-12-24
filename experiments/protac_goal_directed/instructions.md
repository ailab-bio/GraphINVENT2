# protac_goal_directed

*Last updated: October 18th, 2026.*

## What this demonstrates

Policy-gradient optimization of a PROTAC generator toward predicted SMARCA2 degradation recovers more
high-scoring, synthesizable, structurally distinct candidates per surrogate call than screening the corpus it was
trained on.

## GATE: do not submit until L1, L2 and L3 are closed

The budget curve currently integrates whichever oracle component was called most rather than the composite
reward, and validity can exceed 1.0 on a good model. Both make every number this experiment reports wrong.
Confirm the fixes landed:

    python -c "import sys; sys.path.insert(0,'src'); import metrics._budget as b; print(b.__doc__)"
    grep -n "composite" src/graphinvent/ScoringFunction.py

## KILL CRITERION, checked before this runs

`experiments/surrogate_protac_optimization/smarca2` must report a held-out R2 that beats a mean-prediction baseline.
If it does not, **this experiment does not run** and that is the finding. The target is SMARCA2 and not AR: AR has
344 numeric DC50 rows of which 159 are an engineered L702H resistance line, leaving 185 wild-type rows with 86%
from a single patent. AR appears in the paper as the documented data-poor case.

## Prerequisites

`protac_transfer/jobs/transfer_arm`, the surrogate, and `bash tools/install.sh` for RetroTAC.

## Jobs

Five target campaigns, each three seeds, each followed by its own sampler.
SMARCA2, AR and KRAS are the panel AGENTS.md's design names; BCL2L1 and PARP1
were added 2026-11-15. Ordered by within-target R², which is the column that
governs a fixed-POI campaign:

| Target | RL jobs | Sampler | Within-target R² (pDC50, scaffold-grouped) | Label rows | Distinct compounds |
|---|---|---|---|---|---|
| BCL2L1 | `rl_bcl2l1{,_seed2,_seed3}` | `generate_best_agent_bcl2l1{,…}` | **+0.486** (RMSE 0.308, SD 0.429) | 53 | 53 |
| SMARCA2 | `rl_smarca2{,_seed2,_seed3}` | `generate_best_agent{,…}` | **+0.390** (RMSE 0.664, SD 0.850) | 241 | 186 |
| PARP1 | `rl_parp1{,_seed2,_seed3}` | `generate_best_agent_parp1{,…}` | **+0.170** (RMSE 0.240, SD 0.263) | 12 | 12 |
| KRAS | `rl_kras{,_seed2,_seed3}` | `generate_best_agent_kras{,…}` | **+0.160** (RMSE 0.397, SD 0.433) | 89 | 89 |
| AR | `rl_ar{,_seed2,_seed3}` | `generate_best_agent_ar{,…}` | **+0.031** (RMSE 0.603, SD 0.612) | 344 | 187 |

**Data volume and fit quality are inverted across this panel, and that is the
most important thing on this page.** AR has the most labelled compounds of the
five and the worst fit; BCL2L1 has a quarter as many and the best. The
dedicated per-target AR fit scores +0.061 against the pooled +0.031, so
pooling neither rescues AR nor is the reason it fails — `pooled/PERFORMANCE.md`
attributes it to the featurization and the potency surface. Do not read a weak
AR campaign as evidence about the generator.

For orientation, the median within-target R² across all 18 targets in the
pooled fit is +0.095 and eight of them are no better than their own mean, so
four of these five are in the upper half of the panel and AR is near the line.

The `n` in `pooled/pdc50.log` is twice the label-row count because `--augment-unspecified`
copies every row naming a cell line with an `unspecified` reading. Those copies are not
independent measurements; the compound counts above are.

Then the screening baselines. **Virtual screening is this experiment's only baseline.** The
external comparison against REINVENT4 and Saturn moved to
`experiments/benchmark_sample_efficiency` on 2026-12-14, because a gap measured against this
experiment's own pDC50 surrogate -- within-target R^2 +0.390 on its best target -- says as much
about the surrogate as about the method. No REINVENT4 or Saturn number is reported here.

**All three campaigns share one reward.** `pooled/pdc50.pickle` is fitted across all 18 targets
and `assay_context.poi` selects one at scoring time, so adding a target is a one-line override
and not a new fit. A POI the fit never saw is refused rather than defaulted.

**BCL2L1 is BCL-xL.** `BCL-xL`, `BCL-XL` and `BCL2L1` are three spellings of one gene, folded by
`data/surrogates/target_symbol_map.tsv`. There is no separate BCL-xL campaign to add.

**Read PARP1's n before reading its result.** Twelve labelled compounds is the same regime as
CK1α's ten, which AGENTS.md says cannot support a per-target error estimate. Its within-target
R² is positive (+0.170, RMSE 0.240 against a label SD of 0.263), so it is not a failed fit, but
the margin is 0.023 log units. Treat it as exploratory and never quote it beside SMARCA2
without the n.

## Submit

    python submit.py experiments/protac_goal_directed/jobs/rl_smarca2 --slurm
    python submit.py experiments/protac_goal_directed/jobs/rl_bcl2l1  --slurm
    python submit.py experiments/protac_goal_directed/jobs/rl_parp1   --slurm
    python submit.py experiments/protac_goal_directed/jobs/rl_kras    --slurm
    python submit.py experiments/protac_goal_directed/jobs/rl_ar      --slurm

and the `_seed2` / `_seed3` variant of each. Fifteen RL jobs and fifteen
samplers in total.

## What to check

- `results/metrics.json`: `quality_filtered_top10_mean` is the headline, gated on RetroTAC because this is a
  bifunctional dataset. `top100_warhead_scaffold_count` is the primary reward-hacking detector; the
  whole-molecule `top100_scaffold_count` is reported beside it and is expected to be uninformative.
- `vs_delta_top10_at_10k` against both screens. If it is not positive, generation earned nothing.
- `top100_outside_domain_rate`: if most of the top 100 sit outside the surrogate's domain, the result is about
  the surrogate's error surface.

## Core metrics come from

`generate_best_agent`, a fresh sample from the best agent. Budget curves come from the `rl_smarca2` trajectory.
metrics.json labels which is which.

## Failure mode

The score rises smoothly while `top100_warhead_scaffold_count` collapses toward 1: that is reward hacking, not
success. A `ValueError` from `OneCycleLR` part-way through means L18 is not fixed.
