# benchmark_sample_efficiency

**The claim.** On five standard 2D molecular optimization tasks, under a fixed
budget of 10,000 oracle calls, GraphINVENT2 reaches a top-10 mean score
competitive with REINVENT4 and with Saturn, and beats a random draw from the
same corpus at the same budget. The comparable quantity is `auc_top10`; the
headline score is `quality_filtered_top10_mean`.

**This is the only experiment in the repository that carries an external
baseline.** Until 2026-12-14 all four goal-directed experiments specified a
REINVENT4 arm and a Saturn arm, eight external arms in total, each mirroring a
bespoke in-house surrogate. None was ever run, and the design answered the
question badly: a reader asking whether a graph-based generator keeps up with
SMILES-based ones cannot learn it from a PROTAC pDC50 surrogate whose
within-target R² is +0.390, because any gap is confounded with how well that
one surrogate ranks. The comparison moved here and the five programs kept only
their virtual screening baseline.

## The five tasks

All five are in the PMO benchmark of Gao et al. (2022, *NeurIPS Datasets and
Benchmarks*, arXiv:2206.12411), whose protocol this experiment follows: 10,000
oracle calls, area under the top-10 mean against calls spent.

| Task | Oracle | What it asks |
|---|---|---|
| `drd2` | vendored SVM, FCFP6 counts | activity at the dopamine D2 receptor |
| `jnk3` | vendored random forest, ECFP4 | activity at JNK3 |
| `gsk3b` | vendored random forest, ECFP4 | activity at GSK3β |
| `sitagliptin_mpo` | GuacaMol, no model | be *unlike* sitagliptin while matching its formula, logP and TPSA |
| `deco_hop` | GuacaMol, no model | keep the scaffold, replace the decorations |

**Why these five and not others.** The three classifiers are the most reused
activity oracles in this literature, so a number on them is directly readable
against a decade of published work. The two GuacaMol tasks are there to cover
what the classifiers cannot: `sitagliptin_mpo` is the hardest task in PMO and
nothing saturates it, so it still separates methods at the top of the
leaderboard; `deco_hop` states its objective as substructure presence and
absence, which is a graph property, and is the task where a graph-based
generator has a structural reason to differ from a SMILES-based one. Neither
needs a trained model — RDKit descriptors, one fingerprint similarity, two
SMARTS — so both are exactly reproducible with nothing to download.

**QED is deliberately absent.** Every method reaches about 0.94, which is the
empirical ceiling of the measure rather than a result. The other saturated PMO
tasks — albuterol similarity, osimertinib MPO, celecoxib rediscovery — are out
for the same reason.

## Job order

1. `preprocess_zinc` in **`prior_small`** — builds `data/datasets/zinc250k/split_scaffold/`,
   which every job here reads. Not duplicated in this experiment.
2. `prior_zinc` in **`prior_small`** — the shared prior. See
   [The shared prior](#the-shared-prior).
3. `rl_<task>` and `rl_<task>_seed{2,3}` — fifteen campaigns, independent, any order.
4. `scripts/screen-library.py` against each `rl_*` job — the virtual screening arm.
   Milliseconds per molecule, no allocation needed.
5. `generate_best_agent_<task>[_seedN]` — fifteen samplers, 10,000 molecules each.
   **These produce the reported generation-quality numbers.** Nothing is reported
   from a training job.
6. `scripts/aggregate-seeds.py` — writes `results/aggregate.json` across the three
   seeds per task.

The external arms are not jobs here and are not reachable from `submit.py`; see
[The external arms](#the-external-arms).

## The shared prior

Every `rl_*` job resumes from
`experiments/prior_small/jobs/prior_zinc/checkpoints/model_restart_40.pth`.

**The rule this paragraph used to argue against is gone.** CLAUDE.md said the
program priors are never shared, because the size regimes, atom vocabularies and
`max_n_nodes` values differ; since 2026-12-15 every prior trains on ZINC250k and
three programs share `prior_small` outright, so sharing it here needs no special
pleading at all. What still makes this case the cleanest of the four is that
this experiment and `prior_small` agree on everything: the same corpus, the same
`max_n_nodes`, the same split. A dedicated benchmark prior would be a
byte-for-byte duplicate of a 128-hour run.

ZINC250k is also what PMO standardizes on, so sharing it is what makes the
comparison fair rather than a shortcut taken to save the run.

## What this experiment deliberately does not do

**No active holdout.** CLAUDE.md removes known actives from training sets built
from labeled data, so that rediscovering a training molecule does not count as
a discovery. ZINC250k carries no annotations but certainly contains molecules
these three classifiers would call active. **Filtering them would be wrong
here**: it would give this experiment a prior no other method on the
leaderboard has, and the comparison would then measure the corpus rather than
the method. Every arm starts from the standard corpus. `novelty` and
`near_duplicate_rate` against the training splits are what make memorization
visible, and they are reported for all three arms.

**No evaluation oracle, and none is possible.** `evaluation_oracle` exists so a
model that saw strictly more data can rescore what another model rewarded, and
a gap between them is evidence of exploitation. On a benchmark the task oracle
*is* the objective by definition, so rescoring with anything else would measure
agreement between two objectives rather than exploitation of one.
`eval_oracle_top10_mean` is a categorized null in every job here, with that as
the reason.

**No `top100_outside_domain_rate`.** It needs the set each oracle was fitted
on. For the three classifiers those are ExCAPE-DB subsets that are not on disk;
for the two GuacaMol tasks there is no fit and no training set. The key records
a categorized null, and `surrogate_training_set` is left unset rather than
pointed at a placeholder.

So reward hacking is detected here by the **diversity rows alone**:
`top100_scaffold_count` and `top100_internal_diversity` over the 100
highest-scoring molecules, with `quality_filtered_top10_mean` gating on
structural alerts and `sa_score < 4.5`. A method that wins `auc_top10` while
collapsing `top100_scaffold_count` has not won, and that sentence applies
equally to the two external arms.

## The external arms

REINVENT4 and Saturn are external tools at pinned commits under `tools/`,
launched outside `submit.py` with their own configuration, and are not
reachable from any `job_type`. Both are scored by **this repository's own
metric functions**, through `evaluate_external_sample`, because a baseline
scored by other code is not a comparison.

The fairness conditions — the mirrored job, the prior's split directory, the
oracle block, the oracle-call budget, the sample size and the seeds — are
recorded in machine-readable form and asserted against the mirrored job's
`results/config.resolved.yaml`, so they are a check rather than a paragraph.

**The two arms are not symmetric, decided 2026-12-15.** REINVENT4 has no published PMO
entry -- the leaderboard's "REINVENT" is the older SMILES RNN -- so **REINVENT4 must be run
here**. Saturn does have published PMO numbers, but at a budget of **1,000** oracle calls
(`oracle.budget = 1000` in its own reproduction config), so it is quoted against
`auc_top10_at_1k` and never against the 10,000-call figure.

**Neither arm exists yet and `evaluate_external_sample` is not implemented.**
See CLAUDE.md § Status. Until they do, this experiment reports the GraphINVENT2
arm against the virtual screening baseline only, and no REINVENT4 or Saturn
number may be quoted — the `r4_*` and `s_*` keys record categorized nulls
naming the unset key.

One asymmetry matters for auditability. REINVENT4 has an `ExternalProcess`
scoring component upstream, so our oracle plugs in with no change to the tool.
Saturn does not: `oracles/utils.py::construct_oracle_component` is a hard-coded
name chain with no generic subprocess component, so Saturn needs a patch adding
one, carried here as a tracked diff applied at the pinned commit.
**Reimplementing our objective in Saturn's own configuration language instead
is not permitted**, for the reason above.

## When it has gone wrong

- **Every score is 0.0 and every `.smi` is empty.** The agent is not producing
  valid molecules at all. Check the prior checkpoint loaded; a `goal_directed`
  job resuming from a path that does not exist fails loudly, but one resuming
  from an undertrained checkpoint does not.
- **DRD2 scores look like noise — a flat distribution near the class prior,
  insensitive to chemistry.** The featurization does not match what the SVM was
  fitted on. It is FCFP6 **counts**: `radius: 3`, `use_counts: true`,
  `use_features: true`. Getting any one of the three wrong yields a job that
  runs and whose numbers mean nothing. `tools/install.sh` asserts the known
  actives score above the known inactives for exactly this reason; if that
  assertion was skipped, run it.
- **JNK3 or GSK3β scores look like noise.** Same failure, opposite direction:
  these two are ECFP4 **binary**, `radius: 2`, `use_counts: false`. Much of the
  secondary literature — MARS, CombiMOTS — describes them as ECFP6. The scoring
  code that loads the pickle says `# use ECFP4`.
- **A GuacaMol job will not start.** Correct. `PythonOracle` imports its target
  at construction, so a missing `oracles.guacamol_bridge` fails when the job
  starts rather than after the first batch. An RL campaign with no reward must
  not run.
- **`auc_top10` is high and `top100_scaffold_count` is in the single digits.**
  Reward hacking. Report it as such; do not report the score.
- **`vs_delta_top10_at_10k` is not positive.** Generation earned nothing over a
  random draw on that task, whatever the absolute score. Say so.
- **The three seeds of one task disagree sharply.** That is a result, not noise
  to average away — the seed controls the optimization trajectory itself.
  Report the per-seed agreement beside the aggregate.
