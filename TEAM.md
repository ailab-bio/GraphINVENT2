# TEAM.md

Who runs what, and what counts as a finished experiment. One pair of people per program.

This file is the division of work and the reporting contract. It is not a runbook and not a
specification: `RUN.md` is the sequence to execute, `CLAUDE.md` defines every metric named below,
and each `experiments/<name>/instructions.md` says what that one experiment claims. Where this file
needs one of them it points rather than repeating, so a number is defined in exactly one place.

---

## 1. The assignment

Five programs, since surfactant was added on 2026-12-14. A pair owns a program end to end: its
corpora, its priors, its downstream experiments, its baselines and its numbers. Nobody owns a job type across programs, because the
unit that has to be internally consistent is the program — one `max_n_nodes`, one atom vocabulary,
one split set, one prior.

| Program | Chemistry | Corpora | Owners |
|---|---|---|---|
| PROTAC | bifunctional degraders | `protac_enumerated` (1,298,401, **not built**), `tpddb_protac` (21,407), `tpddb_protac_cond` | |
| MG | molecular glues | `zinc250k` (249,455), `tpddb_glue` (5,210), `tpddb_glue_cond` | |
| battery | electrolyte solvents | `battslm` (115,714), `battp30k` (29,519) | |
| cage | metal-organic coordination cages | **both corpora dropped 2026-12-14 over CSD licensing; rebuilding from the public-domain COD** | |
| surfactant | amphiphiles: anionic, cationic and nonionic | `surfactant` (**in-house, not on disk**) | |

PROTAC is the largest program and the only one with six experiments; cage is the smallest in data
and the largest in unknowns. Neither is a half-time assignment. Surfactant is the newest and the
smallest in scope -- two experiments -- and is blocked on two inputs the maintainer is supplying: the
corpus and the pCMC model. It is the right first assignment for someone joining, because the shape of
the work is visible and nothing can be run wrong until those arrive.

### The fifth assignment: the external baselines, one person

| Scope | Owner |
|---|---|
| `evaluate_external_sample`, the `reinvent4_benchmark` and `saturn_benchmark` experiments, the Saturn scoring patch, and the `benchmark_sample_efficiency` oracles | |

This is one person and not a pair, and it is not part of any program — it *is* a program of its own
now. As of 2026-12-14 the external comparison no longer runs inside the five application
experiments: it is one experiment, `benchmark_sample_efficiency`, on five standard optimization
tasks (DRD2, JNK3, GSK3β, Sitagliptin MPO, Deco Hop), and the programs carry virtual screening
alone. That trade cut eight mirrored arms to two and made the comparison readable against published
work, at the cost of no longer reporting an external baseline on any program's own oracle — which
was never a good comparison anyway, since a gap measured on a surrogate with within-target R² of
+0.390 says as much about the surrogate as about the method.

**None of it can run today** and §5 lists what is missing. Whoever takes it should start with the
three vendored classifier pickles, not with the tools: they gate three of the five tasks, they are
scikit-learn artifacts from about 2019, and nothing has yet checked whether they load. Read §5 and
`tools/README.md` before anything else, and do not start by picking a program.

### The cluster

**Berzelius is the primary cluster**, and the Hopper half of it — 16 DGX-H200 nodes — is the
target. Which GPU generation you get follows the login node you submit from rather than any
`#SBATCH` flag. Arrhenius is the secondary target and differs in one way that reaches past the
`slurm:` block: it is aarch64 Grace-Hopper where Berzelius is x86_64, which decides which torch
wheel is correct. `RUN.md` Step 3 is the only step that branches on the machine; everything else is
values in `config/defaults.yaml`, whose comments carry both sets.

Submit your first job into Berzelius' `devel` reservation — one GPU, two hours — by setting
`slurm.reservation: devel`. Jobs inside a reservation are also exempt from the GPU Usage Efficiency
Policy, which otherwise terminates a job that leaves its GPU idle; a `generate` job decodes in a
sequential Python loop and is a plausible candidate for that.

**You run in a container there, and you build it yourself**:
`apptainer build graphinvent.sif container/graphinvent.def`, then set `slurm.container` to the
`.sif`. It is one command and it installs PROTAC-Splitter, RetroTAC and REINVENT4 for you, which is
four of the old setup steps gone. Two things to know. **Rebuild it when `uv.lock`,
`pyproject.toml` or `tools/install.sh` changes** — nothing warns you, and a stale image is a
silently old environment. And **nobody will give you a `.sif`**: images are not committed or shared,
because the architecture decides which torch wheel is correct inside one. On your laptop there is no
container at all; `RUN.md` Step 3 has the native install, which is also the fallback if the cluster
refuses an unprivileged build.

## 2. The experiments, per program

Status is as of 2026-12-13 and is the honest state of the tree, not the design. "Blocked" means a
job raises or has no input; the blocker is named so nobody rediscovers it.

### PROTAC — six experiments, 79 jobs

| Experiment | What it claims | Numbers come from | Status |
|---|---|---|---|
| `protac_prior` | unconditional training on the synthetic library | `generate_prior` ×3 seeds | **Blocked.** `data/datasets/protac_enumerated/protac_enumerated.smi` does not exist; `download_data.py --source protac_splitter` fetches the Zenodo archive and no script extracts its `PROTAC SMILES` column |
| `protac_transfer` | transfer beats from-scratch on the real degraders | `generate_transfer` and `generate_scratch`, ×3 seeds | **Half blocked.** `transfer_arm` waits on `protac_prior`; `scratch_control` needs only `preprocess_tpddb` and can run now |
| `protac_conditional` | one model conditions on target class | `generate_panel`, `generate_<class>`, `generate_unconditional`, ×3 | **Runnable.** Panel is SMARCA2 / AR / KRAS, the same trio the campaigns use; 8,141 molecules |
| `protac_conditional_esm2` | zero-shot to a target never trained on | — | **Does not exist.** Needs its own `conditioning.source`; `condition_dim` is bound to named property columns in four validations |
| `protac_goal_directed` | RL finds potent chemistry within an oracle budget | `generate_best_agent_<target>` ×3 | **Blocked** behind `protac_transfer`. Five targets × 3 seeds = 15 `rl_*` jobs; the reward `pooled/pdc50.pickle` is fitted and on disk |
| `protac_selectivity` | a SMARCA2-minus-SMARCA4 margin can be optimized | `generate_best_agent` ×3 | **Blocked.** Names `data/surrogates/protac_delta_pdc50_oracle.pickle`, which no `fit.sh` writes and which is specified nowhere |

### MG — five experiments, 53 jobs

| Experiment | What it claims | Numbers come from | Status |
|---|---|---|---|
| `mg_prior` | unconditional training on ZINC250k | `generate_prior` ×3 | **Runnable** |
| `mg_transfer` | transfer beats from-scratch on glues | `generate_transfer`, `generate_scratch`, ×3 | **Runnable.** The cleanest transfer demonstration in the project: a measured domain shift, median max ECFP4 Tanimoto 0.287 |
| `mg_conditional` | conditions on target class | `generate_panel`, `generate_<class>`, `generate_unconditional`, ×3 | **Runnable, but read §6 first.** Panel is GSPT1 / VAV1 / CK1α; two classes are under the 300 floor |
| `mg_conditional_esm2` | zero-shot to an unseen target | — | **Does not exist** |
| `mg_goal_directed` | RL finds GSPT1-selective chemotypes | `generate_best_agent` ×3 | **Runnable.** Read `experiments/surrogate_mg_optimization/PERFORMANCE.md` before quoting `success_rate`: the label is an annotation, not a measurement, and the operating point is per publication, not per molecule |

### battery — three experiments, 28 jobs. No transfer experiment: prior and downstream share one corpus

| Experiment | What it claims | Numbers come from | Status |
|---|---|---|---|
| `battery_prior` | unconditional training on Batt-SLM | `generate_prior` ×3 | **Runnable** |
| `battery_conditional` | conditions on a continuous dipole moment | `generate_low`, `generate_high`, `generate_from_train`, `generate_unconditional`, ×3 | **Runnable** to the sample. Measuring the *achieved* dipole needs PiNet2, which is inventoried and not installed |
| `battery_goal_directed` | a non-fluorinated weakly-solvating solvent survives the funnel | `generate_best_agent` ×3 at **60,000** molecules | **Blocked.** `score_components: ["battery_s7"]` with no `oracles:` block; the six S7 terms are unimplemented and it raises at startup by design |

### cage — three experiments, 0 jobs

Nothing exists yet: no `cage_prior`, `cage_transfer` or `cage_goal_directed` directory, and as of
2026-12-14 **no corpus of either kind either.** Both were CSD-derived and were dropped on licensing
grounds — CCDC's terms forbid using the data to train — and 95 MB of it was deleted from disk. The
replacement route is the public-domain COD: `scripts/cod-fetch-cages.py` fetches candidates and
`scripts/cage-create-dataset.py --source organic|moc` converts them. **Nobody has run it, so the
first question this program has to answer is how many discrete cages COD actually yields**, which
decides whether the program is viable at all. Expect materially fewer than the CSD would have given.

Two things carry over regardless. Before the transfer arm is worth running, `cage_prior` must
report its heavy-atom distribution against the cage corpus's — on the old corpus only 1.20% reached
the cages' 172-atom minimum and the prior learned to stop at about 59 atoms, and nothing about COD
makes large macrocycles more common. And `cage_goal_directed` has no oracle: see TODO 112–115, where
the conclusion is that cage-affinity labels do not exist in quantity and the data-rich alternative
is guest design against a fixed cage. This is the program where the result may be that the approach
does not work, which is a reportable result.

## 3. What a finished experiment looks like

Four deliverables, the same for every program. An experiment is not finished when the jobs exit.

1. **Every reported number comes from a `generate` job**, 10,000 molecules, three seeds, mean and
   standard deviation. Never from a training job, never from a trajectory, never from one seed.
   Seeds are 1, 2 and 3 — `main.py` guards seeding on `seed > 0`, so seed 0 is not a seed.
2. **`results/aggregate.json` exists**, written by `python scripts/aggregate-seeds.py
   experiments/<name>`. Nothing is averaged by hand.
3. **Every metric is reported twice**, bare and `_filtered` (after the program's triage stack).
   Quoting only the filtered numbers describes the filter; quoting only the unfiltered ones
   describes something nobody would make.
4. **`instructions.md` is updated** with what the experiment turned out to claim, including the
   case where it failed. A failed arm reported as a failure is a result; a failed arm left
   unmentioned is a missing one.

## 4. How to evaluate: which number is the result

`results/metrics.json` carries every key, flat, with nulls that state their own reason and
category. `CLAUDE.md` § Evaluation metrics defines all of them. The headline differs by experiment
type, and reporting the wrong one is the most common way to make a result unreadable:

| Experiment type | Headline | Why that one |
|---|---|---|
| prior / unconditional | `fcd` against the test split | validity, uniqueness and novelty saturate on modern models and no longer separate them. Needs ≥1,000 unique valid molecules on each side or it is not computed |
| transfer | `transfer_arm` against `scratch_control`, on the same split and the same seeds | neither arm means anything alone; the comparison is the claim. The overlaid loss curves are the figure |
| conditional | `class_selectivity_margin`, then `delta_nll` | self-normalizing: an unconditional model scores about zero by construction, and the metric cannot be satisfied by generating generic chemistry |
| goal-directed | `quality_filtered_top10_mean`, with `auc_top10` for the budget | an unfiltered top-10 mean is a reward-hacking score |

Two diagnostics are read beside every goal-directed number, never after the fact:
`top100_scaffold_count` — `top100_warhead_scaffold_count` for PROTAC, where whole-molecule
scaffolds are nearly unique per compound and so cannot detect collapse — and
`top100_outside_domain_rate`. RL against a cheap oracle hacks it by default; these are how that
shows up.

## 5. How to compare: three layers, and only two of them run today

**Layer 1, internal controls.** Built into the experiment and never optional: the from-scratch arm
for a transfer claim, and `baseline_lookup_` plus `baseline_posthoc_` for a conditional one. The
post-hoc baseline is the one that can falsify the conditional claim — if the unconditional model
plus one line of reranking reaches the same `class_selectivity_margin`, the conditioning bought
nothing. It needs `baseline_results_dir` pointing at the unconditional sample; without it those
keys are null and the conditional numbers can be reported but not falsified.

**Layer 2, virtual screening.** Implemented, and the ONLY baseline any program carries. It runs for
every goal-directed experiment. It is
not a job type: `scripts/screen-library.py <rl_job_dir> --library <name>` draws uniformly at
random, scores through the same `CachedOracle` the RL job uses, and writes
`results/screening_<library>.json`; point that job's `screening_baseline_results` at the file and
the metrics layer computes the `vs_*` keys. `vs_delta_top10_at_<budget>` is the comparison. A
generative method that does not beat a random draw at matched budget has not demonstrated
anything, so this layer is a gate, not a courtesy.

**Layer 3, the external baselines — specified, and not runnable. And they live in ONE experiment,
not in the programs.** `benchmark_sample_efficiency` holds five standard tasks at three seeds, and
`reinvent4_benchmark` and `saturn_benchmark` mirror it. **REINVENT4** asks whether a graph-based
model matches a SMILES-based one at the same task. **Saturn** asks whether it matches a model built
for sample efficiency, which is the sharper question for any claim indexed on an oracle budget —
and every budget metric here is. Neither has a prior arm: distribution matching is already reported
as `fcd` against the test split and needs no second model.

**Do not look for an external arm inside a program.** Until 2026-12-14 every goal-directed
experiment specified both, eight arms in total, each against that program's own surrogate. If you
find a config or a document that still says so, it is stale — report it.

What is missing, in dependency order, is the whole of it:

- **The five oracles.** Three are vendored pickles that `tools/install.sh` downloads to
  `tools/pmo-oracles/` and then verifies; **that verification has run on no machine**, so whether
  they unpickle under scikit-learn 1.6 is unknown, and the dangerous outcome is not a crash but a
  mis-restored ensemble returning plausible probabilities. Two are GuacaMol objectives needing
  `oracles.guacamol_bridge`, which does not exist, so those jobs fail at construction — correctly.
- `evaluate_external_sample` is **not implemented**. Both baselines are scored by this
  repository's own metric functions, because a baseline scored by other code is not a comparison.
  Its one difference from `evaluate_generation` is load-bearing: novelty's reference corpora
  cannot be found by walking a checkpoint lineage when there is no checkpoint, so they are passed
  explicitly and asserted equal to those of the arm being compared against.
- No `experiments/reinvent4_benchmark` or `experiments/saturn_benchmark` directory exists, and no
  launcher. Both are launched outside `submit.py` with their own config structure.
- Saturn needs a patch. `oracles/utils.py::construct_oracle_component` is a hard-coded name chain
  with no generic subprocess component, so our oracle cannot plug in. That patch lives here as a
  tracked diff applied at the pinned commit. Reimplementing our objective in Saturn's own
  configuration language is not permitted, for the reason above.

Six fairness conditions must all hold before either comparison is evidence, and they are asserted
by `submit_*.py` against the mirrored job's `results/config.resolved.yaml` rather than documented:
pinned version and commit; the same task corpus and split directory; matched tuning effort, stated
for both sides; the diversity filter disabled or matched on both sides, with both configurations
reported; matched molecular size constraints, which matters most for PROTAC mass; and a shared
oracle cache so the call counts mean the same thing. A comparison failing any one of them does not
go in the paper.

Whoever picks this up builds it once, for `benchmark_sample_efficiency` alone. It is the largest
single piece of unwritten work in the repository, and since 2026-12-14 it blocks nothing in any
program: the external comparison left the programs for that one experiment, and every program's
baseline column is virtual screening, which is implemented.

## 6. Things that will trip you up

- **The conditional panels were rebuilt onto the settled targets on 2026-12-13** and the smoke
  jobs were not. `protac_conditional` is now SMARCA2 / AR / KRAS and `mg_conditional` is
  GSPT1 / VAV1 / CK1α, both resolved through `data/surrogates/target_symbol_map.tsv` so a
  conditional class and a surrogate label set name the same molecules. The `smoke_*` jobs still
  declare the old three columns, because they run on a 300-molecule `dev_*_classes` fixture that
  was not rebuilt; each pins its own panel explicitly and says why. Two MG classes sit below the
  300-molecule floor — VAV1 at 196 and CK1α at 260 unique flattened molecules — which is a cost
  `CLAUDE.md` names in advance and which is reported with denominators rather than hidden.
- **A stale container image is a silently old environment.** It carries its own copy of
  `uv.lock`, `pyproject.toml` and `tools/install.sh`, and nothing warns you when one of them moves.
  Rebuild after a `git pull` that touches any of the three. Nobody can hand you a `.sif`: the
  architecture decides which torch wheel is correct inside one, so images are never shared.
- **`conditioning.properties` is positional and silent.** Slot *i* is class *i*. A permuted list
  conditions on one class, reports it as another, and writes a byte-identical HDF5 — no shape, no
  count and no checksum differs.
- **Omitting a config key *is* inheriting it.** There is no flag for that and no way to ask a
  config what it inherited; read `results/config.resolved.yaml` after the fact.
- **Architecture keys come from the checkpoint**, not the config, whenever `resume_from` is set.
  A config that sets one to a conflicting value is an error rather than a silent override.
- **`split_type` is declared per experiment and the split set is immutable.** A preprocess job
  pointed at an existing split directory with a different seed or fraction raises. Two models
  evaluated on different test sets are not comparable, and there is no force-resplit flag.
- **The test split stays closed** until the model is fixed. Not for early stopping, not for a
  sanity check, not for choosing a hyperparameter.
- **`python scripts/check-experiments.py` reports 133 failures today and that is expected**: 132
  are a `split_dir` that does not exist because its `preprocess` job has not run, and the 133rd is
  the unwritten `protac_enumerated.smi`. It names no missing input and no silently inherited
  parameter. Read the count as a to-do list, not a defect list.

## 7. Your first day

Nothing here needs a cluster or a download.

```bash
pytest                                      # 192 tests, all on CPU
python scripts/check-experiments.py         # every config resolves
python submit.py experiments/tutorial_preprocess/jobs/preprocess   # ~5 s
```

Then the five walkthroughs in `tutorials/`, one per job type, each end to end on a laptop in
minutes on a committed dataset. Then your program's `instructions.md` files, in the order §2 lists
them. Then `RUN.md`, which is the cluster sequence and assumes all of the above.

Every program has `smoke_*` jobs — a few steps on a tiny subset — and they are the first thing to
submit on the cluster, before any real job. A smoke job that writes its `metrics.json` has proved
the whole path end to end for a few minutes of allocation.
