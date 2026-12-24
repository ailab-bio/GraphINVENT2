# TEAM.md

Who runs what, and what counts as a finished experiment. One pair of people per program.

This file is the division of work and the reporting contract. It is not a runbook and not a
specification: `RUN.md` is the sequence to execute, `AGENTS.md` defines every metric named below,
and each `experiments/<name>/instructions.md` says what that one experiment claims. Where this file
needs one of them it points rather than repeating, so a number is defined in exactly one place.

---

## 1. The assignment

Five programs, since surfactant was added on 2026-12-14. A pair owns a program end to end: its
corpora, its downstream experiments, its baselines and its numbers. Nobody owns a job type across
programs, because the unit that has to be internally consistent is the program — one `max_n_nodes`,
one atom vocabulary, one split set.

**That list used to end "one prior", and since 2026-12-15 it does not.** All three priors train on
ZINC250k, and MG, battery and surfactant share one of them. A program's prior is no longer its own.

| Program | Chemistry | Prior | Task corpora | Owners |
|---|---|---|---|---|
| PROTAC | bifunctional degraders | `prior_medium` — ZINC250k @ 150 | `tpddb_protac_combined` (~1.32M: 23,276 real **+** the enumerated library), `tpddb_protac` (23,276), `tpddb_protac_cond` | |
| MG | molecular glues | `prior_small` — ZINC250k @ 75 | `tpddb_glue` (5,523), `tpddb_glue_cond` | |
| battery | electrolyte solvents | `prior_small` (shared) | `battslm` (115,714), `battp30k` (29,519) | |
| cage | coordination cages | `prior_large` — ZINC250k @ 440 | `cage_organic` (6,018); `cage_moc` **not built** | |
| surfactant | amphiphiles: anionic, cationic and nonionic | `prior_small` (shared) | `surfactant` (**in-house, not on disk**) | |

ZINC250k is 249,455 molecules and lives once at `data/datasets/zinc250k/zinc250k.smi`; the three
caps read it through three `dataset_dir`s, because `max_n_nodes` sets the width of every stored
tensor and one split set cannot serve two caps.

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

**Arrhenius is the primary cluster** as of 2026-12-16, and it is **two architectures**: the `gpu`
partition is aarch64 (4 × GH200 with Arm Grace, 72 cores) and `cpu` and `fat` are x86-64 (AMD Turin,
128 cores). Everything trained runs on `gpu`, every `preprocess` job on `cpu`, and one container
image cannot serve both. Berzelius has its own section in `RUN.md`; skip it unless you run there.

Three Arrhenius conventions reach past the `slurm:` block and into what you type:

- **The account carries the partition.** `<project>-gpu` for the GPU nodes, `<project>-cpu` for the
  CPU and fat ones, and a submission with no `-A` is rejected. Keep both whole strings in `$ARR_GPU`
  and `$ARR_CPU` — what `submit.py` renders is then exactly what you maintain — or keep the base in
  `$NAISS_PROJECT` and let it append the suffix each job needs.
- **The storage project need not be the project your jobs charge.** Nothing derives a path from an
  account: `$GI2_DATA` is set directly, and it is as likely to be a shared group directory as a
  per-user one.
- **`cpu` is the default partition.** A GPU job that names no partition does not fail; it lands on
  CPU nodes with no GPU, where `device: cuda` raises inside an allocation. `submit.py` always emits
  `-p`.

`RUN.md` Step 1 sets up the `~/.bashrc` accounts and paths everything else is written in terms of, and
Step 3 is the only step that branches on the machine; everything else is values in
`config/defaults.yaml`, whose comments carry both clusters' sets.

**You run in a container there, and you build two of them**, each in an interactive job on the
partition it is for: `apptainer build --fakeroot "$GI2_SIF_GPU" container/graphinvent.def` on `gpu`,
the same with `$GI2_SIF_CPU` on `cpu`. One command each, and each installs PROTAC-Splitter, RetroTAC
and REINVENT4 for you — four of the old setup steps gone. Three things to know:

- **Rebuild when `uv.lock`, `pyproject.toml` or `tools/install.sh` changes.** Nothing warns you, and
  a stale image is a silently old environment.
- **Nobody will give you a `.sif`.** Images are not committed or shared, because the architecture
  decides which torch wheel is correct inside one.
- **Both images live on project storage**, never under `$HOME`, which Arrhenius refuses to run an
  image from.

On your laptop there is no container; `RUN.md` Step 3 has the native install, which is also the
fallback if the cluster refuses an unprivileged build.

**Arrhenius documents no idle-GPU termination policy**, unlike Berzelius, so a `generate` job's low
duty cycle is not a standing risk. An idle GPU is still charged for its whole wall time, and the
allocations are per month and do not roll over.

## 2. The experiments, per program

**Restructured 2026-12-15, and the shape of the ownership changed with it.** Every prior now trains
on ZINC250k and nothing else, so there are **three priors rather than five** and **five transfer
experiments rather than three**; a program becomes itself at the transfer step. `PROGRAM.md`
§ "The prior structure" is the document to read before touching any of it. Two practical
consequences for whoever owns a program:

- **You no longer own your prior.** MG, battery and surfactant share `prior_small`; PROTAC owns
  `prior_medium` and cage owns `prior_large`, but both train the same corpus at a different cap. A
  change to a prior is a change to somebody else's program.
- **`prior_small` cannot be built until the surfactant corpus arrives.** Its `extra_dataset` must
  scan all three task corpora to give them one feature vocabulary, and the surfactant corpus is the
  only one carrying charged head groups. Building without it yields a checkpoint
  `surfactant_transfer` cannot load. So the surfactant corpus is now a blocker for the glue and
  battery programs too.

Status is as of 2026-12-15 and is the honest state of the tree, not the design. "Blocked" means a
job raises or has no input; the blocker is named so nobody rediscovers it.

**Who runs which program, and in what order, is in `RUN.md` § "Programs".** This
section says what each experiment claims and where its numbers come from; that one says what to
submit. Keep the owners in one place — there.

### PROTAC — six experiments, 79 jobs

| Experiment | What it claims | Numbers come from | Status |
|---|---|---|---|
| `prior_medium` | the MEDIUM prior: unconditional training on **ZINC250k at cap 150** | `generate_prior` ×3 seeds | **Runnable.** Repointed from the synthetic library 2026-12-15 |
| `protac_transfer` | transfer beats from-scratch on the **combined** corpus — real degraders *and* the ~1.3M enumerated recombinations, merged and deduplicated | `generate_transfer` and `generate_scratch`, ×3 seeds | **Runnable, and the long pole of the project.** `preprocess_combined` decomposes 1.32M molecules with PROTAC-Splitter to group them by warhead scaffold: tens of hours, cold cache. Submit it first |
| `protac_conditional` | one model conditions on target class | `generate_panel`, `generate_<class>`, `generate_unconditional`, ×3 | **Runnable.** Panel is SMARCA2 / AR / KRAS, the same trio the campaigns use; 8,357 molecules, none dropped for multi-class annotation |
| `protac_conditional_esm2` | zero-shot to a target never trained on | — | **Does not exist.** Needs its own `conditioning.source`; `condition_dim` is bound to named property columns in four validations |
| `protac_goal_directed` | RL finds potent chemistry within an oracle budget | `generate_best_agent_<target>` ×3 | **Blocked** behind `protac_transfer`. Five targets × 3 seeds = 15 `rl_*` jobs; the reward `pooled/pdc50.pickle` is fitted and on disk |
| `protac_selectivity` | a SMARCA2-minus-SMARCA4 margin can be optimized | `generate_best_agent` ×3 | **Blocked.** Names `data/surrogates/protac_delta_pdc50_oracle.pickle`, which no `fit.sh` writes and which is specified nowhere |

### MG — five experiments, 53 jobs

| Experiment | What it claims | Numbers come from | Status |
|---|---|---|---|
| `prior_small` | the SMALL prior: unconditional training on **ZINC250k at cap 75**. **Shared with battery, surfactant and the benchmark** — it was `mg_prior` until 2026-12-15 | `generate_prior` ×3 | **Blocked on the surfactant corpus**, which its `extra_dataset` must scan; see the note above |
| `mg_transfer` | transfer beats from-scratch on glues | `generate_transfer`, `generate_scratch`, ×3 | **Runnable.** The cleanest transfer demonstration in the project: a measured domain shift, median max ECFP4 Tanimoto 0.287 |
| `mg_conditional` | conditions on target class | `generate_panel`, `generate_<class>`, `generate_unconditional`, ×3 | **Runnable, but read §6 first.** Panel is GSPT1 / VAV1 / CK1α; two classes are under the 300 floor |
| `mg_conditional_esm2` | zero-shot to an unseen target | — | **Does not exist** |
| `mg_goal_directed` | RL finds GSPT1-selective chemotypes | `generate_best_agent` ×3 | **Runnable.** Read `experiments/surrogate_mg_optimization/PERFORMANCE.md` before quoting `success_rate`: the label is an annotation, not a measurement, and the operating point is per publication, not per molecule |

### battery — three experiments. Gained a transfer experiment on 2026-12-15

| Experiment | What it claims | Numbers come from | Status |
|---|---|---|---|
| `battery_transfer` | transfer from `prior_small` beats training on Batt-SLM alone | `generate_transfer` and `generate_scratch`, ×3 | **Half runnable.** `scratch_control` — which is literally the job `battery_prior/prior_battslm` was, and **is the published procedure**: the source work trains directly on Batt-SLM with no transfer stage — runs now. `transfer_arm` waits on `prior_small`. **Report the funnel from the control; report the comparison separately.** `max_n_nodes` rose from 16 to 75 because the shared prior sets it, so the action space now extends far above anything in the corpus and drift to larger molecules is a live reward-hacking route |
| `battery_conditional` | conditions on a continuous dipole moment | `generate_low`, `generate_high`, `generate_from_train`, `generate_unconditional`, ×3 | **Runnable** to the sample. Measuring the *achieved* dipole needs PiNet2, which is inventoried and not installed |
| `battery_goal_directed` | a non-fluorinated weakly-solvating solvent survives the funnel | `generate_best_agent` ×3 at **60,000** molecules | **Blocked.** `score_components: ["battery_s7"]` with no `oracles:` block; the six S7 terms are unimplemented and it raises at startup by design |

### cage — two experiments exist, one does not

| Experiment | What it claims | Numbers come from | Status |
|---|---|---|---|
| `prior_large` | the LARGE prior: unconditional training on **ZINC250k at cap 440** | `generate_prior` | **Runnable.** Repointed from `cage_organic` 2026-12-15 |
| `cage_transfer` | transfer beats from-scratch on 6,018 constructed imine cages | `generate_transfer` ×3 and `generate_scratch` | **Runnable.** `scratch_control` is the job `prior_large/prior_cages` was |
| `cage_goal_directed` | — | — | **Does not exist.** No directory and no oracle: see TODO 112–115, where the conclusion is that cage-affinity labels do not exist in quantity and the data-rich alternative is guest design against a fixed cage |

**This is the program the restructure put at risk, and the risk is specific.** The prior now trains
on ZINC250k, which maxes at **38** heavy atoms, while this corpus's median is **180** — a 7.8× step,
against 1.5× for glues and 2.7× for degraders. A model learns from its corpus above all *when to
stop*, so the prior terminates at drug size and every bit of cage-scale assembly is learned from
6,018 transfer examples. That is the same failure mode already on record for the superseded MCD
prior, which stopped at about 59 atoms.

**The first measurement to make is `prior_large/jobs/generate_prior`'s heavy-atom distribution against
this corpus's.** If the prior stops at ~25 atoms, the comparison against `scratch_control` becomes
the whole story, and a scratch model that does no worse means the prior bought nothing — a
reportable result about transferring across a size boundary.

The metal-organic half is separately blocked. `cage_moc` does not exist; the route is the
public-domain COD (`scripts/cod-fetch-cages.py`, then `cage-create-dataset.py --source moc`), nobody
has run it, and **the CIF reader has never been validated end to end against a known structure** —
which `cage_transfer/instructions.md` makes a gate on the entire metal-organic half. This is the
program where the result may be that the approach does not work, which is a reportable result.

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
category. `AGENTS.md` § Evaluation metrics defines all of them. The headline differs by experiment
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

- **The corpora carry stereochemistry and the model does not.** 63.1% of ZINC250k molecules have a
  defined stereocenter or double-bond geometry — 222,217 centers — and `use_chirality` is **false**,
  so the node features have no chirality block and `MolecularGraph` discards all of it. Generated
  molecules are flat. Two live consequences: a flat molecule is not the same compound as either
  enantiomer, and **stereoisomers are the same training example twice** — 7.04% of `tpddb_protac`
  rows collapse to a graph another row already supplies. Run
  `scripts/check-stereochemistry.py` before you reason about any corpus. What is NOT affected is the
  splits: scaffolds are computed with `includeChirality=False`, so stereoisomers share a split group
  and no identical graph straddles train and test — measured over all 1,223 collapsing groups.
- **Standardization lives in the builders, not in `preprocess`.** Each corpus is canonicalized,
  deduplicated and filtered by its own `scripts/*-create-dataset.py`, which records what it removed in
  that corpus's `PROVENANCE.json`. So "re-run preprocessing" does not re-standardize anything — the
  builder does. The builders had drifted apart and were reconciled on 2026-12-18; `RUN.md` B6 carries
  the table of which filter each applies. Two still differ by design and one is a gap: `cage` has no
  molecule-level duplicate check.
- **A corpus that rebuilds differently is probably a different RDKit, not a different corpus.** The
  canonical SMILES these corpora are keyed on is RDKit's, and its choice between `/` and `\` for a
  double-bond geometry moves between releases: a ZINC250k rebuild returned all 249,455 molecules with
  80 spelled the other way, identical by InChI. Every `PROVENANCE.json` records `rdkit_version` since
  2026-12-18 — compare it first.

- **The conditional panels were rebuilt onto the settled targets on 2026-12-13** and the smoke
  jobs were not. `protac_conditional` is now SMARCA2 / AR / KRAS and `mg_conditional` is
  GSPT1 / VAV1 / CK1α, both resolved through `data/surrogates/target_symbol_map.tsv` so a
  conditional class and a surrogate label set name the same molecules. The `smoke_*` jobs still
  declare the old three columns, because they run on a 300-molecule `dev_*_classes` fixture that
  was not rebuilt; each pins its own panel explicitly and says why. **One MG class sits below the
  300-molecule floor, and it is there on purpose.** CK1α was under it and is not since AutoTPD+ was
  merged, at 327. VAV1 is at 204 and stays, because it is the panel's positive control: the floor
  governs conditional claims, a control's job is to fail loudly if the mechanism is broken, and that
  needs separability rather than count. VAV1 shares none of its 102 Murcko scaffolds with either
  other class, where GSPT1 and CK1α share three with each other — measured, and committed at
  `scripts/measure-mg-panel-separation.py`, which is committed and rerunnable. Read its
  per-class numbers against their denominator
  and do not quote them as a conditional result on their own.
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
- **The edge vocabulary is SINGLE / DOUBLE / TRIPLE / DATIVE — four features, the same four for
  every program**, since 2026-12-15. `use_aromatic_bonds` is false, so preprocessing kekulizes;
  `use_dative_bonds` is true everywhere, including the four programs with no metals, because it is
  a `SHAPE_KEY` and a prior trained without it could never be fine-tuned onto a cage corpus. Two
  things follow for you: run the **kekulization pre-flight** (RUN.md step B4) before any new corpus
  is preprocessed, and expect a small dative-bond contribution to invalidity on organic corpora —
  `graph_to_mol` counts such a molecule invalid rather than repairing it.
- **`check-experiments.py` has four checks and only the first is expected to be non-zero.** The
  other three — missing inputs, silently inherited parameters, and checkpoints whose producer never
  writes them — must all read zero, and a non-zero there is a real defect rather than a to-do.
- **`python scripts/check-experiments.py` reports 189 failures on the first check today and that is expected**: nearly
  all are a `split_dir` that does not exist because its `preprocess` job has not run, and the rest
  are the surfactant program's absent corpus. It names no missing input and no silently inherited
  parameter. Read the count as a to-do list, not a defect list.

## 7. Your first day

Nothing here needs a cluster or a download.

```bash
pytest                                      # 210 tests, all on CPU
python scripts/check-experiments.py         # every config resolves
python submit.py experiments/tutorial_preprocess/jobs/preprocess   # ~5 s
```

Then the five walkthroughs in `tutorials/`, one per job type, each end to end on a laptop in
minutes on a committed dataset. Then your program's `instructions.md` files, in the order §2 lists
them. Then `RUN.md`, which is the cluster sequence and assumes all of the above.

Every program has `smoke_*` jobs — a few steps on a tiny subset — and they are the first thing to
submit on the cluster, before any real job. A smoke job that writes its `metrics.json` has proved
the whole path end to end for a few minutes of allocation.
