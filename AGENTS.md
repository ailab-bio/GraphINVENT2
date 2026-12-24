# AGENTS.md

The specification for GraphINVENT2: what the system is, what it guarantees, and what every job type
and every metric means. Operations live in `RUN.md`, with `CHECKLIST.md` as its bare command sequence,
the science in `manuscript/experiment-plan.md`, and open defects in `TODO.md`. Nothing is duplicated
between them; where one needs another, it points.

GraphINVENT2 is a graph-based molecular generative model for 2D molecular generation. It extends the
original GraphINVENT with conditional generation, and keeps transfer learning and RL-guided
optimization while making both easier to use and more efficient. It is a research codebase with one
maintainer. It is not a library, a product, or a framework.

**This document describes the target design.** Where the code does not yet match it, the gap is in
[Status](#status) and nowhere else. Build toward this document; do not preserve current behavior that
contradicts it. A capability asserted here and absent from the code is a bug in one of the two.

---

## Working principles

These exist because agent-written code drifts toward defensive complexity. Follow them literally.

- **Prefer deleting to adding.** A change that removes code and keeps behavior is a good change.
- **No new abstraction without approval.** No base classes, registries, plugin systems, factory
  functions, or dependency injection. If you think one is needed, say why and wait.
- **No new config parameter unless a planned experiment varies it.** A parameter that always takes
  the same value is a constant. Put it in the code.
- **No new test file without a stated justification.** See [Tests](#tests).
- **No backwards compatibility.** No shims, no deprecation warnings, no aliases for renamed things.
  Breaking changes are free here.
- **Fix bugs, do not document them.** If you find broken behavior, fix it. Do not add a note
  describing the breakage and route around it.
- **Fail loudly.** Do not catch an exception to continue with a default. Crash with a message that
  names the key, the value, and the values that are implemented. A configuration value that selects
  a behavior the code does not implement must never fall through to a default: see
  [Behavior-selecting keys](#behavior-selecting-keys).
- **Inline single-use helpers** unless the name carries real meaning.
- **Do not add logging, progress bars, or output files** beyond what is specified here.
- **Do not tune hyperparameters.** See [Hyperparameters](#hyperparameters).
- **American spelling throughout**, in code, comments, docstrings, documentation, tutorials and
  output messages: optimize, normalize, analyze, behavior, color, center, modeling, labeled,
  initialize, visualization.

When a task is ambiguous, ask rather than building the general version that covers both readings.

---

## Platform guarantees

Two environments, and the code must work in both without edits: a MacBook on Apple silicon for
development, and a SLURM cluster for the real runs. **The cluster is Arrhenius**, the NAISS system,
as of 2026-12-16. It has three partitions and **two architectures**, and the whole cluster-facing
design turns on that:

| partition | hardware | architecture |
|---|---|---|
| `cpu` — **the default partition** | 2 × AMD Turin 128-core, 768 GB RAM | x86-64 |
| `fat` | the same, 3 TB RAM | x86-64 |
| `gpu` | 4 × NVIDIA GH200 with Arm Grace 72 CPUs, 512 GB RAM | **aarch64** |

**One container image cannot serve both halves.** Training and generation run on `gpu`, the
forty-six `gpus: 0` jobs run on `cpu`, so there are two images built from one definition:
`slurm.container_gpu` and `slurm.container_cpu`, chosen by `submit.py` from the job's `gpus` as the
partition is. The Arrhenius documentation says to build each on the node type it is for. Berzelius
was the target between 2026-12-15 and 2026-12-16 and is now the documented variant; the aarch64
handling deleted with Arrhenius then has returned with it.

**The account carries the partition.** Arrhenius requires `<project>-gpu` for the GPU nodes and
`<project>-cpu` for the CPU and fat ones, and rejects a submission with no `-A` at all. Two keys
supply them and the first wins: `slurm.account_gpu` / `slurm.account_cpu`, the whole strings read
from `$ARR_GPU` and `$ARR_CPU`, or `slurm.account`, the base from `$NAISS_PROJECT`, which
`submit.py` suffixes per job. A base already ending in either suffix is used as it stands, which is
how the Berzelius variant sets one account for both partitions.

**Three allocations, granted and reported separately** by `projinfo`: GPU-hours, CPU core-hours and
storage, **per month**, so an unspent month does not roll over. A `gpus: 0` job spends the CPU
allocation rather than the GPU one, and on a shared CPU node whichever of cores and memory is larger
dictates the bill.

**The maximum wall time is 72 hours, measured rather than documented.** The Arrhenius pages say to read
the limit off `sinfo`; on 2026-12-17 it reports `3-00:00:00` for `cpu`, `fat` and `gpu` alike. So
`slurm.max_time`'s 72 hours is the real ceiling and no longer the Berzelius placeholder it began as, and
`submit.py` refuses to render a script above it rather than letting `sbatch` reject one, because a
rejection arrives after the preprocess job in the chain has already run. A job asking for exactly
72 hours is accepted and has no headroom, which is `prior_small/jobs/prior_zinc`'s position.

**No idle-GPU termination policy is documented on Arrhenius**, a real difference from Berzelius,
where a job under 90 W of moving-average power (measured idle 52 W, documented as rising to at least
100 W), or holding no GPU on a DGX, is terminated and the owner emailed — `jobgraph <jobid>` being
the diagnostic, with exemptions for the first hour, `interactive` under eight hours, any reservation,
the CPU partition and whitelisted projects. The job type exposed to that rule is `generate`, whose
decode is a sequential Python loop. Arrhenius describes no such rule, which removes the risk without
making an idle GPU free: it is charged for its whole wall time either way.

**Storage is three areas and the file count is the quota that runs out first.** `/home/$USER` has a
quota of 30 GiB and 500,000 files against a hard limit of 45 GiB and 750,000, NSC does not raise the
home allocation, and Apptainer refuses to run an image stored there;
`/nobackup/proj/disk/<project>` (and `flash/` beside it) is per project and shared by everyone on
it, with no snapshots and no backup — **250 GiB is the documented floor, not a real allocation, so
read the actual numbers off `storagequota`**; `/scratch/local` is node-local, sized from the cores
allocated and erased between jobs, and there is no global scratch file system. **Quota is not the
wall: the hard limit is**, with a grace period above the quota — normally 30 days, 90 for files
during the Dardel migration — and migration-inflated hard limits that will be lowered again. `storagequota`
reports bytes and files, and the file count is what an environment of small files exhausts — which
is why the environment is an image rather than a conda tree.

Everything that differs between clusters is a value under `slurm:` in `config/defaults.yaml`.
Everything small runs locally, which includes the tests, the development experiments, every tutorial
and any debugging. If a change makes the laptop path slower or harder, that is a regression even when
the cluster path gets faster.

**On a cluster the environment is a container, and that is the default rather than an option.**
`container/graphinvent.def` builds an Apptainer image from `uv.lock`, carrying the project's
dependencies, PROTAC-Splitter, RetroTAC, REINVENT4 and GuacaMol in their own interpreters, and the
RetroTAC ensemble weights and the three vendored benchmark classifiers, so a compute node with no
outbound network needs nothing from a login node. The
repository, the data root and `tools/splitter-cache/` stay outside it and are bind-mounted, so a
config or source edit needs no rebuild. **The laptop is native and must stay native**: Apptainer
does not run on macOS and a container cannot reach MPS, so a container-only design would break the
MPS guarantee below and the promise that the tests pass on a laptop with no GPU. The image is built
per machine, is never committed and is never copied between clusters, because which torch wheel is
correct inside it is decided by the architecture it was built on.

- **Three devices: CPU, CUDA and MPS.** Device checks follow one pattern and `pin_memory` stays
  CUDA-only. A job produces the same metrics on all three within floating-point tolerance, and the
  tests pass on a laptop with no GPU.
- **An accelerator that is asked for and absent falls back interactively and is fatal inside a SLURM
  allocation.** Falling back there spends the whole walltime on the wrong device and still writes
  plausible metrics stamped with a device nobody reads, so the job crashes instead. **A job declaring
  `gpus: 0` is a different case and does not crash**: it asked for no accelerator, so its device is
  `cpu` and the absence is its own request rather than a broken image, driver or partition.
- **`n_workers` is 0, and a non-zero value is rejected.** The HDF5 dataset holds an open file handle,
  which cannot be pickled for a spawned worker and is not fork-safe for a forked one, where it
  corrupts the loaded graphs rather than failing. Control loading cost with `block_size`.
- **No cluster-specific code paths.** Anything that differs between Arrhenius and another SLURM
  cluster is a value under `slurm:`, never a branch in Python. If you find yourself writing
  `if cluster == "arrhenius"`, stop. A key may legitimately be null on one cluster and set on
  another: `partition`, `reservation` and `constraint` all are, and no `#SBATCH` line is written
  for a null one, because a Berzelius GPU job names no partition while an Arrhenius one must.
  **Five things are chosen from the job's own `gpus` rather than from a cluster name**, and that
  is the pattern to follow for anything similar: the partition (`partition_gpu` / `partition_cpu`),
  the account (`account_gpu` / `account_cpu`, or the `-gpu` / `-cpu` suffix appended to a base
  `account`), the image (`container_gpu` / `container_cpu`, because the two partitions are two
  architectures), **the `device`, which is `cpu` in any allocation whose `gpus` is 0 — that job asked
  for no GPU, so `cuda` is unsatisfiable by its own request rather than by a broken node, which is the
  one case the refusal below does not cover** (it was four until 2026-12-18, and the gap took out all
  nineteen `gpus: 0` jobs — every `preprocess` job in the repository inherited `device: cuda` from
  `config/defaults.yaml`, was sent by that same key to the CPU partition, and died in `resolve()`
  before reading a molecule), and whether `--nv` and `constraint` are emitted at all — a CPU node has no NVIDIA
  driver to bind and matches no GPU feature, and a CPU job carrying `-C thin` pends forever rather
  than failing. Each pair takes precedence over its single-value form, so an explicit `account` or
  `container` still overrides.
  `container` is the explicit override of that pair and is the same shape of key: an image path on
  a cluster, null on the laptop, where the rendered `run.sbatch` runs the interpreter that rendered
  it instead. Where the external tools
  of `tools/README.md` live is likewise a value and not a branch -- `GRAPHINVENT_TOOLS`, read once in
  `src/metrics/_core.py`, which the image sets to its own copy.
- **Three architectures, and that is Arrhenius' doing.** Development is macOS arm64, the `cpu` and
  `fat` partitions are linux x86-64, and the `gpu` partition is linux aarch64 (GH200 with Arm
  Grace), so every dependency must resolve on all three; one shipping x86 wheels only is unusable
  on two of them. This bullet said "two, not three" between 2026-12-15 and 2026-12-16, when
  Berzelius — x86_64 on both its clusters — was the target. On x86-64 the PyPI torch wheel is
  already a CUDA build, so `uv sync --frozen` installs exactly the lock and nothing is layered over
  it; **on aarch64 that has historically not held**, and the `torch.version.cuda` assertion in the
  image's `%post` and `%test` is what decides rather than an assumption. If it fires on an aarch64
  build, the fix is to layer the cu130 wheel over the lock inside the image — never to declare that
  index in `uv.lock`, which would force it on the laptop too. **It did not fire**: the aarch64 image
  built on 2026-12-17 carries `torch 2.14.1+cu130` and reports CUDA 13.0 on a GH200, so the lock
  resolves to a CUDA build on this architecture and nothing is layered over it on either.
- **Paths are configuration, and no project identifier is in the repository.** Cluster home
  directories have small quotas — 30 GiB on Arrhenius, which NSC does not grow — and data belongs on
  project storage, so the `data/` and `experiments/` roots are configurable and never hard-coded. A
  project name identifies a funded allocation and this repository is public: it appears in no
  committed file. **Every per-person value lives in the user's `~/.bashrc`** (`RUN.md` step A1): the
  accounts, as `ARR_GPU` and `ARR_CPU` (the whole strings, one per partition) or as `NAISS_PROJECT`
  (the base, which `submit.py` suffixes per job), and the paths `GI2_DATA`, `GI2_ROOT`,
  `GI2_SIF_GPU` and `GI2_SIF_CPU`, named so they cannot collide with another project's roots in the
  same file. **THE STORAGE PROJECT NEED NOT BE THE PROJECT THE JOBS CHARGE**, and a group's data is
  as likely to sit in a shared subdirectory as under `$USER`, so `GI2_DATA` is set directly and
  nothing derives a path from an account. This document claimed the account doubled as the directory
  name until 2026-12-16, which is true of an Arrhenius project in general and false of any particular
  setup. `scripts/cluster-env.sh` **checks** these rather than deriving them, accepts either account
  route, collapses repeated slashes in the paths, and refuses to proceed outside `/nobackup`. All 17
  experiments hard-coded an account until 2026-12-15.
  **A `${VAR}` in any config value is expanded from the environment**, which is what makes that
  promise keepable rather than aspirational: `config/defaults.yaml` ships `account_gpu: ${ARR_GPU}`,
  `account_cpu: ${ARR_CPU}`, `account: ${NAISS_PROJECT}` and the two `container_*` keys as
  `${GI2_SIF_GPU}` and `${GI2_SIF_CPU}`, so nobody edits a tracked file to run on a cluster. Until 2026-12-16 there was no expansion at all and `RUN.md` told the
  reader to write the account into `config/defaults.yaml`, two paragraphs above a warning not to
  commit it. **An unset variable resolves the value to null**, not to an empty string and not to the
  literal, so the laptop behaves exactly as before — `slurm.account` is null there and `submit.py`
  raises its named error, rather than rendering `#SBATCH -A ` and letting `sbatch` reject the job
  after the preprocess job has run. A partly-literal value expands the same way and is also null
  when its variable is unset, because half a path is worse than no path.
- **Nothing requires a GPU.** Every job type runs on CPU, slowly. A code path that only works on CUDA
  is a bug.

Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`; that pair is the single source
of truth, on every machine, and nothing else declares a dependency. RDKit, PyTorch, h5py, numpy, PyYAML and matplotlib are core; fcd,
XGBoost, PROTAC-Splitter and AutoDock Vina are optional extras used by evaluation and RL only. The
install commands are in `RUN.md`. Adding a core dependency needs a reason.

---

## Hyperparameters

Hyperparameter search is out of scope. Values come from prior GraphINVENT work, principally Atance et
al. (2022), *J. Chem. Inf. Model.* 62:4863, and Nori et al. (2022), arXiv:2211.02660, and from the
defaults in `github.com/olsson-group/RL-GraphINVENT`.

The RL settings are fixed: BAR loss with `alpha = 0.5`, `sigma = 10` for property-shaping objectives
and `20` for activity objectives, best agent updated every 5 learning steps, 200 learning steps, and
a score of zero for invalid, improperly terminated and duplicate molecules.

**Molecules per learning step is 256, settled 2026-12-14.** This paragraph read "1,000 molecules
per learning step" until then, while every `rl_batch_size` in the repository is 256 and always has
been — 42 of 42 campaigns. The maintainer settled it at **256**, which is what the configs run and
what the derived walltimes assume; the 1,000 came from prior work and is not what this project
uses. `rl_batch_size` is therefore a constant that lives at the experiment layer because
`check-experiments.py` requires a goal-directed job to name it, not because any experiment varies
it.

`max_n_nodes` is the exception, because the data sets it rather than anyone choosing it. The rule was
the 99th percentile heavy-atom count of the dataset; **since 2026-12-15 it is the maximum of the TASK
corpus plus headroom, and the 99th-percentile rule is retired.** Two things forced that. Sparse
storage, built 2026-12-12, removed the reason for the percentile: cost grew with the *declared*
maximum under the dense format, so a long tail taxed every molecule, and it no longer does — a row
costs what its own molecule costs. And every prior now trains on ZINC250k while being fine-tuned onto
a much larger task corpus, so the cap is set by a corpus the prior's own data says nothing about: a
model capped below a task molecule's size cannot represent it at all.

**Three values, one per prior, and every experiment in a program carries its program's.**

| cap | corpus it is set by | measured | excluded at the cap |
|---|---|---|---|
| **75** | `tpddb_glue`, median 34, max **71** | 5,495 molecules, 2026-12-17 | none |
| **150** | `tpddb_protac`, median 64, p99 108, max **141**; the combined corpus it is merged into runs median 74, p99 115, max **150** | 23,280 curated and 1,326,499 combined, 2026-12-17 | **4** real degraders, 151–193 heavy atoms |
| **440** | `cage_organic`, median 180, p99 340, max **436** | 6,018 cages | none |

**This row named the wrong corpus until 2026-12-16.** The median 63 / p99 108 / max 141 it gave for
`tpddb_protac_combined` are the *curated* corpus's figures, as its own measured column said, and the median was 64
rather than 63 on the committed file; the corpus the model actually trains on is the combined one, measured at
median 74 and reaching the cap exactly, because the enumerated recombinations extend above the largest real
degrader. Neither reading changes the cap, which is why this went unnoticed.

The 108 this paragraph used to give for degraders was that corpus's 99th percentile and excluded the
real 1% tail between 108 and 141; 54 for glues excluded 1.59% of them. Battery's 16 is gone as a
separate value — battery shares the small prior, so it runs at 75, which is far above anything its own
corpus contains. **The corpora are built with `--max-heavy-atoms` set to the cap**, so an excluded
molecule is excluded by the builder with the count in `PROVENANCE.json` rather than silently inside a
preprocess run.

Preprocessing decomposes each molecule into one subgraph per construction action, so training-set
size, HDF5 size and epoch time all grow superlinearly with molecule size. Measure on a small subset
before committing to a full run. What the cap still sets is the dense mini-batch,
`batch_size x max_n_nodes^2 x n_edge_features` floats: at batch 1000 and four edge features that is
0.09 GB at 75, 0.36 GB at 150 and 3.1 GB at 440.

**Coordination cages break that advice rather than following it, and the number is 400.** The 23
curated M4L6 cages run from 172 to 384 heavy atoms (Ahmad 2024, Table 2), so the 99th percentile *is*
the maximum and there is no tail to cut. Nothing smaller works: a `max_n_nodes` of 220, which that
thesis used, silently excludes **nine** of its own 23 cages — those at 228, 232, 232, 256, 256, 281,
282, 364 and 384 — leaving 14 of the 23, the four at exactly 220 among them. This paragraph said
"four excluded" until 2026-12-12, counting only the cages above 280; the count was taken from the
wrong end of the table and understated the exclusion by more than half.

Read Ahmad 2024 Table 2 with care: it lists 21 heavy-atom counts for 23 cages and is internally
inconsistent. One row is headed `TetraCage_nr9&15` and marked "Invalid SMILES" while `nr15` also
carries its own count of 200; `nr16` is typed `nr116`; and `nr19` is absent altogether. So the number
of cages that failed to yield a parseable SMILES is not recoverable from the table — it is one, two
or three depending on how that merged row is read, and this document should not assert a figure the
source does not support. The cost is why this is recorded as a hyperparameter
rather than left to the rule above. In the dense representation the repository used until 2026-12-12,
one subgraph cost `max_n_nodes^2 x n_edge_features` bytes of adjacency plus a dense APD, which at the
cage cap of 440 and the current four edge features is **945 KB** per stored construction step. A cage
contributes one step per bond plus two, so a single cage was most of a gigabyte of HDF5 and a hundred
of them tens of gigabytes. The per-row figures and the basis they are computed from are in
[Sparse graph storage](#sparse-graph-storage); do not quote a dense-era size from anywhere else in
this document without recomputing it, because two earlier sets were wrong — one quoted here until
2026-12-12 (5.1 MB per row) counted the adjacency as float32 when `_dataset_dtype` has always stored
it as int8, and the set that replaced it (1.23 MB at 400 nodes) cannot be reproduced from
`get_tensor_dimensions` at the vocabulary it named.

The real wall was never the cages themselves: it was the corpus they are transferred onto from, where
every molecule paid the largest molecule's padding — a 60-atom macrocycle in a 440-node dataset cost
what a 440-atom cage cost. That is the property sparse storage removed, and the per-row ratio at the
cage cap is **66-fold**; see [Sparse graph storage](#sparse-graph-storage).

This paragraph quoted a 635 GB figure for the 7,939-structure MCD corpus until 2026-12-15. **Both
halves of that are void**: MCD was dropped on 2026-12-14 for want of a licence and is not a corpus
this project may use, and the arithmetic behind the number was the unreproducible dense-row figure
above. The thesis's own measurement of ">60 GB" for 20 cages at 220 nodes never reconciled with our
arithmetic either, and that number should not be reused.

**Generation capped silently at 127 heavy atoms until 2026-12-12, whatever `max_n_nodes` said.**
Both generators counted nodes in an `int8` buffer and incremented it one atom at a time, so the
128th atom wrapped it to -128; every later add action then failed the `f_add_idc[1] >= n_nodes`
validity test and the graph was discarded as invalid, with no error and no warning. PROTAC at 108
sits just under the wrap, which is why it never surfaced. The buffers are `int16` now and
`config.MAX_N_NODES_LIMIT` refuses a `max_n_nodes` above what they hold, so the next person to raise
it gets a crash rather than truncated molecules.

Any other change to a hyperparameter needs a stated reason and the maintainer's approval first.

---

## Repository layout

```
src/graphinvent/      model, training, generation
src/metrics/          evaluation (see Evaluation metrics)
src/oracles/          oracle wrappers, surrogates, and the call-counting cache
config/defaults.yaml  every parameter and its default value
config/slurm.sh.template  the one SLURM template
container/graphinvent.def  the Apptainer image, which is how a cluster job runs
data/datasets/<name>/ source SMILES and provenance, plus one `split_<type>/` subdirectory
                      per split set holding that split's files (see Data splits)
experiments/          one directory per experiment (see below)
tools/                external tools and data this repository depends on
tutorials/            one walkthrough per job type
scripts/              data download, dataset construction, surrogate fitting
submit.py             entry point
visualize.py          render a .smi file to a grid image
cleanup.py            delete job results, preprocessed HDF5 and split files, after a preview
manuscript/           the paper, its figures, and the provenance of every number in it
```

### External tools

Many metrics and oracles depend on software that is not a plain PyPI install: packages distributed
only from GitHub, data files extracted from other projects, and model weights downloaded on first
use. An invisible dependency is one that fails on a cluster at midnight, so they are collected in one
place.

```
tools/
    README.md      the inventory: one entry per tool or data file
    install.sh     clones and downloads everything at its pinned version; idempotent
    data/          small externally sourced data files, committed, provenance in the README
    splitter-cache/   decomposition results, keyed by splitter model; not committed
    .gitignore     clones and downloaded weights are not committed
```

Every entry in `README.md` records what the tool is, which metrics or oracles need it, the source
URL, the exact pinned version or commit, the license, the install command, and whether it is required
or optional. When an optional tool is absent, the README says which metrics record null, so a sparse
`metrics.json` is explicable without reading code. The inventory covers PROTAC-Splitter, RetroTAC,
REINVENT4, Saturn, GuacaMol, the three vendored benchmark classifiers, the Batt-SLM battery assets,
PiNet2 and ESM-2. An entry is a record of a dependency, not
a claim that it is installed: several say "not installed, and no code reaches for it", which is what
makes the inventory readable as the complete list.

Downloaded model weights are pinned to a path under `tools/`, never left to a library's default
cache. A dependency that is used but not recorded in `tools/README.md` is a bug.

### Experiments

Every run lives in an experiment directory. Nothing is written outside one.

```
experiments/<experiment_name>/
    experiment.yaml              settings shared by all jobs here
    instructions.md              what this experiment claims, in what order its jobs run, which
                                 generate job produces its core metrics, and what it looks like
                                 when it has gone wrong
    results/                     cross-job aggregates only, such as aggregate.json over seeds
    jobs/
        <job_name>/
            config.yaml          this job's settings
            run.sbatch           rendered from the one SLURM template
            results/             metrics.json, molecules, oracle logs, report.html, figures
            checkpoints/         model state
            logs/                stdout, stderr, tensorboard
```

`metrics.json` and `report.html` are written by every job type that produces metrics, which is
`generate` in both modes, `goal_directed`, `unconditional` and `conditional`, since model efficiency
is reported for every trained model.

A `preprocess` job writes nothing to its own `results/` but the resolved config and its two figures.
Splits, HDF5, `train.csv` and `preprocessing.yaml` belong to the dataset, under
`data/datasets/<name>/split_<type>/`, because every job in every experiment on that dataset reads the
same split set.

`<experiment_name>` describes the question, not the method: `conditional_logp_zinc`, not `run3`. A
job directory is self-contained and can be copied or deleted on its own. The old `jobs/` and
`output/` directories at the repo root are gone; do not reintroduce them.

### What one experiment is

An experiment is **one trained model, or one optimization campaign, together with everything needed
to evaluate it**. Filters, decomposition and analysis are not experiments; they are the analysis of
one. Baselines are not experiments; they are arms of the experiment they are a baseline for.

| Experiment | What it is |
|---|---|
| `<program>_prior` | unconditional training on the base corpus |
| `<program>_transfer` | transfer onto the task corpus with `resume_from`, **together with** the from-scratch control on the same corpus. Both arms live in one experiment because neither means anything alone: the comparison is the result. Its jobs are `transfer_arm` and `scratch_control`; neither is the prior, which lives in `<program>_prior` |
| `<program>_conditional` | conditional training on the panel with a **one-hot** condition. One experiment, not one per class: all classes are trained in one model and evaluated together |
| `<program>_conditional_esm2` | the same panel conditioned on **ESM-2 embeddings** instead, plus a held-out target the one-hot model structurally cannot address. PROTAC and MG only; battery has no protein |
| `<program>_goal_directed` | optimization toward the program's oracles, holding **one `rl_<target>` job per selected target per seed**, with the virtual screening arm inside it. Virtual screening is its only baseline |
| `protac_selectivity` | the bonus campaign, optimizing a predicted SMARCA2-minus-SMARCA4 margin. Virtual screening is its only baseline. Its claim is methodological and it may not report selectivity; see its `instructions.md` |
| `benchmark_sample_efficiency` | the external-baseline comparison, on five standard tasks rather than on any program's oracles. **The only experiment that carries one**; see [The external baseline](#the-external-baseline) |

**Twenty result experiments, and the shape changed on 2026-12-15** when every prior moved onto
ZINC250k: there are now **three prior experiments rather than five**, and **five transfer
experiments rather than three**. The count is unchanged at twenty and the composition is not.

| | prior | transfer | conditional | conditional_esm2 | goal_directed | selectivity |
|---|---|---|---|---|---|---|
| PROTAC | `prior_medium` | ✔ | ✔ | ✔ | ✔ | ✔ |
| MG | `prior_small` | ✔ | ✔ | ✔ | ✔ | — |
| battery | `prior_small` | ✔ | ✔ | — | ✔ | — |
| surfactant | `prior_small` | ✔ | — | — | ✔ | — |
| cage | `prior_large` | ✔ | — | — | ✔ | — |

So: three priors, five transfers, three conditionals, two `conditional_esm2`, five goal-directed,
one selectivity — nineteen — plus `benchmark_sample_efficiency`, which belongs to no program. Cage has
**no conditional experiment** because 23 cages carry no panel to condition on; battery has none
beyond its dipole; surfactant has none unless the in-house corpus turns out to carry pCMC values for
enough molecules; and there is no battery or cage `conditional_esm2`, because neither has a protein.

**Seventeen of those twenty exist on disk**, and the gap is `cage_goal_directed` plus the two
`conditional_esm2`. Four surrogate directories sit beside them, and they are **not** one per
program: they are `surrogate_{protac,mg}_{optimization,evaluation}`, two apiece for the two programs
whose oracles this repository fits. Battery has none because its oracle is unwritten, cage has none,
and surfactant has none because its pCMC model is supplied rather than fitted here. Five tutorial
experiments and the two external baseline directories that mirror the benchmark complete the
directory. This paragraph said "one per program except surfactant" until 2026-12-14, which
miscounted in both directions.

**Five programs, five starting conventions, each for a stated reason.** This is not an
inconsistency to tidy up; write it down in each `instructions.md`.

**Since 2026-12-15 there is ONE convention, not five**: every downstream model starts from
`<program>_transfer/transfer_arm`, because every program now has a transfer experiment. The five
different conventions this section used to list existed because three programs had no transfer step
to start from; they do now. What still differs per program is *why the transfer matters*, and that
belongs in each `instructions.md`.

| Program | Downstream models start from | What the transfer is for |
|---|---|---|
| PROTAC | `protac_transfer/transfer_arm` | the only route to degrader-sized chemistry: the prior maxes at 38 heavy atoms and the task corpus runs to 141. `protac_goal_directed` additionally runs a scratch-vs-transfer comparison on all three targets, so both checkpoints are built and `scratch_control` stays the control rather than the starting point. Seed 1 is the designated checkpoint; the seed 2 and 3 arms exist for Table 2's interval |
| MG | `mg_transfer/transfer_arm` | ZINC250k is too far from glue chemistry to use directly. Measured: of `tpddb_glue`'s 2,538 Murcko scaffolds, 10 appear in a 25,000-molecule ZINC sample, median maximum ECFP4 Tanimoto 0.287, nothing above 0.6. **The cleanest measured domain shift in the project**, and now the cleanest demonstration of the transfer claim, since PROTAC's merge removed its own |
| battery | `battery_transfer/transfer_arm` | gained a transfer step on 2026-12-15, when Batt-SLM stopped being the prior's corpus. `scratch_control` **is** the published direct-training procedure, so the funnel stays comparable to the paper's |
| surfactant | `surfactant_transfer/transfer_arm` | as battery, and for the same reason |
| cage | `cage_transfer/transfer_arm` | the widest boundary in the project and the one place the transfer claim is load-bearing rather than incremental: a 7.8× size step from a prior that maxes at 38 heavy atoms onto cages whose median is 180. The from-scratch control is expected to fail outright rather than merely do worse — which is the result, not a defect. **The metal-organic corpus is still being built from the public-domain COD**, so the second stage onto `cage_moc` is unreachable |

**Every goal-directed experiment carries exactly one baseline arm, virtual screening.** The
external comparison is not an arm of any program; it is its own experiment, on its own tasks.

### The external baseline

**One experiment compares against REINVENT4 and Saturn, and it is
`benchmark_sample_efficiency`.** Until 2026-12-14 all four goal-directed experiments specified both
external arms, which is eight mirrored arms, each needing its own fairness assertions against a
bespoke in-house surrogate, and not one of them was ever built. It also answered the comparison
question badly: a reader asking whether a graph-based generator keeps up with SMILES-based ones
cannot learn it from a PROTAC pDC50 surrogate whose within-target R² is +0.390, because any gap is
confounded with how well that one surrogate happens to rank. **A comparison on a bespoke oracle
measures the oracle.** So the comparison moved onto tasks the field already uses, and every program
kept virtual screening alone.

**Five tasks, all in the PMO benchmark** of Gao et al. (2022, *NeurIPS Datasets and Benchmarks*,
arXiv:2206.12411), whose protocol the experiment follows: a fixed budget of 10,000 oracle calls and
area under the top-10 mean against calls spent, which is `oracle_budget` and `auc_top10` here. The
prior is ZINC250k, which is what PMO standardizes on, so all three arms start from the same corpus.

| Task | Oracle | Provenance |
|---|---|---|
| `drd2` | Gaussian-kernel SVM, **FCFP6 counts** | Olivecrona et al. (2017), ExCAPE-DB |
| `jnk3` | random forest, **ECFP4 binary** | Li et al. (2018); artifact from Jin et al. (2020) |
| `gsk3b` | random forest, **ECFP4 binary** | the same |
| `sitagliptin_mpo` | GuacaMol, **no trained model** | Brown et al. (2019) |
| `deco_hop` | GuacaMol, **no trained model** | the same |

The three classifiers are the most reused activity oracles in this literature, so a number on them
reads against a decade of published work. The two GuacaMol tasks cover what the classifiers cannot:
`sitagliptin_mpo` is the hardest task in PMO and nothing saturates it, so it still separates methods
at the top; `deco_hop` states its objective as substructure presence and absence, which is a graph
property, and is where a graph-based generator has a structural reason to differ from a SMILES-based
one. Neither needs a model, so both are exactly reproducible with nothing to download. **QED is
deliberately excluded**, with the other saturated tasks: every method reaches about 0.94, which is
the ceiling of the measure rather than a result.

**The featurizations are part of the specification, because getting one wrong yields a job that
runs and whose scores are noise.** DRD2 is `GetMorganFingerprint(mol, 3, useCounts=True,
useFeatures=True)` folded modulo 2048 — radius 3, counts, *feature* invariants — which is why
`use_features` exists in `SklearnOracle` and is used by this one model and no other. JNK3 and GSK3β
are `GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)` — radius 2, binary. Much of the secondary
literature, MARS and CombiMOTS among it, describes those two as ECFP6; the scoring code that loads
the pickles carries the comment `# use ECFP4`. Verified against each source on 2026-12-14, and
RDKit's current `rdFingerprintGenerator` path was checked to reproduce both original foldings
bit-for-bit over 300 ZINC molecules.

**A GuacaMol task enters as one pre-composed oracle, not as several of our score components**, and
`deco_hop` is what forces that. GuacaMol composes it as an **arithmetic** mean of four terms while
`score_type: continuous` multiplies; handing those four terms to our aggregator would compute a
geometric mean and call it Deco Hop, and the two differ most exactly where one term is near zero,
which is every molecule early in a run. The mean is therefore taken upstream and arrives as a single
number in [0, 1]. `sitagliptin_mpo` happens to be a geometric mean and is treated the same way, for
consistency rather than necessity.

**Two external baselines, because they answer different questions.** REINVENT4 asks whether a
graph-based model matches a SMILES-based one at the same task. Saturn
(`github.com/schwallergroup/saturn`, Apache 2.0) asks whether it matches a model built specifically
for **sample efficiency**, which is the sharper comparison for any claim indexed on an oracle
budget — and every budget metric in this document is.

**REINVENT4 is run here; Saturn is quoted.** Decided 2026-12-15 after checking what each has
published, and the two differ:

- **REINVENT4 has no PMO entry.** The leaderboard's "REINVENT" is the older SMILES RNN, which PMO
  ranks 2 of 29 at a sum of AUC top-10 near 14.0. The only REINVENT4 top-10 AUC figures found are
  on another paper's own low-budget protocol, not PMO's. A v4 comparison therefore has to be run,
  and `reinvent4_benchmark` is a real experiment rather than a fallback.
- **Saturn has published PMO numbers, at a budget of 1,000 oracle calls and not 10,000.** Its own
  reproduction config sets `oracle.budget = 1000` for the PMO part and reserves 10,000 for the
  constrained-synthesizability part. Quoting it therefore requires comparing at 1k.

**So `auc_top10_at_1k` is reported alongside `auc_top10`**, integrating the top-10 mean over the
first 1,000 oracle calls. The trajectory already checkpoints there -- `checkpoint_oracle_counts` is
`[1000, 5000]` -- so this is a second integration over data already collected, not a second run.
Quote Saturn against the 1k figure and never against the 10k one.

The carve-out below, decided 2026-12-14, still governs what may be quoted at all. This is the one place where "a baseline scored by other code is not a comparison" does
not apply, and the carve-out is narrow enough to state exactly: it holds only when the oracle
artifact and the protocol are identical and that identity has been verified. It has been. TDC's
oracle module, which is what the PMO leaderboard was computed with, featurizes DRD2 as
`GetMorganFingerprint(mol, 3, useCounts=True, useFeatures=True)` folded modulo 2048 and JNK3 and
GSK3β as `GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)`, each scored by
`predict_proba(...)[:, 1]` — which is what this repository's configs declare, and what its
`SklearnOracle` was verified to reproduce bit-for-bit over 300 ZINC molecules. Same artifact, same
featurization, same budget, same metric.

**What that costs is the rest of the table.** A published number carries only what its paper
reported, so the external arms have `auc_top10` and no diversity, no triage, no quality-filtered
score. Say so rather than leaving a reader to assume those columns were simply omitted.

**And the run count is not free.** Published numbers for the same method move between papers
because the number of independent runs differs — PMO reports REINVENT over 5 runs and Augmented
Memory reports it over 10, and their figures differ. Every quoted number therefore carries its
source and its run count, and where two sources report the same baseline both are given so the
spread is visible.

**There is no external prior arm.** The distribution-matching question — does a graph model match a
SMILES model at unconditional generation — was previously asked of three `reinvent4_<program>_prior`
experiments. It is already answered by `fcd` against the test split, which needs no second model, so
those three are gone rather than consolidated.

**Reward hacking is detected differently here, and more weakly.** A benchmark's task oracle *is* the
objective by definition, so there is no evaluation oracle to disagree with it and
`eval_oracle_top10_mean` is a categorized null; and the ExCAPE-DB subsets the three classifiers were
fitted on are not on disk, so `top100_outside_domain_rate` is one too. That leaves
`top100_scaffold_count`, `top100_internal_diversity` and `quality_filtered_top10_mean`. A method
that wins `auc_top10` while collapsing the scaffold count has not won, and that applies to the
external arms equally.

**The active holdout is deliberately not applied to this experiment**, the only place in this
document where that is correct. ZINC250k carries no annotations but certainly contains molecules
these classifiers would call active; removing them would give this experiment a prior no other
method on the leaderboard has, and the comparison would then measure the corpus rather than the
method. `novelty` and `near_duplicate_rate` against the training splits are what make memorization
visible, and they are reported for all three arms.

**The cage program is the one where the transfer claim is load-bearing rather than incremental.**
PROTAC and MG transfer between corpora of the same chemistry at ratios of 61:1 and 48:1; cage
transfers across a chemistry boundary at 218:1, from metal-free hosts to metal-organic ones. The
honest statement of what the prior can and cannot supply belongs in
`cage_transfer/instructions.md`: MCD contains **no metals at all**, so the prior cannot have learned
a coordination environment, and whatever the transfer arm achieves on dative bonding it learns from
23 examples. A transfer gain here is a claim about cage *topology* — large rings, convergent
binding sites, enclosed volume — carrying over to cages that happen to have metal vertices, not a
claim that the prior knew anything about iron.

**BOTH CAGE CORPORA WERE DROPPED ON 2026-12-14 AND NEITHER NUMBER BELOW IS CURRENT.** The prior
trained on MCD. **Do not add MCD or CSD-derived structures: we have no licence for them.** That also
rules out the 26,860-entry GNN expansion and the 1,839-structure MOC subset, and the 95 MB already
on disk was deleted.
**Both corpora now come from the Crystallography Open Database**, which is public domain;
`scripts/cod-fetch-cages.py` fetches candidates and `scripts/cage-create-dataset.py --source organic`
and `--source moc` convert them. `data/datasets/cage_moc/MINING.md` records the reasoning, the
alternatives considered and the Jelfs Cage Database as a second candidate for the prior.

**What is not yet known, and must be measured before this section can be rewritten:** how many
discrete cages COD actually yields. It is thinner on metal-organics, since many groups deposit
elsewhere, so expect materially fewer than 1,839. Until the fetch and
conversion have run, the cage program has **no corpus of either kind** and no number here should be
quoted.

**The structural problem the old corpus had is likely to survive the change, so it is kept on
record.** Measured on the deduplicated MCD corpus, 2026-12-12: it ran 12 to 356 heavy atoms with a
median of 60 and a 99th percentile of 176, while the 23 cages run 172 to 384 — **only 60 of 5,018,
1.20%, reached the cage corpus's 172-atom minimum**. A model learns from a corpus above all when to
stop, and that prior learned to terminate at about 59 atoms. Nothing about COD makes large
macrocycles more common, so the replacement prior should be measured the same way before it is
trained, and `cage_prior` should report its heavy-atom distribution against the cage corpus's. The
three consequences recorded in 2026-12-12 stand: the failure mode to watch is a model generating
60-atom macrocycles rather than bad cages; restricting the prior to its large tail was not an option
at 60 molecules; and whether the prior is worth training at all is an open question rather than a
premise.

**Three targets per program, not one**, chosen to span data volumes rather than to maximize them,
and the same three carry both the conditional panel and the goal-directed campaigns wherever the
data allows. Measured 2026-10-25 on the TPDdb snapshot of 2026-10-17, as distinct compounds with a
numeric endpoint:

| Program | Targets | pDC50 / Dmax / both | Note |
|---|---|---|---|
| PROTAC | SMARCA2, AR, KRAS | 186/152/126, 187/363/127, 89/71/71 | re-measured 2026-10-26, after label selection began resolving through `data/surrogates/target_symbol_map.tsv` rather than matching the raw string. AR merges `AR`, `AR L702H`, `AR T878A`, `AR L702H and T878A`, `AR-V7` and `Androgen receptor`, which is what this line always claimed and is now true of the code that builds the labels. KRAS merges eight spellings including the G12C/G12D/G12V/G13D mutants and the `KRAS/CRAF`, `KRAS/SOS1` and `KRAS G12C/SOS1` composites, so its conditional class and its label set now mean the same thing and the recorded approximation is gone. SMARCA2 has one spelling and is unchanged. SMARCA4 is reserved for `protac_selectivity` and is not a fourth target |
| MG | GSPT1, VAV1, CK1α | 30/30/18, 49/49/49, 10/29/9 | all three below the ~100-compound floor, and VAV1 and CK1α below 300 molecules for a conditional class. Reported with their denominators, not omitted |

BTK and EGFR are the tempting alternatives on molecule count and fail on pairing: BTK's pDC50 and
Dmax compound sets are **disjoint**, EGFR has two Dmax compounds, and ERα has 2,256 activity records
and no numeric DC50 at all.

### The surfactant program

**Optimization against an in-house pCMC model, and it is the smallest program here.** Two
experiments, `surfactant_transfer` and `surfactant_goal_directed`, and no others. A conditional
experiment needs pCMC values for enough molecules to condition on, which is not assumed.

**It has a transfer experiment rather than a prior, since 2026-12-15.** This paragraph said
`surfactant_prior`, on the reasoning that prior and downstream share one corpus so there is no
transfer claim to make; the corpus stopped being the prior's when every prior moved onto ZINC250k.
The program now resumes from `prior_small`, the shared small prior, and
`surfactant_transfer/jobs/scratch_control` is the job the prior used to be — training directly on
the surfactant corpus, which is the procedure that paragraph described.

**The claim that the absent corpus blocks two other programs rests on a premise that is FALSE, and
the premise was measured on 2026-12-18.** It said the surfactant corpus is the only one whose
`formal_charge` vocabulary carries -1 and +1. **ZINC250k carries both on its own** — 26,264 atoms at
-1 and 76,813 at +1 — so the vocabulary `prior_small` derives without the surfactant corpus is already
`[-1, 0, 1]`, exactly what it would be with it unless that corpus contains a charge outside ±1 or an
element outside `Br, C, Cl, F, I, N, O, P, S`.

**D1 IS NOT BLOCKED, and that is now measured rather than argued.** The in-house corpus arrived on
2026-12-18 — 1,510 molecules curated by the maintainer's collaborator from SurfPro and SurfPro2, built
into `data/datasets/surfactant/` by `scripts/surfactant-create-dataset.py` — and its derived vocabulary
is a **strict subset** of what `prior_small` already derives:

| | without the surfactant corpus | the surfactant corpus alone | what it adds |
|---|---|---|---|
| `atom_types` | `Br C Cl F I N O P S` (9) | `C Cl F N O P S` (7) | **none** |
| `formal_charge` | `-1, 0, 1` | `-1, 0, 1` | **none** |
| `imp_H` | `0, 1, 2, 3` | `0, 1, 2, 3` | **none** |

So `extra_dataset` scanning it widens nothing, a prior built without it would load into
`surfactant_transfer` anyway, and the 72-hour `prior_small/jobs/prior_zinc` can be built whenever its
preprocess job has run. The risk this paragraph described — a derived vocabulary too narrow to load,
costing the 72 hours twice — was real in shape and is void in fact.

**What the corpus does cost is the cap.** 27 of its 1,510 molecules, 1.8%, exceed `prior_small`'s
`max_n_nodes` of 75, and the largest is 319 heavy atoms against a median of 33. Those are excluded at
splitting time and counted in `preprocessing.yaml`, exactly as the four over-cap degraders are. The
corpus's own 99th percentile is 82.

**pCMC is the negative base-10 logarithm of the critical micelle concentration in mol/L**, so a
higher pCMC is a lower CMC and a more surface-active molecule; the objective maximizes it. The model
is supplied rather than fitted here, which makes it the only program oracle this repository neither
trains nor vendors, and three things about it are checked when it arrives rather than assumed: the
oracle `type`, the fingerprint parameters if it is an sklearn fit — **nothing in a pickle records
them, so a mismatch is uniformly poor predictions rather than an error** — and whether it beats a
mean-prediction baseline on held-out data, since a fit that does not is reported as a failed fit
rather than used as a reward.

**The transform is deliberately unset and the campaign refuses to start without it.** pCMC is an
unbounded regression output and every score component reaching the composite must be a desirability
in [0, 1]; its bounds come from the model's own label range, not from a textbook. That refusal is the
specified behavior, not a gap.

**Surfactants are salts, and that is the one place this program's data path differs from every
other.** Sodium dodecyl sulfate is `CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]`; what adsorbs at the interface
is the dodecyl sulfate anion. `scripts/surfactant-create-dataset.py` strips the spectator ion
against an explicit list and **keeps the charge** — a sulfate head group stays `[O-]` and is not
neutralized to the acid, which is a different molecule — and **does not enforce charge neutrality**,
unlike the battery builder, because enforcing it would drop the anionic and cationic families
outright and keep only the nonionics. A record pairing the amphiphile with something not on the
counterion list is rejected rather than guessed at, so a genuine mixture is never silently reduced to
one component. `formal_charge` is derived from the corpus, so a corpus of charged head groups yields
a vocabulary containing -1 and +1.

**The predictable reward hack is chain length.** pCMC rises with it, so the cheapest way to score
well is an ever-longer alkyl chain — a real surfactant property and not a real surfactant, since a
C40 chain is a wax with no CMC worth predicting, and any model fitted on ordinary surfactants will
extrapolate into that region confidently. `property_window`'s molecular-weight and logP **ceilings**
are the named detector for it, which is why a non-binding ceiling would be worse than useless here.
It matters more than usual because the two ordinary detectors are both unavailable: there is no
second pCMC model to rescore with, and the table the first was fitted on is not on disk, so
`eval_oracle_top10_mean` and `top100_outside_domain_rate` are categorized nulls. **The training table
is the one of the two worth asking for**, since it costs nothing to export and restores the domain
check.

**The virtual screening baseline is not a job type.** `scripts/screen-library.py` takes a
goal-directed job directory and a library, draws uniformly at random, scores through the same
`CachedOracle` the RL job uses, and writes `results/screening_<library>.json`; that job's
`screening_baseline_results` key points at the file and the metrics layer computes the `vs_*` keys
from it. Screening is a random draw plus surrogate calls at milliseconds each, so it needs no SLURM
allocation. It runs for every optimization experiment and for no other job type, since there is
nothing to spend a budget against outside an optimization campaign.

**Two further experiments run the external baselines**, named `reinvent4_benchmark` and
`saturn_benchmark`. They mirror `benchmark_sample_efficiency` task for task and exist nowhere else;
see [The external baseline](#the-external-baseline) for why the comparison is one experiment on
standard tasks rather than eight arms on bespoke oracles. Neither is part of this codebase: each
lives at its pinned commit under `tools/`, is launched by that directory's `submit_*.py` with its own
config structure, and is never reachable from `submit.py` or from a `job_type`. Each has an
`instructions.md` naming the GraphINVENT2 jobs it mirrors, and its `config.yaml` records the
fairness conditions in machine-readable form: the mirrored job, the prior's split directory, the
oracle block, the oracle-call budget, the sample size and the seeds. The launcher asserts each
against the mirrored job's `results/config.resolved.yaml` and refuses to run on a mismatch, so the
fairness conditions are a check rather than a paragraph. **These two directories are needed only if
the published-numbers route above fails** — if a baseline turns out to have no comparable published
figure at the right budget, it is run here and scored by this repository's own metric functions.

There is no external transfer arm, because comparing two different fine-tuning mechanisms measures
the other tool's implementation rather than anything about GraphINVENT2, and the transfer claim
already has its control in the from-scratch arm. There is no external conditional arm; the
conditional claim is falsified by `baseline_posthoc_`, not by another model. And there is no
external prior arm: distribution matching is already reported as `fcd` against the test split, which
needs no second model.

### The prior structure

**Node-equivariant readout, on-the-fly padding & sequential priors (implemented 2026-12-24).**
`ActionProbReadout` no longer flattens per-atom scores across `max_n_nodes`. Tier 1 maps each node's
hidden state to `mlp1_hidden_dim` (SELU), and tier 2 scores `[tier1_v, graph_emb]` per node with
weights shared across all node positions, masking padded slots with `-big_negative` (leaving slot 0
unmasked on empty graphs). Consequently, no model parameter depends on `max_n_nodes`, `max_n_nodes`
is removed from `SHAPE_KEYS` (it remains in `FEATURE_KEYS` and `Workflow.SPLIT_IDENTITY_KEYS`), and
a checkpoint trained at one `max_n_nodes` transfers directly to any larger `max_n_nodes` whenever
the atom/bond feature vocabularies match. In addition, `HDFDataset` supports on-the-fly upward
zero-padding (`target_max_n_nodes >= source_max_n_nodes`), remapping sparse `action_probs` indices
at mini-batch densification time. **ZINC250k is therefore preprocessed ONCE** (`data/datasets/zinc250k/`,
`max_n_nodes: 75`, scanning the unified organic vocabulary across all five programs), and the three
priors train **sequentially** via `job_type: transfer`: `prior_small` (cap 75, 40 epochs) →
`prior_medium` (cap 150, 10 epochs) → `prior_large` (cap 440, 10 epochs).

| prior | experiment | `dataset_dir` | cap | resumes from | serves | transfers onto |
|---|---|---|---|---|---|---|
| small | `prior_small` | `zinc250k` | 75 | — (from scratch) | glue, battery, surfactant, the benchmark | `tpddb_glue`; the surfactant corpus; Batt-SLM |
| medium | `prior_medium` | `zinc250k` | 150 | `prior_small` | PROTAC | `tpddb_protac_combined` |
| large | `prior_large` | `zinc250k` | 440 | `prior_medium` | large-molecule / coordination cage | `cage_organic`, then `cage_moc` |

**`extra_dataset` is a list**, and `prior_small` is why: a prior and its task corpus must share one
feature vocabulary or the checkpoint cannot load into the task model, and `prior_small` has three task
corpora. The surfactant corpus was described here as what makes it load-bearing, on the grounds that
it is the only corpus carrying -1 and +1 formal charges; **that is false and was measured false on
2026-12-18** — ZINC250k carries both, so the derived vocabulary is `[-1, 0, 1]` with or without it.
`extra_dataset` is still load-bearing for the reason above, that a prior and its task corpora must
share one derived vocabulary, and the glue and Batt-SLM entries still do work: Batt-SLM contributes no
element ZINC250k lacks but the scan is what establishes that rather than assumes it. The cost is
that every program pays for the union: the action tensor is wider for each task model than its own
corpus needs, most starkly for battery.

**`benchmark_sample_efficiency` shares `prior_small`'s checkpoint**, at `max_n_nodes` 75 under a
scaffold split, so a dedicated benchmark prior would be a byte-for-byte duplicate of a 128-hour run.
That stays fair precisely because the small prior trains on ZINC250k alone — which is what PMO
standardizes on — and Batt-SLM and the surfactants enter only at transfer.

**The transfer-learning shape is now universal: every program has a `<program>_transfer` experiment**,
with `transfer_arm` and `scratch_control`, and both arms are always run because the comparison is the
claim. This section said the shape was "PROTAC's and MG's, not a universal" until 2026-12-15 and that
battery had no transfer experiment; both became false when the corpora stopped being the priors'.

| program | base : task | note |
|---|---|---|
| PROTAC | 249,455 : 1,326,499 | **inverted** — the task corpus is larger than the prior's |
| MG | 249,455 : 5,495 | the cleanest measured domain shift in the project |
| battery | 249,455 : 115,714 | `scratch_control` **is** the published procedure |
| surfactant | 249,455 : pending | as battery |
| cage | 249,455 : 6,018 | a 7.8× size boundary; the program most at risk |

**For battery and surfactant the `scratch_control` is literally the job the prior used to be.** The
source work for battery trains directly on Batt-SLM with no transfer stage anywhere in it, so
reaching it by transfer from ZINC250k is a different procedure from the published one. Preserving the
direct-training run as the control is what keeps that program's funnel comparable to the paper's: the
funnel is reported from the arm that reproduces the publication, with the transfer arm beside it.

**PROTAC does ONE transfer, onto a COMBINED corpus.** Settled 2026-12-15. The task corpus
`tpddb_protac_combined` holds the 23,280 curated real degraders *and* the ~1.3M enumerated
recombinations, merged and deduplicated on canonical SMILES; the rejected alternative was a second
intermediate stage, ZINC250k → library → real, which costs a third training run. Three consequences
are recorded rather than argued away. **This program no longer measures a synthetic-to-real domain
shift**, because the model is never moved off the synthetic domain, so MG's pair becomes the cleaner
demonstration of the transfer claim. **The active holdout now applies to this corpus** and did not
before: the synthetic library carries no target annotations and so needed no filtering as a prior
corpus, while the combined corpus contains the annotated real degraders. And the `warhead_scaffold`
decomposition cost — tens of hours over 1.3M molecules, cached under `tools/splitter-cache/` — moved
from `protac_prior` to `protac_transfer` with the library.

One honesty requirement survives the merge. The synthetic rows are built by recombining the parts of
492 decomposed TPDdb degraders, and all 492 of those parents are in the same corpus now, where they
are 2.1% of the real subset. So the corpus shares chemistry with itself at the fragment level by
construction, and `protac_transfer/instructions.md` says so.

**Every optimization campaign is run from three seeds as three separate training jobs**, not one
job sampled three times. A seed controls the optimization trajectory itself, so whether the three
converge on the same chemistry is a result rather than noise to average away, and the per-seed
agreement is reported alongside the aggregate. That makes `protac_goal_directed` three targets times
two arms times three seeds, `mg_goal_directed` three times three, and `protac_selectivity` and
`battery_goal_directed` three each.

**Every experiment ends with a sampling job of 10,000 molecules over three seeds**, from the final
checkpoint or the best agent, and that sample is what the reported metrics are computed on. No
experiment reports metrics from a training job, from a trajectory, or from a smaller sample. Each
`instructions.md` names the sampling job that produces its numbers.

**`battery_goal_directed` is the one exception, at 60,000 molecules per seed.** Its deliverable is
the set of molecules surviving a posterior verification funnel whose published attrition runs from
180,000 generated to 30 survivors, a rate near 0.02%. At 10,000 per seed the expected yield is about
two molecules, so the uniform sample size would produce an empty result rather than a small one.
Both the survivor count and the survival rate with its denominator are reported, and the rate is the
comparable quantity.

---

## Job types

Six job types. These names are the only accepted values; there are no aliases.

A job type is a distinct top-level entry point in `main.py`. `transfer` was promoted to a 6th job
type on 2026-12-24 so transfer configs are unmistakable in `metrics.json` and `check-experiments.py`
while still sharing one supervised `Workflow.training_phase()` loop with `unconditional` and
`conditional`.

| job_type | Purpose | Needs | Produces |
|---|---|---|---|
| `preprocess` | Turn a SMILES or SDF file into training-ready HDF5 and create the data splits | SMILES, TSV, or SDF file | HDF5 per split (nodes, edges, action probabilities; `condition_vector` if property columns are present), the three split files, `preprocessing.yaml` |
| `unconditional` | Train a generative model from scratch on a dataset (refuses `resume_from`) | preprocessed HDF5 | checkpoint, training curves |
| `transfer` | Fine-tune a pretrained checkpoint on a new dataset or larger `max_n_nodes` (requires `resume_from`) | preprocessed HDF5, `resume_from` checkpoint | checkpoint, training curves, `epochs_to_match` (when `control_job_dir` is set) |
| `conditional` | Train a model that conditions generation on property values or a categorical label (supports optional `resume_from` warm-start) | preprocessed HDF5 containing `condition_vector` | checkpoint, training curves |
| `goal_directed` | Optimize a trained model toward an oracle with policy-gradient RL | checkpoint, oracle name | checkpoint, oracle call log, score trajectory |
| `generate` | Sample molecules from a checkpoint and evaluate them, or score held-out likelihood (`sample_mode: evaluate`) | checkpoint | `molecules.smi`, `metrics.json`, `report.html` |

Notes that are easy to get wrong:

- **`unconditional` refuses `resume_from`; `transfer` requires `resume_from`.** Both share one
  supervised training loop (`Workflow.training_phase()`).
- **`conditional` requires** `condition_dim > 0` and a `condition_vector` dataset in the HDF5, and
  still accepts an optional `resume_from` checkpoint to warm-start from an unconditional prior.
- **`generate` has two modes.** `sample_mode: generate` writes molecules and computes the metrics
  below. `sample_mode: evaluate` computes NLL and UC-JSD.
- **Training jobs do not compute the core metric table.** A training job has no sample of its own and
  generating one doubles the cost of training, so it reports model efficiency, its training curves,
  and (for `transfer` with `control_job_dir`) `epochs_to_match`. Each experiment's `instructions.md`
  names the `generate` job that produces its core metrics.

---

## Data splits

The splits are the most consequential thing `preprocess` does. Every number this project reports
depends on them, so they are defined once per dataset and never redefined afterward.

| Split | Used for | Never used for |
|---|---|---|
| **train** | Fitting model parameters. The reference set for novelty. | Anything reported as a result |
| **validation** | Model selection only: choosing the best checkpoint and early stopping, in `unconditional`, `conditional` and `goal_directed` training alike | Any evaluation metric |
| **test** | Held out until final evaluation. The reference set for all distribution-matching metrics, for NLL, and for sampling condition values in conditional evaluation | Training, early stopping, or any choice made during development |

A model selected on the test set has no held-out set left, so the number it reports is not an estimate
of anything. Keep the test split closed until the model is fixed.

**Splitting happens at the molecule level, before subgraph decomposition.** Preprocessing decomposes
each molecule into many subgraphs, so a split applied afterward would scatter subgraphs of the same
molecule across train, validation and test, and every reported number would be leakage. Split the
SMILES file first, then decompose each split separately.

**Four strategies, and the choice is recorded rather than assumed.** `preprocessing.yaml` records the
strategy, the seed, the fractions and the resulting counts.

| `split_type` | What it groups by |
|---|---|
| `scaffold` | Bemis-Murcko scaffold of the whole molecule. The default, because a random split of a molecular dataset puts close analogues on both sides and overstates generalization |
| `warhead_scaffold` | Bemis-Murcko scaffold of the target-binding component, for bifunctional molecules |
| `random` | Nothing. Use only when comparing against published numbers that used it, and say so |
| `custom` | A hook with no implementation; selecting it raises |

Groups are assigned largest first, with equal-sized groups shuffled under the seed rather than sorted
by scaffold string. Alphabetical tie-breaking looks harmless and is not: for a bifunctional corpus
most scaffolds are singletons, and every CRBN degrader's Murcko scaffold shares the same
glutarimide-phthalimide prefix, so they formed one contiguous alphabetical block that landed entirely
in the tail. Measured on the 21,429-molecule TPD-DB set, that put 64.5% CRBN in train against 99.6%
and 99.4% in validation and test, which made `fcd`, `nll_test` and checkpoint selection measurements
against one E3 chemistry.

**Bifunctional molecules need `warhead_scaffold`.** A Bemis-Murcko scaffold of a PROTAC contains every
ring system in the molecule and so is nearly unique per compound: measured on 476 decomposed TPD-DB
degraders, 95.4% have a scaffold of their own, against 51.5% for their warheads. A whole-molecule
scaffold split therefore degenerates into a random one and leaks analogues. On that same sample it
left 44.7% of test molecules sharing a warhead scaffold with training, against 0% under
`warhead_scaffold`. The strategy decomposes with PROTAC-Splitter at about 2 s per molecule, cached
under `tools/splitter-cache/`, and a molecule that yields no warhead scaffold forms its own group and
is counted, so the no-shared-warhead guarantee is stated over the molecules that yielded one.

**Splits are fixed per split set and reused.** A split set is identified by `split_type`, `seed`,
`train_frac` and `valid_frac`, and lives in `data/datasets/<name>/split_<type>/`. Every job in an
experiment, and every experiment on the same dataset, reads the same one; `split_type` is declared in
`experiment.yaml` and inherited by every job, exactly as `dataset_dir` is. Two models evaluated on
different test sets are not comparable, so a preprocess job pointed at an existing split directory
whose recorded `seed`, `train_frac` or `valid_frac` differ from the current config **raises**, naming
the key, both values, and the instruction to use a new `dataset_dir`. Re-running with identical split
parameters is the only case that proceeds. There is no force-resplit flag and no `restart` key: a
mismatch is never what anyone wanted, and the old behavior — move the previous splits into
`_previous_run_<timestamp>/` and write new ones — meant a model trained on one split was evaluated
against another's test set with nothing failing.

**Conditional jobs** draw condition values at generation time from the test split's distribution, not
the training split's. **Goal-directed jobs** train the prior on train; screening libraries for the
virtual screening baseline are declared per experiment and are none of these three splits.

### The active holdout

**Known actives against a program's selected targets are removed from every training set built from
labeled data.** Rediscovering a molecule the model was trained on is not a rediscovery, and the
goal-directed claim is that optimization finds high-scoring chemistry rather than that it reproduces
its training set. The rule, in the order it is applied:

1. **Hold out by activity annotation, not by target annotation.** A compound is an active if it
   carries a numeric endpoint above the program's threshold for one of the selected targets. Holding
   out everything merely *annotated* against those targets would remove the thousands of
   target-annotated molecules that carry no measurement, which is exactly what the conditional panel
   is built from — the conditional model would then have no positives for the classes it conditions
   on.
2. **Apply it where the labeled corpus is used**, which is the conditional training set, the
   checkpoint each RL campaign starts from, and PROTAC's transfer arm. The synthetic PROTAC library
   needs no filtering because it carries no target annotations at all, and neither does ZINC250k.
3. **Where one model's corpus contains a later experiment's test split, that corpus is whatever
   remains after every downstream holdout is removed.** This bites only battery, where the conditional
   labels come from Batt-P30K, a **subset** of Batt-SLM: measured 2026-10-25, 29,513 of 29,519
   Batt-P30K molecules are in Batt-SLM. So the conditional split set is built first and its test
   molecules are subtracted, along with the non-fluorinated low-permittivity rediscovery set. Without
   that subtraction the conditional model resumes from a checkpoint trained on its own test split and
   every conditional number is contaminated. PROTAC and MG need none of this: nothing upstream of them
   shares molecules with their downstream data.

   **This rule named the PRIOR until 2026-12-18 and the stage moved on 2026-12-15.** Every prior now
   trains on ZINC250k, so Batt-SLM is a *task* corpus rather than a prior's, and the model it
   contaminates is `battery_transfer/jobs/transfer_arm` — which `battery_conditional` resumes from, so
   the contamination is unchanged and only its location is. `scripts/battslm-create-dataset.py`
   enforces the rule by **refusing to build without `--subtract` or `--no-subtract`**, which is why
   the corpus cannot be built at corpus-build time at all: the test split it subtracts does not exist
   until a preprocess job has run. `RUN.md` B2 carries the order and the invocation.

The holdout set is kept and reported as a rediscovery target, scored by structural match rather than
by oracle score, since the oracles are fitted on all available data and have seen it.

---

## Configuration

Three layers, merged key by key, later wins:

1. `config/defaults.yaml` — every parameter, with its default and a one-line comment
2. `experiments/<exp>/experiment.yaml` — the dataset and paths shared across the experiment's jobs
3. `experiments/<exp>/jobs/<job>/config.yaml` — this job's settings

A key left unset is inherited; omitting a key *is* inheriting it, and there is no flag to turn that
on or off. Nested blocks merge key by key as well, so setting one key under `slurm:` must not discard
the rest of it. The merged configuration is written to the job's `results/config.resolved.yaml`, so
every run records exactly what it ran with. Config files are YAML, not JSON, so parameters can carry
comments; a comment that contradicts the code is a bug.

**Architecture keys come from the checkpoint.** When `resume_from` or `pretrained_model_path` is set,
all architecture keys (GGNN sizes, `condition_dim`, `condition_embedding_dim`, `condition_type`,
`conditioning`) are read from the checkpoint and cannot be overridden. A config that sets one to a
conflicting value is an error, not a silent override, because loading a model with the wrong
architecture either crashes confusingly or produces a silently wrong model.

**Reinforcement learning has its own schedule keys:** `rl_steps`, `rl_batch_size`,
`rl_best_agent_every` and `rl_eval_every`. A learning step is not an epoch, the two paths want
different values, and sharing the keys meant a change to the supervised defaults silently changed
every optimization run. A `goal_directed` config that sets `epochs` or `sample_every` is rejected
with an error naming the key it should have used. Defaults from Atance et al.: `rl_steps: 200`,
`rl_best_agent_every: 5`, `rl_eval_every: 5`, with `rl_batch_size` set per experiment.

**Three values are set per experiment and never inherited**, because a number nobody chose is worse
than no number: `success_threshold` with a `success_definition` string saying in words what was
counted, and `property_window` giving the bounds for `property_window_rate`. A global default for
these is meaningful for QED on the unit interval and meaningless for a geometric mean containing
binary filters, where a single failed component zeroes the product.

**A corpus is read as SMILES or as a connection table, and for metal-organic molecules the second
is mandatory.** `smiles_file` names a SMILES or TSV corpus, `sdf_file` an SDF one, exactly one may
be set, and the split files are written in whichever format the corpus was read in — so a split
directory holds `train.smi` or `train.sdf` and `config.split_file` discovers which.

SDF is a chemical requirement, not a preference. A dative metal-ligand bond is **directional**, SMILES has no standard
syntax for one, RDKit's `->` extension is read by nothing else, and `MolToSmiles` on a metal complex
drops or re-interprets the coordination without failing. Serializing a cage through SMILES is
precisely the step that reduced Ahmad (2024)'s 23 cages to disconnected ligands beside isolated
metal atoms, so the cage corpora are connection tables from the crystal structure to the HDF5 and
are never strings.

### The edge vocabulary

**Four edge features, the same four for every program: SINGLE, DOUBLE, TRIPLE, DATIVE.** Settled
2026-12-15. `use_aromatic_bonds` is **false** by default and `use_dative_bonds` is **true**, which is
the reverse of both defaults before that date, and the two together keep `n_edge_features` at 4.

**`use_chirality` is TRUE since 2026-12-18**, and was false before. The corpora always carried
stereochemistry — every builder canonicalizes with `MolToSmiles`, which writes isomeric SMILES — while
`n_chirality` was 0, so the node feature vector had no chirality block and `MolecularGraph` discarded all
of it at graph construction with nothing warning. Measured by the committed
`scripts/check-stereochemistry.py`: **63.1% of ZINC250k molecules carry a defined stereocenter or
double-bond geometry**, 222,217 centers in all, and every prior trains on that corpus.

Two things changed together, which is why it is a `SHAPE_KEY`. The model can represent stereochemistry, so
a generated molecule is no longer flat and is no longer a different compound from the one it was asked for.
And **stereoisomers stopped being the same training example twice**: deduplication is on the isomeric
SMILES, correctly, because two enantiomers are two compounds and neither should be deleted — but they
decoded to one graph, so 0.66% of ZINC250k rows and **7.04% of `tpddb_protac` rows** were a duplicate the
model saw twice. **The cost is that every HDF5 and every checkpoint built before this is unreadable after
it**; `SPLIT_IDENTITY_KEYS` catches a stale split set and `SHAPE_KEYS` a stale checkpoint, so the failure
is loud, but there is no migration path and every preprocess job must be re-run.

What this did **not** affect is the splits, measured so it is not re-litigated: `DataProcessor` computes
Bemis-Murcko scaffolds with `includeChirality=False`, so every stereoisomer of a molecule lands in one
scaffold group and therefore one split — checked over all 1,223 collapsing groups of `tpddb_protac`, none
of which straddles. An identical graph could not appear in both train and test even before this change.

The reason dative is on for programs that contain no metals is that **`use_dative_bonds` is a
`SHAPE_KEY`**: it sets `n_edge_features` and therefore the width of every stored tensor, so a prior
trained without it can never be fine-tuned onto a corpus that needs it. Under the old defaults a cage
checkpoint had five features and every other program's had four, which made one shared ZINC250k prior
per size regime — see [The prior structure](#the-prior-structure) — impossible to build. An organic
corpus simply never populates the channel.

Aromatic bonds are off, so **preprocessing kekulizes every molecule** and a ring is stored as its
alternating Kekulé form. That happens in `PreprocessingGraph.__init__`, moved there from
`DataProcessor.get_graph` on 2026-12-15 because that was only one of the routes into the class: any
other caller skipped the step and then hit `mol_to_graph`'s `KeyError` on an AROMATIC bond, reported
as a missing edge feature rather than as a skipped kekulization. A molecule RDKit cannot kekulize now
raises naming the molecule rather than an atom index.

**The guard that required `use_aromatic_bonds` whenever `use_dative_bonds` was set is deleted.** Its
stated reason was that kekulizing a metal complex fails on the aromatic rings bound to its metals —
the ring is aromatic and the metal is not part of it — and that did not reproduce: every realistic
cage coordination motif tested by hand kekulized under RDKit 2026.09.1, metal-bound aromatic rings
among them. **Every organic corpus kekulizes with zero failures, measured on Arrhenius 2026-12-18** by the
committed `scripts/check-kekulization.py` over 1,760,582 molecules in eight corpora: ZINC250k
249,455/249,455, `tpddb_protac_combined` 1,326,499/1,326,499, `tpddb_protac` 23,280/23,280, `tpddb_glue`
5,495/5,495, the two conditional panels at 8,358 and 2,262, `battslm` 115,714/115,714 and `battp30k`
29,519/29,519. **This retires the residual risk this decision carried**: the guard requiring
`use_aromatic_bonds` whenever `use_dative_bonds` was set was deleted on the strength of hand-tested
coordination motifs, with the degrader corpora unmeasured, and they are measured now. The 12-16 run had
ZINC250k and a then-5,523-molecule `tpddb_glue` only, the ZINC figure having been a 1500-molecule sample
before that.

**`cage_organic` and `cage_moc` remain UNMEASURED and are now the whole of the residual risk.** The 12-18 job
reached `cage_organic` — `CORPORA` lists the cages after every organic corpus, which is why a timeout inside
one still answers for all of them — and was killed by its thirty-minute wall without finishing 6,018
stereochemistry-bearing 180-heavy-atom structures. That cost is RDKit's parse rather than the kekulization,
`preprocess` pays it on the same corpus, and nothing has ever measured it. `RUN.md` B4 kekulizes each corpus
as a pre-flight so a failure costs minutes rather than hours.

Three consequences. The direction of a dative bond is **not** in the stored graph, because the edge
tensor is symmetric by construction, so `graph_to_mol` restores it by pointing the bond at the metal;
in preprocessing an undecidable bond raises, because a curated corpus containing one is a corpus
error, while in generation it **counts the molecule invalid** rather than repairing it into a single
bond, which the validity definition forbids. Every program's model can therefore emit a dative bond
and on an organic corpus every such bond is invalid, so a small non-zero validity cost is expected for
the four organic programs — and a *systematic* rate would mean the channel is being learned as a
generic bond, which matters before the cage program depends on it meaning coordination. And
an SDF corpus cannot be conditional: the condition vector is built from the property columns of a
tab-separated SMILES file and there is no SDF convention for it here, so `condition_dim > 0` with
`sdf_file` raises.

**Generated molecules are still written as SMILES, and for a metal complex those are RDKit's
dialect.** `MolToSmiles` writes a dative bond with its `->` / `<-` extension, and that round-trips
through `MolFromSmiles` with every bond and the connectivity intact, so `validity` and the rest of
the funnel measure the right thing — verified 2026-12-12. No other toolkit reads it. A `molecules.smi`
from a cage run is therefore readable by this repository and by RDKit and by nothing else — check
that before handing one to a collaborator.

An SDF corpus is held in memory as molecules while a SMILES corpus is streamed as strings. That
asymmetry is deliberate and not an oversight: a SMILES corpus here reaches 1,326,499 molecules,
while an SDF corpus is derived from crystal structures and is bounded by how many exist — 7,395 for
MCD and 23 for the cages.

### Behavior-selecting keys

A key whose value selects a behavior validates that value against the behaviors the code implements,
and raises naming both the key and the implemented set. This is where "fail loudly" is either true or
decorative: a value that falls through to a default costs an afternoon at best, and at worst produces
results that look right and are not. The keys are `job_type`, `split_type`, `sample_mode`, `device`,
`score_type`, `score_components`, `decoding_route`, `condition_type`, `conditioning.source`, and each
oracle's `type`. `score_type` defaults to `continuous` in `config/defaults.yaml` (continuous scoring
functions are preferred over binary/categorical wherever possible). `use_dative_bonds` and
`use_aromatic_bonds` are not in that list because they are booleans with no unimplemented value, but
they do change `n_edge_features` and so every stored tensor's width, which is why both are in
`SHAPE_KEYS` and are read from the checkpoint rather than the config when one is loaded.
`max_n_nodes` is no longer in `SHAPE_KEYS` because the node-equivariant `ActionProbReadout` has
position-independent parameter shapes.

Two of these need more than a value check, because the value is consistent and the *correspondence*
is not. `conditioning.properties` must name the property columns of the SMILES file in the file's
order: the condition vector is built positionally from those columns while generation labels each
slot from the config, so a transposed declaration conditions on one property and reports it as
another, and both orderings write a byte-identical HDF5. And property columns present in the file
while `conditioning` is unset are an error, not a silent drop to an unconditional dataset.

---

## Evaluation metrics

Every metric has exactly one implementation and it lives in `src/metrics/`. Do not compute a metric
inline anywhere else. A sample from an external model is scored by the same functions:
`evaluate_external_sample`, **which is specified and not implemented and is needed only if an
external baseline has to be run rather than quoted**, takes a `.smi` path and computes the core
table, FCD, the triage stack and
the component metrics exactly as `evaluate_generation` does. It differs in one respect and it is the
one that matters: novelty's reference corpora cannot be discovered by walking a checkpoint lineage,
because there is no checkpoint, so they are passed explicitly and **asserted equal** to those of the
arm being compared against — a novelty comparison against a different reference set is not a
comparison. `nll_*`, `uc_jsd` and `delta_nll` are properties of a model this code cannot evaluate, so
they record `not_applicable_to_job_type` nulls. `Analyzer` owns the model forward pass that produces the likelihood tensors,
because only it holds the model and the loaders, but the arithmetic that turns them into `nll_*` and
`uc_jsd` is in `src/metrics/_likelihood.py` with every other metric.

### The metrics.json envelope

```
{
  "schema_version": 1,
  "run":         { job_name, job_type, dataset, seed, device, timestamp },
  "metrics":     { flat, keys exactly as tabulated below },
  "unavailable": { "<key>": { "category": ..., "reason": ... } }
}
```

The `metrics` block is flat, so runs compare without a translation layer. Every key whose value is
null has an entry in `unavailable` carrying a human-readable reason and a category from exactly this
set: `optional_tool_missing`, `insufficient_sample`, `not_applicable_to_job_type`,
`not_implemented`, `not_configured` and `undefined_for_this_run`. The last two were in
`src/metrics/_json.py` and not here until 2026-10-29, both in active use:
`undefined_for_this_run` is the fallback for a computation that ran and returned nothing,
which used to be labeled `not_implemented` and so reported well-tested metrics as unwritten.
A null that carries its reason is worth more than a flat dictionary, because a reader cannot
otherwise tell "undefined for this run" from "the computation returned nothing". One reader is used
by the HTML report, the cross-seed aggregator and any plotting.

### Reporting conventions

- Sample **N = 10,000** molecules and run **3 seeds**; report mean and standard deviation. What a seed
  controls differs by job: in a `generate` job it controls sampling from a fixed checkpoint, so one
  job runs the seed list and reports the spread across them; in a `goal_directed` job it controls the
  optimization run itself, so each seed is its own job and the aggregate is written to
  `experiments/<exp>/results/aggregate.json`. Nothing reported comes from a single seed, and nothing
  is aggregated by hand in a notebook.
- **Key names are exactly as tabulated below.** No reference-set suffixes: the reference set for each
  metric is fixed by its definition here, and the definition is the documentation. Four additions are
  allowed: a `baseline_lookup_` or `baseline_posthoc_` prefix for a conditional metric's baseline; a
  `_<class>` suffix for the per-class breakdown of a categorical conditional metric; the funnel counts
  `n_sampled`, `n_valid`, `n_unique_valid` and `n_unique_valid_novel`; and a **supporting field**
  named `<metric>_<field>` recording a denominator, a threshold or a parameter its metric was
  computed with. A number whose meaning depends on how many molecules reached it, or on a threshold,
  is not interpretable without them, and a reader who has to open the code to find the denominator
  will not. The supporting fields are `fcd_n_generated` and `fcd_n_reference`,
  `validity_n_generated_raw`, `property_window_rate_bounds`, `success_threshold`,
  `novelty_reference_corpora` and `novelty_n_reference_molecules`,
  `reinvent4_commit`, `reinvent4_mirrored_job`, `saturn_commit` and `saturn_mirrored_job`,
  `benchmark_task` and `benchmark_oracle_provenance`,
  `success_definition`, `condition_dropout`, `triage_stages`, `triage_pass_rate`,
  `triage_n_entered`, `triage_sa_max`, `triage_retrotac_min`, `<stage>_pass_rate` and
  `<stage>_n_reached` for each triage stage,
  `n_scaffolds`, `n_split_successfully`, `n_warheads_usable`,
  `split_status_counts`, `top100_n_split`, `top100_split_success_rate`, `screening_library`, `screening_library_size`,
  `sa_score_n_unscored`, `e3_similarity_floor`,
  `e3_max_similarities`, `e3_n_tested`, `e3_n_cores`, `ecfp4_radius`, `warhead_representation`,
  `warhead_fingerprint_radius`, `warhead_fingerprint_bits`, `knn_reference_pool_size`,
  `class_match_threshold`, `class_panel`, `n_unique_valid_<class>`, `delta_nll_n_molecules`,
  `delta_nll_n_alternatives_excluded`, the splitter model and version beside every component metric,
  and the subsample size and seed wherever a metric is subsampled (`component_sample_size` and
  `component_sample_seed` for the component metrics). A supporting field is not a metric and
  nothing is ranked on one.
- **Metrics come from the sample that matches their meaning.** For a goal-directed job, budget and
  top-100 metrics are computed over the optimization trajectory, because that is what spending oracle
  calls means; generation-quality metrics are computed over a fresh sample from the best agent,
  because that is the model you would deploy. Each metric's docstring and the report state which.
- **Validity, uniqueness and novelty compose as a funnel**, computed sequentially on the surviving
  subset, each reported both as a conditional rate and as a fraction of N.
- **Validity means parsed and sanitized without repair.** RDKit is not permitted to fix valences or
  charges. A molecule that only parses after repair is invalid.
- **The generated list is truncated to exactly `n_samples` before any metric touches it.** Batches
  over-produce, and a denominator of `n_samples` against an untruncated list puts validity above 1.0
  on exactly the good models worth reporting. `validity_n_generated_raw` records what the generator
  produced, so the over-production is visible rather than hidden.
- **Both sides of every comparison are canonicalized identically**, at the level of chemistry the
  model can express. Comparing a flattened generated set against a stereochemistry-bearing reference
  makes a molecule the model copied exactly count as novel, which pins novelty near 1.0.
- **Every conditional metric is reported alongside its unconditional baseline**, meaning the same
  model sampled the same way with no condition set. A conditional number with no baseline cannot be
  read, because nothing separates conditioning from the base rate of the corpus.
- **Every sample metric is computed twice, before and after triage, and both are reported.** The
  second set carries a `_filtered` suffix so the two are unmistakable in one table. Both numbers
  matter and neither replaces the other: the unfiltered set says what the model actually produces,
  which is what a generative result is, and the filtered set says what survives triage, which is
  what a project would carry forward. A paper quoting only the filtered numbers is describing the
  filter; one quoting only the unfiltered numbers is describing something nobody would make. The
  denominator of a `_filtered` rate is still `n_samples`, so `validity_filtered` reads as the
  fraction of the sample that both parsed and survived. Model properties have no filtered twin,
  because removing molecules from a sample they were never computed over changes nothing: `nll_*`,
  `uc_jsd`, `delta_nll` and the efficiency keys.

### The triage stack

Named in the output as `triage_stages`, with a pass rate at each stage denominated over the
molecules that reached it, and `triage_pass_rate` end to end.

| Dataset | Stages |
|---|---|
| drug-like | `structural_alerts` (MCF + PAINS), then `synthesizability` (`sa_score < 4.5`) |
| battery solvent | `no_fluorine`, then `synthesizability` (`sa_score < 4.5`, whole-molecule), then `dielectric_constant` (`< 10.0`), then `chelation_propensity` (`cpi < 0.5`). **`synthesizability` was added 2026-12-15**: the published funnel has an SA-score stage (SI section 5 lists permittivity, SA score, maximum Tanimoto, CPI) and this stack omitted it, so our funnel was short a gate the comparison depends on. It is not inert at solvent size — measured on a seeded 3,000-molecule Batt-SLM sample, median SA is 3.44 and `< 4.5` passes 91.87%, against 93.93% on drug-like ZINC. It runs **second rather than in the published position after permittivity**, because permittivity is not computable here and a stack stops at its first blocker, so the published ordering would mean the SA gate never ran; the per-stage denominators therefore differ from the published funnel's and that must be said when quoting them. **No structural-alert stage**, deliberately: MCF and PAINS encode assay-interference and mammalian-toxicity liabilities for a compound that will enter an animal and carry no meaning for an electrolyte solvent. Measured, they reject 7 of the 15 reference solvents in this program's own oracle-validation set and 18.9% of a 2,000-molecule Batt-SLM sample, MCF19 taking the acyclic acetals that are the leading non-fluorinated weakly-solvating chemotype and the chemistry this campaign searches for. The published funnel has no such stage either, so adding one would make our funnel non-comparable to it. This row listed `structural_alerts` first until 2026-10-29; `src/metrics/_filters.py` never implemented it and records the measurement |
| bifunctional | `structural_alerts`, then `retrotac` (`retrotac >= 0.30` on the whole molecule), then `warhead_synthesizability` (`sa_score < 4.5` on the decomposed warhead) |
| coordination cage | `assembles` (a single connected component carrying at least two metal centers, each at a coordination number its element supports), then `enclosed_cavity` (a cavity of at least 50 A^3, so there is something to encapsulate), then `ligand_synthesizability` (`sa_score < 4.5` on each ligand after the metals are stripped). **No structural-alert stage**, for the same reason the battery stack has none: MCF and PAINS encode liabilities for a compound entering an animal, and a catalytic host is not one. **No whole-molecule SA stage either**, for the reason the bifunctional stack moves SA to the warhead and more so: SA score reads size as difficulty, and a cage is three to four times a PROTAC. The gate moves to the ligand, where the fragment is drug-sized and SA behaves, exactly as it moves to the warhead for a degrader |
| surfactant | `synthesizability` (`sa_score < 4.5` on the whole molecule), then `amphiphilicity` (requires both an apolar aliphatic tail of >= 6 contiguous sp3 carbons or C4+ perfluoroalkyl chain AND a polar headgroup covering anionic sulfate/sulfonate/carboxylate/phosphate, cationic quaternary/protonated ammonium, zwitterionic/amine-oxide, and nonionic oligo-ethoxylate/polyol/amide families). **No structural-alert stage**, for the battery and cage reason: a detergent does not enter an animal. **Whole-molecule SA**, because a surfactant is a head group on an alkyl chain and SA behaves on one the way it behaves on a drug-like molecule |

Five stacks, because synthesizability is not one measurement. A drug-like molecule is gated on its
own SA score. A bifunctional one cannot be: SA score reads a PROTAC's size as difficulty and rejects
chemistry that demonstrably exists, so the whole molecule is gated on RetroTAC and the SA gate moves
to the warhead, where the fragment is drug-sized and SA behaves. A molecule with no RetroTAC score
or no usable warhead fails that stage rather than passing it, and the stage rates make that visible:
a collapsing `warhead_synthesizability_pass_rate` with a collapsing `split_success_rate` beside it
is a decomposition problem, not a chemistry one.

The battery stack is not a synthesizability question at all; it is the property funnel the solvent
campaign is judged on, and it is where the gates that are *not* in the reward live. `no_fluorine`
needs an element-exclusion check, which nothing in `src/` currently implements, and
`chelation_propensity` needs the coefficients committed at
`tools/data/cpi_logistic_coefficients.txt`. The published funnel has two further stages this one
does not: a literature-novelty check through the PubChem, OpenAlex, Semantic Scholar and PubMed APIs,
and a **manual** database check. A manual stage cannot be reproduced, so our funnel stops before it
and `battery_goal_directed/instructions.md` records where the two diverge.

### Core metrics, reported for every setting

| Key | Definition |
|---|---|
| `validity` | valid / N |
| `uniqueness` | unique canonical SMILES among valid / valid |
| `novelty` | unique valid molecules absent from **every** training split in the checkpoint's lineage / unique valid. A transfer-learned model that reproduces a base-corpus molecule has not produced a novel one, so the reference is every corpus the model has seen and `novelty_reference_corpora` records which |
| `vun` | unique, valid, novel / N (the funnel composite) |
| `near_duplicate_rate` | fraction of unique valid molecules whose maximum ECFP4 Tanimoto to any training molecule exceeds 0.9 |
| `internal_diversity` | mean pairwise Tanimoto distance (1 − similarity) on ECFP4 (Morgan, radius 2, 2048 bits) over unique valid molecules, subsampled to 10,000 |
| `scaffold_diversity` | unique Bemis-Murcko scaffolds / unique valid molecules |
| `sa_score_mean`, `sa_score_median` | synthetic accessibility over unique valid molecules. Whole-molecule for a drug-like dataset; over the decomposed warheads for a bifunctional one, because SA score reads a PROTAC's size as difficulty |
| `filter_pass_rate` | fraction of unique valid molecules passing MCF and PAINS structural alerts |
| `Ro5_pass_rate` | fraction of unique valid molecules with at most one Rule of 5 violation |
| `property_window_rate` | fraction of unique valid molecules whose every named property falls inside its window, with the bounds echoed verbatim into `property_window_rate_bounds` |

`near_duplicate_rate` exists because binary novelty counts a molecule differing by one methyl as
novel. A model with high novelty and a high near-duplicate rate is memorizing.

`property_window_rate` is one parameterized metric rather than a family of per-domain ones, because
the alternative was a degrader-only metric, then a battery-only third and a development-set fourth.
It replaced `bRo5_pass_rate`, which was ill-posed: "beyond Rule of 5" names the region compounds fall
*into* by exceeding Ro5, not an envelope they stay *within*, so a pass rate against it had no
definition. Ro5 bounds are the default, a degrader window and the objective's property set are set by
those programs, and every table says which window it used.

### Unconditional only

| Key | Definition |
|---|---|
| `fcd` | Fréchet ChemNet Distance between generated molecules and the test split |
| `nll_train`, `nll_validation`, `nll_test` | mean negative log-likelihood of a 10k sample from each split under the model (`sample_mode: evaluate`), per molecule and summed over construction actions. Comparable across splits of one dataset, not across datasets with different molecule sizes |
| `uc_jsd` | uniformity-completeness JSD (`sample_mode: evaluate`) |
| `valid_loss_epoch1`, `valid_loss_final`, `epochs_to_match` | emitted by `evaluate_training` (`unconditional`, `transfer`, `conditional`): epoch-1 and final validation loss, and (when `control_job_dir` is set on a `transfer` job) the earliest epoch at which the transfer arm matches the from-scratch control's final validation loss (`null` if never matched) |

FCD is the headline number for unconditional generation, because V.U.N. saturates on modern models
and no longer separates them while distribution match does. It needs **at least 1,000 unique valid
molecules on each side**; below that it is not computed and goes to `unavailable` with category
`insufficient_sample` and both counts in the reason. ChemNet activations are 512-dimensional, so a
sample covariance from fewer molecules is singular and the result is a different and much larger
quantity rather than a noisy estimate of the same one. Between 1,000 and 10,000 it is computed and
flagged as biased upward and not comparable to published numbers, which use 10,000 (GuacaMol) or
30,000 (MOSES). `fcd_n_generated` and `fcd_n_reference` accompany every value. On a 1,000-molecule
development set the reference split is around a hundred molecules, so `fcd` is unavailable there by
design and no tutorial presents a development-set FCD as a result.

### Conditional, continuous properties

| Key | Definition |
|---|---|
| `condition_success_rate_<property>` | fraction of generated molecules within `condition_tolerance` of the value requested of them |
| `condition_mae_<property>` | mean absolute difference between the requested and the achieved value, in the property's units, over the same molecules |
| `condition_coverage_<property>` | per-decile success rate across the training property distribution, reported as ten numbers, with null for a decile no request fell into |

`condition_mae_<property>` is reported beside the success rate because that rate is a step function of
`condition_tolerance`: two models whose typical error differs threefold score identically when both
errors sit inside the tolerance, and a model that halves its error moves the rate not at all until it
crosses the threshold. The rate says whether the target was hit, the error says by how much it was
missed, and no tolerance chosen after the fact can flatter the second. Requests are drawn across the
training deciles rather than held at one value, since a single value populates only one decile and
`condition_coverage` exists to detect a model that works only near the middle of the distribution.

### Conditional, categorical labels

Used when the condition is a class rather than a value, such as a target protein. The continuous
metrics above have no definition in this case.

**Two conditioning representations, in two experiments, and the second has to earn its place.**
`<program>_conditional` uses a one-hot: the HDF5 `condition_vector` is a float32 one-hot of width
equal to the number of classes, built positionally from the file's columns, `condition_dim` equals
the number of classes, and `ConditionEncoder`, a two-layer MLP, learns the embedding from it end to
end. `<program>_conditional_esm2` replaces that one-hot with a mean-pooled **ESM-2** embedding from
`esm2_t33_650M_UR50D`, 1,280 dimensions, loaded through `transformers` and pinned by revision under
the `HF_HOME` → `tools/hf-cache/` pattern the other external models use.

This document previously forbade protein language model embeddings outright, and the arithmetic
behind that ban is still correct, which is why the comparison is structured the way it is: with a
three-target panel, ESM-2 supplies **three fixed vectors**, one per protein, identical for every
molecule of that target. Any injective map of three labels carries exactly the information a 3-way
one-hot carries, so *within* the panel the embedding cannot tell the model anything the one-hot
cannot, while costing 1,280 input dimensions on a few thousand molecules. What it buys is the one
thing a one-hot structurally cannot do: **generalize to a target that was never trained on**, since
the one-hot's weights for an unseen class are never updated. So `<program>_conditional_esm2` trains
on the panel **plus a held-out target** and reports that target's conditional metrics zero-shot,
against the one-hot model as the baseline arm. Without the held-out target the experiment is an
architecture change reported as a result, and it should not be run that way.

Two consequences to settle before anyone implements it. A 1,280-wide condition cannot come
through the property-column reader, which asserts one named column per `condition_dim`, so ESM-2
needs its own `conditioning.source` rather than a wider TSV. And `condition_dropout`'s all-zeros
vector is a legitimate "unspecified" input for a one-hot but sits far off the manifold of real ESM-2
embeddings, so the unconditional baseline for that experiment is not the zero vector and needs
defining separately.

**`conditioning.properties` IS the class-to-index mapping**, recorded in the dataset's
`preprocessing.yaml` and in the checkpoint's resolved config. It is positional: slot *i* of the
condition vector is class *i* of that list, in both places. A permuted list therefore conditions on
one class, reports it as another, and writes a byte-identical HDF5 — there is no shape, no count and
no checksum that differs — so a dataset whose mapping is not the checkpoint's raises, and a class
named in `sample_conditions` that is not in the panel raises and names the classes that exist.

**Conditional training drops the condition on `condition_dropout` of its training examples**,
default 0.1, drawn under the job seed. This is not a regularizer, though it looks like one. Every
conditional metric is reported against an unconditional baseline, meaning the same model sampled
with no condition set, and with a one-hot condition "no condition" is the all-zeros vector. A model
trained only on one-hot inputs has never seen it, so the baseline would measure what the model does
when asked a question outside its training distribution, and the conditional-minus-baseline gap —
which is the entire claim — would be partly an artifact of that. Dropping the condition makes zeros
a legitimate input meaning "unspecified", so the baseline becomes a real measurement and the model
keeps a usable unconditional mode. Validation keeps its conditions, so model selection picks the
best conditional model rather than the best average of two modes. The value is recorded in
`metrics.json`, because a conditional number from a run that trained without it cannot be compared
with one that did.

The panel is declared with `condition_classes`, a list of the one-hot column names. Nothing else can
tell a class column from a property that happens to take the values 0 and 1, and the two metric sets
are disjoint: `condition_success_rate` within a tolerance of 0.5 of a requested 1.0 measures whether
the model echoed its own input.

| Key | Definition |
|---|---|
| `delta_nll` | for a held-out molecule of class *p*, the mean over competing classes *q* of NLL(x\|q) − NLL(x\|p), excluding legitimate alternative classes of a multi-label molecule. Positive means the molecule is more likely under its own condition. Supporting: `delta_nll_n_molecules`, `delta_nll_n_alternatives_excluded` |
| `knn_purity_<5\|10\|20>` | fraction of each generated molecule's *k* nearest neighbors in the held-out reference pool, by Morgan-Tanimoto, carrying the requested label. Supporting: `knn_reference_pool_size` |
| `class_match_median`, `class_match_rate` | median, and fraction above `class_match_threshold`, of the maximum ECFP4 Tanimoto from each generated molecule to the training molecules carrying the requested label |
| `class_selectivity_margin` | the same maximum Tanimoto computed against the other classes in the panel, subtracted from the on-class value |
| `novelty` | the core metric, reported here too and per class, because it is what separates conditioning from retrieval |

**Every key above is the macro-average across the panel**, with the per-class value under the same
name plus a `_<class>` suffix and `n_unique_valid_<class>` as its denominator. Macro rather than
micro, because a panel is never balanced: the classes differ by an order of magnitude in how many
training molecules they have, and a micro-average reports the largest class's number under a name
that reads as the panel's. The full per-class table, for all three blocks below, is written to
`results/condition_per_class.json`. One `generate` job covers the whole panel with
`sample_conditions: all_classes`, which cycles the one-hot across generation batches.

`class_selectivity_margin` is the cleanest single number here because it is self-normalizing: an
unconditional model scores approximately zero by construction, and the metric cannot be satisfied by
generating generic chemistry.

**Two baselines, and the metrics are not evidence without them.** Both are computed by the same
function as the conditional sample, so all three have identical shape, and both are prefixed:

| Prefix | Baseline |
|---|---|
| `baseline_lookup_` | the training molecules carrying the requested label, sampled to the same N per class with the job's seed. The retrieval ceiling. A conditional model cannot beat it on `class_match_*` by construction, since the lookup set *is* training chemistry, so the comparison that matters is novelty: it scores `class_match_median` 1.0 at `novelty` 0.0, and a conditional model that matches it on both is retrieving rather than conditioning |
| `baseline_posthoc_` | the unconditional model sampled the same way, then reranked per class by maximum similarity to that class's training molecules and cut to the same N. **This is the one that can falsify the claim.** If an unconditional model plus a one-line reranking reaches the same `class_selectivity_margin`, the conditioning bought nothing |

The post-hoc baseline needs `baseline_results_dir` pointing at the unconditional model's
`molecules.smi`; without it those keys are an explicit null carrying that reason, and the conditional
numbers can be reported but not falsified. A molecule may be selected for more than one class in the
post-hoc baseline, which is correct: it is not a partition of the unconditional sample but what the
best post-hoc filter per class would return.

### Component-level metrics, for bifunctional molecules

Whole-molecule statistics for a PROTAC are dominated by the linker, which is the least informative
part, so the conditional and goal-directed metrics above are computed on the decomposed
target-binding component rather than the whole molecule. A dataset declares itself with
`bifunctional: true`, which gates every metric in this section.

**Synthesizability splits by level.** SA score cannot be used at the whole-PROTAC level: it reads
size as difficulty, and on 500 real TPD-DB degraders the median SA is 4.71 with 58.6% failing
`sa_score < 4.5`, against 2.87 and 6.2% for drug-like ZINC. Those degraders were made and tested, so
the measure rejects chemistry that demonstrably exists. So **RetroTAC scores the whole PROTAC and SA
score scores the warheads** after decomposition, where the fragments are drug-sized and SA behaves.
Both are reported and neither replaces the other. Molecular glues and any drug-like dataset keep SA
score at the whole-molecule level and record no RetroTAC.

| Key | Definition |
|---|---|
| `retrotac_mean`, `retrotac_median` | route-derived synthesizability of the **whole** PROTAC, over unique valid molecules, from the published RetroTAC ensemble `ailab-bio/RetroTAC` (Ribes et al., arXiv:2610.13639; 27 Caruana-weighted members, RMSE 0.1320), which is the synthesizability model this work uses, replacing the single GNN refit on 2026-11-14 and invalidating `QUALITY_RETROTAC_MIN`'s calibration until it is re-measured. Not clipped to [0, 1]: a value outside it means the molecule is far from the model's training distribution |
| `split_success_rate` | **stage one only**: fraction of the sample PROTAC-Splitter decomposed into three fragments. Supporting: `n_split_successfully` |
| `warhead_usable_rate` | **stage two**: of those, the fraction whose target-binding fragment survived capping and canonicalization into a molecule that can be fingerprinted. Supporting: `n_warheads_usable`, `split_status_counts` |
| `warhead_*` | the core and conditional metrics recomputed over target-binding components, denominated over the usable warheads |
| `warhead_novelty_in_class` | of the warheads generated for one requested class, the fraction absent from *that class's* training warheads; macro-averaged over the panel, with `_<class>` per class |
| `e3_recognizable_rate` | fraction of usable splits whose predicted E3 fragment contains a recognized E3-binder core as an exact substructure. A validity check, not a diversity analysis. Supporting: `e3_n_tested`, `e3_n_cores`, `e3_max_similarities`, `e3_similarity_floor` |
| `top100_warhead_scaffold_count` | distinct Bemis-Murcko scaffolds among the target-binding components of the 100 highest-scoring molecules of a `goal_directed` job |

**Two denominators, not one.** `split_success_rate` and `warhead_usable_rate` are separate stages
whose product is the end-to-end rate, and the two counts make it reconstructable. One combined rate
hid which stage was failing, and the stages fail for unrelated reasons: a molecule the splitter would
not decompose is a decomposition problem, and a fragment that will not survive capping is a problem
with the cut it chose. `split_status_counts` breaks the second down by reason, drawn from a fixed
vocabulary: `ok`, `no_prediction`, `malformed_prediction`, `parse_failed`, `capping_failed`,
`canonicalization_failed`. The per-molecule record — requested class, canonical molecule, raw
fragment, processed warhead, status and splitter model — is written to
`results/component_records.json`, so both denominators and every failure are recoverable without
re-running a decomposition that costs hours.

Every component-level metric is computed only over molecules that reached it, so a rate is always
reported beside it: the two stage rates over the whole sample, and `top100_split_success_rate` beside
`top100_warhead_scaffold_count`, over the same hundred. A falling split rate otherwise masquerades as
improving component quality.

**The attachment point is capped before anything is computed.** A fragment comes back carrying the
`[*:n]` dummy atoms that mark where it was cut, and fingerprinting those compares a molecule with
extra atoms against reference ligands without them: on a real predicted E3 fragment, ECFP4 Tanimoto
to thalidomide was 0.711 with the dummy and 1.000 once capped, and its SA score 3.558 against 2.597.
`warhead_representation` records which reading was used — `parent_warhead`, the default, caps with
hydrogen and gives the ligand as it exists off the degrader; `attachment_aware` keeps the dummy, so
the same ligand cut at two positions counts as two warheads — alongside
`warhead_fingerprint_radius` and `warhead_fingerprint_bits` (Morgan, radius 2, 2048 bits). Every
`warhead_*` number depends on all three, so all three are in `metrics.json`.

**`e3_recognizable_rate` is a substructure test, not a similarity threshold.** An E3 family is
defined by a pharmacophore that is present or absent, and a Tanimoto floor answers "how close is this
to some known ligand" instead; the two disagree in both directions, since a glutarimide carrying a
large unfamiliar substituent scores low while being a perfectly good CRBN binder. The cores are in
`tools/data/e3_binder_cores.smarts`, one per line with its citation: glutarimide for CRBN, the
hydroxyprolinamide of VH032 for VHL, the nutlin diaryl-imidazoline for MDM2, and the AVPI mimetic for
IAP. Each was verified to match its family's reference ligand and no other family's. **On 500 real
TPD-DB degraders, 84.2% contain a listed core**, so that is roughly the ceiling a perfectly
decomposed set of real degraders would score and a generated set near it is doing as well as the list
allows rather than well in absolute terms. The maximum ECFP4 Tanimoto to a reference ligand is still
reported as a supporting field so the verdict can be read against it.

**For a categorical conditional job the component table is also computed per class**, as
`split_success_rate_<class>`, `warhead_usable_rate_<class>`, `warhead_uniqueness_<class>`,
`warhead_diversity_<class>`, `n_unique_warheads_<class>` and `warhead_novelty_in_class_<class>`, with
`n_unique_valid_<class>` as the denominator. Only `warhead_novelty_in_class` is macro-averaged under
its bare name: the other four already have that name at the whole-sample level, computed over the
whole sample rather than as a mean over classes, and one key cannot carry two definitions. A class
with fewer than two unique warheads reports `warhead_diversity_<class>` as a categorized null rather
than 0.0, which would read as total collapse.

Measured on a twenty-target panel in earlier work, macro-averaged: split coverage around 0.95,
warhead uniqueness around 0.27, warhead diversity around 0.77 and in-class novelty around 0.89. Those
are the magnitudes to expect; a panel far from them is worth explaining before it is reported.

**The sample is subsampled.** Decomposition costs seconds per molecule, so component metrics are
computed over at most 2,000 unique valid molecules drawn with the job's own seed, recorded as
`component_sample_size` and `component_sample_seed`. A rate over a subsample is a different number
from a rate over the sample, and at 2,000 the sampling error on a rate is well under a percentage
point.

`top100_warhead_scaffold_count` is the primary reward-hacking detector for a bifunctional dataset,
because `top100_scaffold_count` cannot be one: a whole-molecule PROTAC scaffold is nearly unique per
compound, so a top 100 collapsed onto a single warhead still reports close to 100 distinct scaffolds
as long as the linkers differ. Measured on 12 real degraders, 12 distinct whole-molecule scaffolds
against 10 warhead scaffolds over the 11 that decomposed. The whole-molecule count stays reported
beside it and is expected to be uninformative, which is the evidence that the warhead count is the
one to read.

**The splitter policy. Reversed on 2026-11-15: `xgboost` is now primary**, on the instruction to
score against the lab's published models rather than a locally-chosen strategy. It is the published
edge classifier at `ailab-bio/PROTAC-Splitter-XGBoost`, which PROTAC-Splitter 1.5.0 resolves from
the Hub itself, so nothing about the download changed — only which strategy `SPLITTER_MODEL` in
`src/metrics/_components.py` selects. `adaptive` remains available and is now the sensitivity arm.

**The switch costs decomposition coverage and invalidates every committed component-level number.**
Measured on 500 real degraders: adaptive decomposed 492 and xgboost 472, the second a strict subset
of the first, so about 4% of molecules that used to yield components now record a split failure
instead — which is why `split_success_rate` is reported beside every component metric, so the drop
reads as decomposition rather than as chemistry. The two return identical fragments for 329 of the
472 both decomposed, 69.7%. **Neither model is ground truth, so that is a concordance and not an
accuracy**, and it bounds how much confidence any absolute component-level number deserves: report
both models as a band, restrict headline claims to the agreeing subset, state its size, and if a
conclusion flips between models it does not go in the paper.

It is also **not only a metric change**: `split_type: warhead_scaffold` decomposes the whole corpus
to group it by warhead scaffold, so the splits themselves move, and the on-disk cache is keyed by
model and therefore starts cold. **Four of the five** PROTAC experiments use that split type and are
affected — `protac_transfer`, `protac_conditional`, `protac_goal_directed` and `protac_selectivity`;
MG and battery are not, being non-bifunctional. The fifth is `protac_prior`, which declares `scaffold`
and is **correct** to: since 2026-12-15 it trains on ZINC250k, which is not bifunctional, so there is no
warhead to group by. This paragraph said all five until 2026-12-17, carried over from when that prior
trained on the recombined library.

The cost argument that made `adaptive` primary still stands, and is now the reason to budget for the
switch rather than against it: adaptive costs 2.045 s per molecule serially against 0.143.
Decomposition runs a pool of interpreters sized from `SLURM_CPUS_PER_TASK` and capped at eight,
measured at 0.483 s per molecule — 4.2x — over a seeded 2,000-molecule subsample, so a
10,000-molecule sample that was 5.7 hours serially is about nine minutes. An interpreter costs about
21 s to start and inference dominates that a hundred to one, which is why this is a pool and not a
larger batch; `tools/README.md` carries the measurement. Either way the model and version are
recorded in `metrics.json`, results are cached on disk by model, and the sensitivity pass — now the
`adaptive` one — runs on every final generated set.

### Goal-directed only

| Key | Definition |
|---|---|
| `best_at_<1k\|5k\|10k>`, `top10_mean_at_<...>`, `top100_mean_at_<...>` | oracle score statistics at fixed budgets |
| `auc_top10` | area under top-10 mean against oracle calls, up to 10,000 |
| `auc_top10_at_1k` | the same integral over the first 1,000 calls. Reported because Saturn's published PMO numbers are at a 1,000-call budget and the 10,000-call figure is not comparable to them |
| `vs_baseline_top10_at_<...>` | the same top-10 mean for B molecules drawn uniformly at random from a declared screening library, same oracle, same seeds |
| `vs_delta_top10_at_<...>` | generative minus virtual screening, the headline comparison |
| `r4_baseline_top10_at_<...>` | the same top-10 mean for the mirrored REINVENT4 run, same oracle, same budget, same seeds. **`benchmark_sample_efficiency` only**; null with its reason everywhere else, since no program carries an external arm |
| `r4_delta_top10_at_<...>` | GraphINVENT2 minus REINVENT4. Null with its reason when `reinvent_baseline_results` is unset |
| `s_baseline_top10_at_<...>` | the same top-10 mean for the mirrored Saturn run, same oracle, same budget, same seeds. **`benchmark_sample_efficiency` only** |
| `s_delta_top10_at_<...>` | GraphINVENT2 minus Saturn. Null with its reason when `saturn_baseline_results` is unset |
| `success_rate` | fraction of unique valid molecules scoring at or above `success_threshold`; multiple property thresholds combine with AND |
| `top100_scaffold_count`, `top100_internal_diversity` | diversity among the 100 highest-scoring molecules |
| `quality_filtered_top10_mean` | top-10 mean among molecules passing structural filters and a synthesizability gate: `sa_score < 4.5` normally, and `retrotac >= 0.30` for a bifunctional dataset |
| `eval_oracle_top10_mean` | the same top-10 molecules rescored by the independent evaluation oracle (ExtraTrees refit on all available rows; no external TACK dependency) |
| `top100_outside_domain_rate` | fraction of the top 100 whose maximum ECFP4 Tanimoto to the surrogate's training set falls below a stated floor |
| `top100_surrogate_uncertainty_mean` | mean cross-validation fold-model predictive standard deviation (`predict_with_uncertainty`) across the top-100 molecules from the optimization oracle(s), plus per-component `top100_uncertainty_<name>` when multiple uncertainty-supporting components are declared |
| `calls_to_threshold` | earliest cumulative unique oracle call count at which the top-10 mean reaches `success_threshold` (`undefined_for_this_run` if never reached within budget) |

**Every budget-indexed metric integrates the composite score the policy was trained on**, not any
single component. With one component those are the same thing; a six-component geometric mean is
zeroed by one failed component, so a curve over one part describes something the model was not
optimizing.

An oracle call is one *unique* molecule submitted to the oracle; cache hits are free and are not
counted, and the oracle call log written per job is the authoritative record of the budget spent.
Because the oracle is usually a surrogate costing milliseconds, the budget is a stand-in for how many
compounds a project could afford to make and test, not a real constraint. That is also why the
screening baseline matters: it spends the same notional budget in the most naive way available.

The two synthesizability gates are matched on permissiveness rather than on value, each admitting
about 94% of the real molecules of the kind it applies to: `sa_score < 4.5` passes 93.8% of drug-like
ZINC and `retrotac >= 0.30` passes 94.0% of real degraders. The RetroTAC floor is 0.30 and not the
paper's 0.7, which its authors describe as a reporting convention rather than a calibrated boundary
and which only 18.8% of real degraders reach.

**That 94.0% is no longer a measurement of the model this code runs.** It was measured under the
single GNN refit `gnn_20260828_182305_final`, which the published 27-member ensemble
`ailab-bio/RetroTAC` replaced on 2026-11-14. The ensemble is a different predictor with a different
spread, so `QUALITY_RETROTAC_MIN = 0.30` in `src/metrics/_budget.py` is **currently uncalibrated**
and the matched-permissiveness argument above is unsupported until it is re-measured on
`manuscript/evidence/splitter_sample_500.smi`, which a clone does not carry --
`manuscript/` is gitignored in full, so this re-measurement needs the file from the maintainer
or a recorded redraw from the committed degrader corpus. Until that is done, no bifunctional
`quality_filtered_top10_mean`, `retrotac_pass_rate` or triage rate should be reported. Either
confirm 0.30 or move it, and record which.

**And a THIRD RetroTAC model is coming, flagged 2026-12-18 on the maintainer's notice.** A newer
retrained ensemble from the same authors is expected to replace `ailab-bio/RetroTAC`, which would
leave `QUALITY_RETROTAC_MIN` two models stale rather than one, so do the re-measurement against
whichever model is pinned when it is done and record the model alongside the number. The pin lives in
one place, `RETROTAC_HF_REPO` and `RETROTAC_HF_REVISION` in `src/metrics/_retrotac.py`, and moves
together with `tools/README.md`'s inventory row, the floor in `src/metrics/_budget.py` and every
committed `retrotac_*` figure. `RUN.md` § "Model artifacts" carries the same list for operations.

**Six pooled degrader activity surrogates (updated 2026-12-24), trained completely separately from
the generative models in `scripts/fit-surrogates.sbatch`.** Both PROTACs and molecular glues train
three pooled models over merged TPDdb + AutoTPD+ labels (`pdc50` regression, `dmax` regression, and
`activity` binary classifier used as a continuous probability gate in `[0, 1]`): one-hot embeddings
for `poi`, `ligase` and `cell_line` (`--augment-unspecified cell_line --augment-unspecified ligase`)
plus 2048-bit count Morgan fingerprints at **radius 8 for PROTACs** and **radius 2 for glues**, plus
nine RDKit physicochemical descriptors. Optimization surrogates are Random Forests (`--model-type rf`,
grouped 5-fold CV storing fold models for `top100_surrogate_uncertainty_mean`); independent evaluation
surrogates are ExtraTrees (`--model-type et`, seed 42, fitted on all rows) with no dependency on
`ailab-bio/TACK-Fast-Ensemble`. Selectivity (`protac_selectivity`) reuses the same three pooled PROTAC
models — rewarding the intended target (`poi: smarca2`, `direction: maximize`) and penalizing the
off-target (`poi: smarca4`, `direction: minimize`) — rather than fitting a separate delta model.
Generative corpora retain all SMILES regardless of missing activity labels, so generative datasets are
larger than the labeled surrogate tables.
in `src/metrics/_components.py` and `_retrotac.py` is PROTAC-Splitter's own edge classifier, which
runs in its own virtual environment and is unrelated. The forest is not an incidental choice: the
fold-disagreement diagnostic and the `--count-fingerprint` and `--features descriptors` ablations
are all written against a forest's interface. Pooling is what makes the fit possible at all — the PROTAC training sets are 1,701 rows
for pDC50 and 1,467 for Dmax across 18 canonical POIs, against 186 compounds for SMARCA2 alone — and the
POI one-hot is only informative because the model sees more than one POI. Both endpoints are fitted
separately and combined, equally weighted, into the single composite reward the policy trains on.

**Every score component reaching the composite is a desirability in [0, 1], and an oracle that
declares no `transform` is asserting that it already returns one.** The components combine by
product under `score_type: continuous` and by thresholded AND under `binary`, so an unbounded
component would let one term dominate the augmented log-likelihood without limit. The oracle
reports its native quantity — pDC50, a docking energy, a probability — and the `transform` block
in its config maps that onto [0, 1], which keeps the value judgement in the configuration where it
can be varied per target. `clipped_linear`, `sigmoid` and `step` are the three forms; `high` below
`low` expresses a quantity where smaller is better.

An absent `transform` is therefore a **claim about the oracle, and it is checked**: since
2026-11-15 a value outside [0, 1] from an oracle with no declared transform raises, naming the
oracle, the value and the block to add. It previously clamped, which silently turned a regression
oracle left without a transform into a flat reward — every molecule above 1.0 scoring exactly 1.0,
the whole potency range collapsed to one value, no gradient, and nothing raised. Float noise within
1e-6 is tolerated, a classifier probability passes untouched, and an explicitly declared
`transform: {type: identity}` still clamps, because declaring it is a statement of intent. The
transform is applied on the uncertainty path too, so enabling `uncertainty_modulation` cannot
bypass it.

**Two cross-validation schemes are reported from that one ensemble, because they estimate different
things and only one of them is the oracle's job.** Warhead-scaffold-grouped CV is the error that
applies to scoring novel molecules for a target the model has seen, which is what the reward
actually does. POI-grouped CV is the error for a target it has never seen, which is what
`<program>_conditional_esm2` needs to interpret its held-out-target results; for an unseen POI the
one-hot column is all zeros, so that estimate is honest and pessimistic. Each is labeled with what
it estimates, and per-target held-out performance is reported as well as overall, because a pooled
R² can look healthy while one target sits at zero.

**Reward hacking is detected by ensemble disagreement, not by a surrogate gap.** The older design
fitted an optimization surrogate on train and validation and an evaluation surrogate on everything,
and read a gap between them on optimized molecules as exploitation. With one oracle there is no gap
to read, so the detector is the standard deviation across the fold models, reported per molecule and
over the top 100, alongside `top100_outside_domain_rate`. It comes from the oracle itself and is the
sharper signal: RL driving molecules into regions where the folds disagree is exploitation.

**That holds for a REGRESSION reward and is backwards for a CLASSIFIER reward, so the detector is
named per model type rather than once.** A regressor extrapolates by diverging: fold models fitted on
different rows give different numbers far from the data, and their spread rises with distance. A
classifier probability saturates instead. Measured on the MG chemotype reward
(`surrogate_mg_optimization/gspt1_selectivity.pickle`, five publication-grouped fold models): 300
battery solvents, which share no chemistry with a glue, give a mean fold standard deviation of
**0.008**, while 300 of the fit's own training molecules give **0.068**. Every fold confidently
returns zero for a molecule far outside the data, so disagreement is lowest exactly where confidence
is least warranted. Binned by score it is 0.044 below 0.1, about 0.22 in the middle and 0.17 above
0.9: the quantity is proximity to the decision boundary, not distance from the training set.

So **for a classifier reward the reward-hacking detector is `top100_outside_domain_rate`**, the
maximum ECFP4 Tanimoto to the surrogate's training set, and fold spread is reported beside it as a
boundary-proximity diagnostic and never read as a domain check. A low fold spread on a classifier is
consistent with staying in the data and with being confidently nowhere near it, and nothing in the
number distinguishes them. The fold models are still worth storing for a classifier, because a
publication-grouped ensemble's in-domain spread ranks borderline molecules usefully, which is why the
MG fit ships the publication-grouped folds rather than the scaffold-grouped ones.

**The oracle has seen the held-out actives and the generative model has not, so rediscovery is
scored by structural match to the holdout set and never by oracle score.** Otherwise the answer key
grades the exam. Each fit carries a `PERFORMANCE.md` with its held-out number against the
mean-prediction baseline, and a fit that fails to beat its baseline is reported as a failed fit
rather than used as a reward.

The diversity and quality rows exist to detect reward hacking, which is the default behavior of RL
against a cheap oracle. Overall diversity stays high while the top-scoring set collapses onto one
scaffold, so `top100_scaffold_count` is the metric that catches it and `internal_diversity` is not;
on a bifunctional dataset it is `top100_warhead_scaffold_count`. `quality_filtered_top10_mean` is the
headline score.

A generative method that does not beat random library screening at matched budget has not
demonstrated anything, so the virtual screening baseline runs for every optimization experiment. At
minimum the library is a random matched-size sample from the training and validation splits; an
experiment may declare additional libraries, and all declared libraries are reported.

### Model efficiency, reported for every trained model

`n_parameters`, `train_wall_clock_s` with the device recorded, `inference_s_per_10k` per device
tested, and `peak_memory_mb`.

---

## Plots

Every plot follows the AIME Lab plot style guide. The palette and the matplotlib rcParams live in
`src/metrics/plot_style.py`, copied verbatim from the guide; every figure-producing function imports
them and sets nothing else, with no per-plot colors, fonts or sizes. The palette, in cycle order, is
Deep Teal `#2D4F54`, Royal Purple `#7B539E`, Soft Lavender `#B8A0D2`, Forest Green `#5A9448`, Muted
Plum `#9E4A78` and Dark Slate `#3A3D4A`, with Dark Slate for all text, axes and annotations in place
of black. Sans serif throughout, 11 pt labels and 9.5 pt ticks, all four spines visible at 1.2 pt, no
grid, no legend frame. Never put a title inside a plot; titles belong in the caption. Panel labels go
outside the axes, left of the y-tick labels, via `ax.text(-0.18, 0.97, "(a)", transform=ax.transAxes,
fontsize=13, fontweight="bold", va="top", ha="left", color=DARK_SLATE)`. Axis labels carry units.
Every categorical distinction is carried by marker or line style as well as color, so the figure
survives greyscale. Save every figure as both `.png` at 300 dpi and `.pdf` into the job's `results/`
directory. Any inline SVG in `results/report.html` uses these same hex values, so the report and the
paper figures match.

Every figure in `src/metrics/_figures.py` passes through one grid builder, which installs the style
and allocates one axes per panel that has data. The style goes in there and nowhere else, so no
figure can be drawn without it: one drawn without it still draws, in default matplotlib blue, and
nothing raises. A panel whose input is missing is not drawn at all and the job prints a line naming
what was missing, because an empty axes with default 0-1 ticks reads as a measurement that came out
empty rather than one that was not made.

**What each job type draws.** `preprocess`: the heavy-atom distribution with `max_n_nodes` marked, and
the molecule count per split with the strategy and seed in the axis label. `unconditional` and
`conditional`: training and validation loss on one axes, with the from-scratch control overlaid when
`control_job_dir` names one, because reaching the same final loss in fewer epochs is the transfer
claim and one curve cannot show it. `generate`: the funnel with counts annotated, the distribution of
maximum Tanimoto to the training split, and generated against test distributions of MW, logP and SA
as z-scores against the test split. A conditional job adds the requested-against-achieved scatter
with the identity line and the decile coverage, or for a categorical panel the per-class bars with
both baselines. `goal_directed`: the score trajectory, the budget curve with the virtual screening
baseline on the same axes, and `top100_warhead_scaffold_count` against learning step where the run
recorded it.

matplotlib is the only plotting dependency. Do not add seaborn, plotly, or anything else.

---

## Tests

Keep `tests/` to these four. Each catches a failure that is silent otherwise, and all must pass on a
laptop with no GPU:

1. **Preprocessing round-trip.** SMILES → HDF5 → graph → SMILES returns the same canonical SMILES.
   Catches silent corruption in the graph representation, which otherwise shows up only as poor
   samples much later.
2. **Split disjointness.** No molecule appears in more than one split, and no subgraph in one split
   derives from a molecule in another. Catches the leakage described under [Data splits](#data-splits).
3. **Conditional tensor shapes and gradients.** The condition vector reaches the model, the virtual
   node is stripped before readout, and every parameter that should receive gradient does. Catches a
   condition signal that is silently ignored, which looks exactly like a model that failed to learn.
4. **One smoke test per job type.** A few steps on a tiny dataset, asserting the job completes and
   writes its expected outputs. Catches interface breakage.

A fifth file, `tests/test_metric_sanity.py`, is ratified: the four above exercise `src/graphinvent/`
and none imports `src/metrics/`, which is where every reported number comes from. A sixth,
`tests/test_guards_fire.py`, is ratified on the justification recorded at its top: a
behavior-selecting guard is correct code that does not run, and two shipped dead because the check
sat where a value is read from a config layer while almost every parameter is inherited rather than
set, so the check ran on the rare path and skipped the common one. Every case in it inherits the bad
value from the experiment layer, which is the path that was dead. **Three cases were added to it on
2026-12-16** for the Arrhenius contract, and they guard failures that are not crashes: the account
must end in `-gpu` for the GPU partition and `-cpu` for the CPU one, or the submission is rejected
after the queue wait; and the two partitions are two architectures, so a GPU job must carry the
aarch64 image and a CPU job the x86-64 one, or the job fails as an exec format error inside an
allocation it already waited for. Both mutations were caught. **Four more were added on 2026-12-18 for the third leg of
that contract**, which is the one that shipped broken: `device` must follow `slurm.gpus`, or a job
declaring `gpus: 0` is sent to the CPU partition by that key and then refused by its own `device:
cuda`. They pin the derivation, the refusal it must not weaken, that an explicit `cpu` or `mps` is
never rewritten, and that the laptop's interactive fallback is unchanged; removing the derivation
fails the first and no other. **A seventh,
`tests/test_surrogate_cv.py`, is ratified on the justification recorded at its top** and was
missing from this paragraph until 2026-12-15, which left the section naming six files against a tree
holding seven: nothing in `tests/` imported `src/oracles/` or `scripts/train-surrogate.py` before
it, and the three failures it guards are all silent — a group on both sides of a fold split reports
a better R² rather than an error, fold models the oracle ignores still produce a plausible
uncertainty in the same units, and the feature-width mismatch in the uncertainty path fires only
once modulation is switched on. **Four cases were added to `tests/test_preprocessing_roundtrip.py` on
2026-12-16**, under the justification recorded above them: nothing in `tests/`
imported `src/graphinvent/parameters/load.py`, and the SDF reader was carrying
two silent defects that a round-trip assertion catches at once. `RemoveHs` under
`sanitize=False` deleted the hydrogen atoms without recomputing implicit
valence, so `GetTotalNumHs()` returned 0 for every heavy atom and benzene
preprocessed as six carbons with no hydrogens; and sanitizing with aromaticity
perception on discarded the connection table's own single/double pattern in
favor of aromatic flags, which `SDWriter` re-emits as MDL bond type 4, so
corpus to split file to graph was lossy -- the corpus kekulized 0/60 failures
while the split files written from it failed 3/60 and preprocessing died partway
through the test split. Both produced wrong graphs rather than errors. The same
two defects were live in `scripts/cage-create-dataset.py` and
`scripts/scan_features.py`, which each carried their own copy of the reader;
both now import `parameters.load` instead, and `scan_features.py`'s copy never
called `RemoveHs` at all, so on an SDF it reported `H` as an atom type and 63
nodes where the corpus has 34. **Four more were added the same day**, on the
same justification and against a third defect in that file: `load.molecules`
tested for a header with an exact `"SMILES"`, while
`scripts/cage-create-dataset.py` writes `smiles`, so the header line was handed
to the parser, returned None, and was counted among the corpus's unparseable
rows -- a wrong molecule count in the one place corpus sizes are reported from.

Any further test needs a one-line justification of the specific
failure it catches, recorded at the top of the file. Delete tests that do not earn this.

**Seven files and 214 tests as of 2026-12-18.** `CONTRIBUTING.md` carries the same list for
contributors; it named nine files that do not exist until the same date, so if the two disagree
again, this section is the authority and that one is the copy.

`pytest-timeout` is in the dev extra with a default timeout, because a metric that stops terminating
hangs the suite at 100% CPU with no error rather than failing. Every test that guards a fix is
mutation-tested: break the thing deliberately, confirm the test fails, revert. A test that passes
against the broken code is worse than no test.

---

## Architecture notes

Only the non-obvious parts are recorded here. Read the code for the rest.

**Data flow.** SMILES → `DataProcessor` → HDF5 (per-subgraph nodes, edges, action probabilities) →
`BlockDataLoader` → GGNN → action logits → `GraphGenerator` (add atom / add bond / terminate).

**`GraphGeneratorRL` subclasses `GraphGenerator`**, and overrides exactly one axis: it tracks an
agent *and* a prior likelihood per action where the supervised generator tracks one. Everything
about how a graph is built — the action validity rules, the batch initialization, the whole
tensor-to-`rdkit.Mol` decode — is inherited and exists once. The two were independent copies sharing
790 of 911 significant lines until 2026-12-13, five methods of them byte-identical; see `TODO.md`
106. A change to generation belongs in the base class unless it is about the prior.

### Sparse graph storage

**The HDF5 stores `edges` and the action probabilities sparsely; `BlockDataLoader` densifies each
mini-batch.** The GGNN is unchanged and still receives dense tensors — this is a storage and loading
change, not a model change. Built and verified 2026-12-12.

The layout: `nodes` stays dense, one row per subgraph, because it is
`max_n_nodes x n_node_features` bytes — 4.5 KB at 300 nodes, under 1% of the old row — and the
readout wants it dense anyway. `edges` and the action probabilities are each a flat entry table plus
one int64 offset per row, so row *i* is `entries[offset[i]:offset[i + 1]]`: an `edges` entry is
`(node_i, node_j, bond_type)` as three int16 with `node_i < node_j`, since the tensor is symmetric by
construction, and an action-probability entry is an int32 flat index with an int16 count. Only one
bond direction is stored and `save_group` asserts the nonzero count is even, so an asymmetry raises
rather than silently losing half an edge.

It exists because the dense format does not reach cage sizes: cost grew with the *declared* maximum
rather than with the molecule, and occupancy falls as the square. Measured per row, at the
vocabulary recorded under [Hyperparameters](#hyperparameters):

| `max_n_nodes` | dense row | sparse row | one 100,000-row loader block, dense → sparse |
|---|---|---|---|
| 75 (small prior, glue / battery / surfactant) | 55.1 KB | 2.55 KB | 5.3 GB → 0.24 GB |
| 150 (medium prior, PROTAC) | 154.1 KB | 5.04 KB | 14.7 GB → 0.48 GB |
| 440 (large prior, cage) | 950.5 KB | 14.67 KB | 90.6 GB → 1.40 GB |

**Recomputed 2026-12-15 and the basis is stated because the previous figures
could not be reproduced.** These come from `get_tensor_dimensions` and
`_sparse_row_bytes` at the current defaults — **four edge features**, no
chirality, and the vocabulary `prior_small` actually derives: **9 atom types, 3
formal charges and 4 implicit-H states**, every stored array `int8` — summing
`nodes`, `edges`, `f_add`, `f_conn` and `f_term` for the dense row.

**The basis read "7 atom types, 3 formal charges, 5 implicit-H states" until
2026-12-18 and no corpus here has that vocabulary.** It is derived at preprocess
time by the corpus scan in `parameters/config.py`, not declared, and measured over
ZINC250k plus `tpddb_glue` plus `battslm` it is 9 / 3 / 4: `Br, C, Cl, F, I, N, O,
P, S`, charges `-1, 0, +1`, and implicit-H counts `0, 1, 2, 3`. The figures above
move 2 to 3% at the corrected vocabulary, which changes no decision and is why
this went unnoticed; the 300-node row is gone because no program uses that cap.
Recompute rather than adjust, and state the vocabulary you used. The rows this replaces were labeled 108 (PROTAC) and 400 (cage),
which are not the caps any program uses now, and were computed at five edge
features; their values (174 KB, 772 KB, 1.23 MB) do not follow from
`get_tensor_dimensions` at the vocabulary they claimed, with or without
chirality, so they are not merely stale but unreproducible. Recompute rather
than adjust them, with:

```python
from parameters.config import get_tensor_dimensions, _sparse_row_bytes
```

Four consequences. It helps every program, not only cages, because every dataset paid
`max_n_nodes^2` for its smallest molecule as much as its largest — a battery solvent at
`max_n_nodes` 16 barely notices, a PROTAC at 108 gains 75x. It removed the second preprocessing
pass: the datasets are created compressed and resizable, where the job used to write an
uncompressed `.h5.chunked` intermediate and copy it into a gzipped twin, holding both on disk at
once. It does **not** reduce what the model holds per mini-batch, which is still dense and still the
VRAM figure — the remaining wins there are feeding COO into `SummationMPNN.forward`, which already
converts the dense adjacency to COO on arrival and throws it away, and computing the loss against
the sparse target instead of a densified one. And it is a format change with no migration path: an
HDF5 written before it cannot be read after it, which is acceptable here only because the `init_idx`
corruption fix already required every split to be rebuilt.

**`block_size` is derived, not a flat row count.** A row's cost grows with `max_n_nodes`, so one
number is either wasteful or fatal depending on the program: the old default of 100,000 rows is a
17 GB block at PROTAC size and would have been 123 GB at cage size, which is an OOM kill partway
through an allocation. `block_size: 0`, now the default, sizes the block to `BLOCK_BYTE_BUDGET`
(1 GiB) from the row size and caps it at 100,000 rows; an explicit value is honored, because more RAM
than that budget assumes is a legitimate reason to raise it, and the implied size is printed either
way so the choice is in the job log rather than inferred from a crash. The block is host RAM — only
the mini-batch is cast to float32 and moved to the device.

**Conditional generation.** When `condition_dim > 0`, the GGNN builds a `ConditionEncoder` (2-layer
MLP) and one extra `msg_nn` for a virtual edge type. The condition vector is encoded into a seed
embedding that initializes a virtual node prepended to the graph; every real node receives messages
from the seed at each round. The seed is stripped before readout, so the output shape is unchanged,
but the readout *input* is not: the condition embedding is also concatenated to the graph embedding,
making `graph_emb_size = gather_width + condition_embedding_dim`. That concatenation is load-bearing,
because the first action of every molecule is taken on an empty graph where no real node exists to
carry the seed's message.

`DataProcessor` stores `condition_vector` (float32, `n_subgraphs × condition_dim`) in the HDF5, built
positionally from the file's property columns. `HDFDataset` yields 4-tuples when that dataset exists
and 3-tuples otherwise.

**Oracle caching.** `src/oracles/` caches by canonical SMILES and component identity. The cache is
what makes the oracle-call accounting correct, so it is not an optimization detail; changing it
changes the reported sample efficiency.

---

## Hard constraints

- **Run from the repo root with `python submit.py`.** Every entry point prepends `src/` and
  `src/graphinvent/` to `sys.path`, and **both are load-bearing.** The modules under
  `src/graphinvent/` import each other by bare name — 69 statements across 12 files — so that
  directory is on the path or they do not resolve. And `container/graphinvent.def` builds with
  `--no-install-project`, deliberately, because the repository is bind-mounted: inside the image,
  which is the default on a cluster, the project is not installed and there is no `.pth` to supply
  `src/` either. Do not rely on the installed entry point. The repository moved out of a path
  containing spaces on 2026-12-13, which fixed the editable install on the laptop; that removes
  neither reason above, so the `sys.path` inserts stay.
- **`[Xe]` is not a molecule.** Invalid graphs must not be written to `.smi` as `[Xe]`, because RDKit
  parses that as valid xenon and it silently inflates validity. Write nothing and record the index.
- **Generated-file line alignment.** `.smi`, `.likelihood` and `.valid` line up by line number, with
  no per-batch headers.
- **The test split is not touched during development.** Not for early stopping, not for a quick
  sanity check, not for choosing a hyperparameter.
- **No model artifact is committed, and every one has a command that produces it.** `*.pickle` and
  `*.pkl` are gitignored at the root with no exceptions, settled 2026-12-16: a clone carries no
  surrogate, no classifier and no downloaded weight. Each arrives one of two ways, and `RUN.md`
  § "Model artifacts" is the single list of which is which. **Downloaded** artifacts come from
  `tools/install.sh` into `tools/hf-cache/` or `tools/pmo-oracles/` and are pinned by **revision or
  sha256**, so they reproduce bit-for-bit -- the RetroTAC ensemble is pinned to revision `d4bed92`
  in `src/metrics/_retrotac.py`, and a null revision there would let an upstream re-push change
  every `retrotac_*` number silently. **Fitted** artifacts come from one of the three
  `experiments/surrogate_*/fit.sh`, which re-pull the raw TPDdb **and AutoTPD+** tables and
  rebuild their label tables from the two MERGED, rather than from the committed corpora
  first, and are pinned only by **procedure**: the script, its seed and the `.log` beside the
  pickle, which is why the log and the directory's `PERFORMANCE.md` are committed and the pickle is
  not. A pickle that no script writes is a defect, not an artifact: a configuration naming one is
  either repointed or the experiment is recorded as unrunnable.
- **Evidence outlives the session, and a clone is what has to carry it.** Numbers whose evidence has
  evaporated are not numbers. This rule said the source of such a number "has its source committed
  under `manuscript/evidence/`", which was **impossible**: `manuscript/*` is gitignored on purpose —
  the paper is deliberately not part of this repository — so nothing under it has ever been
  committable, and a clone carries neither the paper nor any evidence filed beside it. Settled
  2026-12-15. What the rule means now:
  - **The script that regenerates a measurement lives in `scripts/` and is committed.** A number is
    defensible when somebody with a clone can rerun it, not when a JSON file exists on one laptop.
  - **Its output does not have to be committed**, and for anything large it must not be. The script
    plus the committed corpus it reads are the artifact of record, exactly as a surrogate fit's log
    is the artifact of record rather than its pickle.
  - **`manuscript/` is the maintainer's working copy of the paper and is not shared by this
    repository.** Do not file anything there that a reader of the code would need.
  - **Committed files may still cite `manuscript/` paths, and those citations are maintainer-side.**
    About a dozen do: several `experiment.yaml` property windows cite
    `manuscript/experiment-plan.md` for the bounds they declare,
    `scripts/battslm-create-dataset.py` cites the battery paper's supporting information for the
    selection criteria it checks, and `src/metrics/_retrotac.py` cites the 500-degrader sample its
    recalibration needs. None of them OPENS the path at runtime — they are "see this for the
    reasoning" pointers, and nothing breaks without them — but a reader with only a clone cannot
    follow any of them. Treat such a citation as a note to the maintainer rather than a lead to
    chase, and do not add new ones where the reasoning could be written down in the repository
    instead.

---

## Status

Verified by running the code on 2026-10-25 and reconciled against it on
2026-11-14 at 174 tests. Re-run on 2026-12-12 after the sparse storage change,
the SDF corpus path, `use_dative_bonds` and a `/code-review max` pass whose
findings were fixed, and again on 2026-12-13 after the Berzelius defaults, the
conditional panel rebuild and the container, and again on 2026-12-14 after the
external baselines were moved out of the programs into
`benchmark_sample_efficiency`, the surfactant program was added, and the
optimization job configs were unified, and again on **2026-12-15** after the
PROTAC cap moved to 150, the edge vocabulary became four features with dative
on by default, and every prior moved onto ZINC250k, and again on **2026-12-16**
after the two SDF reader defects, the `${VAR}` config expansion, the no-pickles
rule and the move from Berzelius to **Arrhenius** -- two partitions, two
architectures, two container images and a per-partition account suffix, and again
on **2026-12-18** after `device` was made to follow `slurm.gpus`, which took every
`preprocess` job out of the queue until it did:
**214 tests pass**, `check-manuscript.py` passes 33 of 33, and
`check-experiments.py` reports
**189**, with no missing input, no silently inherited parameter and no checkpoint named that its
producer never writes. All 231 `run.sbatch` render under a fake Arrhenius
environment, 17 on the CPU partition and 214 on the GPU one, each with the
matching account suffix and the matching architecture's image. **ruff and pre-commit were both removed on 2026-12-13** and
nothing replaces them: no formatter, no linter, and nothing at all runs on
`git commit`.

That review pass fixed one defect worth naming here, because it had nothing to
do with the diff that prompted it and it discarded whole jobs:
`_json._categorize` raises on an `unavailable` reason with no
`"<category>: "` prefix — deliberately, since a missing prefix is this
repository's own bug — but no `raise MissingInput(...)` anywhere carried one
and six sites forwarded such a reason verbatim. `_json.collect` runs after the
whole sample has been generated and scored, so the job wrote no `metrics.json`,
no figures and no `report.html` at all. Reachable on the nine committed
`battery_conditional/jobs/generate_*` configs, none of which declares
`baseline_results_dir`, and on every absent-PROTAC-Splitter and absent-RetroTAC
path — the one the arrival checklist below promises will "record an explicit
null with the reason and the job still completes". Reasons are now prefixed at
the source, through `_run._forwarded`, which rejects a category outside the
closed set.

**The fourth triage stack is built.** `coordination_cage` is in `TRIAGE_STAGES`
and `TRIAGE_STACKS`; `assembles` is computed from the 2D graph — one connected
component, at least two metal vertices, each at a coordination number its
element supports — and `enclosed_cavity` and `ligand_synthesizability` raise
`MissingStage` naming why, exactly as two of the battery stages do, so a cage
`_filtered` metric is a categorized null rather than a number the drug-like
stack produced. Before this the stack existed only in the table above: a cage
job either failed the behavior-key check or silently gated a 400-atom metal
complex on MCF, PAINS and whole-molecule SA.
**`check-experiments.py` grew a fourth check on 2026-12-15**, which reports the checkpoints a job
resumes from whose restart number its producer never writes. A checkpoint path cannot be checked for
existence like an input file, because it does not exist until the producing job runs, so nothing
checked the restart number at all — and the prior restructure of that day pointed two `transfer_arm`
jobs at a `model_restart_60.pth` carried over from the per-program priors they used to resume from,
while `prior_zinc` trains 40 epochs. Both would have failed at submission, after their preprocess
jobs had already run.

`scripts/check-experiments.py` reports **189** configs failing to resolve, and
names no missing input, no silently inherited parameter and no stale checkpoint. **None is a
configuration defect**: nearly all are a `split_dir` that does not exist because
the `preprocess` job writing it has not run, and the rest are the surfactant
program's absent corpus. It was 109 when this section was written and has risen
four times: to 133 when the PROTAC panel grew to five campaigns at three seeds;
to 163 on 2026-12-14 when `benchmark_sample_efficiency` added thirty jobs; to
174 the same day with the surfactant program's eleven; and to **189 on
2026-12-15**, when the prior restructure added `cage_prior`'s three ZINC jobs
and a `transfer_arm` plus `generate_transfer` set to each of cage, battery and
surfactant, less the one that building the combined PROTAC corpus resolved. No rise is a regression, and each is a job that exists before the
data it reads.

**The design above was settled in a design review and the code has not caught
up.** Everything this document specifies about the eighteen experiments, the
three starting conventions, the target trios, the pooled ensemble oracles, the
active holdout, the third triage stack, the five benchmark tasks and the two
conditioning representations
is a decision, not a description. What exists is a **fifteen-experiment**
skeleton -- PROTAC 5, MG 4, battery 3, surfactant 2 and the benchmark -- with
the battery program restructured and the corpora curated. It said twelve until
2026-12-14 and the number had moved twice since. What is missing against the
twenty above is cage's three experiments, which have no directories at all, and
the two `conditional_esm2`. The list under *Not yet built* below is the gap, and
it is the work queue.

**Both containers are built and both run**, about 19 GiB each.
`container/graphinvent.def` builds the image from `uv.lock` and bakes in the
external tools; `slurm.container` renders the `apptainer exec` line in
`run.sbatch`; `GRAPHINVENT_TOOLS` points `src/metrics/_core.py`'s `TOOLS` at the
image's copy while the decomposition cache stays in the repository, because it is
output rather than an installed tool. Rendering was verified for both cluster
shapes and the tools override both ways. **Built on a GPU node on 2026-12-17 and
passing all seven self-test checks on 2026-12-18**, where
`scripts/cluster_selftest.sbatch` reported Python 3.13.18 on aarch64, torch
2.14.1+cu130 and CUDA 13.0 on a GH200 at capability 9.0, rdkit 2026.09.1, h5py
3.16.0 writing to project storage, xgboost 3.4.1 in its subprocess, a GGNN forward
and backward on the device, and `dev_zinc` preprocessed and trained end to end in
146 s. The 2026-12-17 run reported six of the seven, the seventh being the dataset
defect below. **The x86-64 image was built on
2026-12-16 and verified from a login node on 2026-12-17** -- possible for that half
and not for the other, because the login nodes are x86-64 -- reporting `x86_64`, a
CUDA-enabled torch, rdkit, h5py and numpy, and **RetroTAC and PROTAC-Splitter both
import inside it**, which no machine had checked before. What remains unverified is
whether they import under aarch64, which needs a GPU node to answer. See TODO 102.

**`cluster_selftest.py`'s check 7 failed on every clone until 2026-12-17**, and
the failure was the check's rather than the cluster's: it ran
`tutorial_unconditional/jobs/debug` alone, which reads
`dev_zinc/split_scaffold/train.h5`, while `*.h5` is gitignored — so the check
passed only on a machine that had already preprocessed `dev_zinc` and reported
`FileNotFoundError` on every fresh clone, which on a cluster reads as a broken
image or an unwritable filesystem. It runs `tutorial_preprocess/jobs/debug` first
now, which makes the check self-contained and exercises the HDF5 write it used to
assume. **Confirmed against the cluster rather than against a laptop on
2026-12-18**: check 7 passed on a GH200 node, from a clone that had never
preprocessed `dev_zinc`, in 146.3 s and writing two checkpoints.

**Sparse graph storage is built**, with the derived `block_size` and the `int16` node counters,
verified 2026-12-12 by the full suite on this machine. What is deliberately NOT done is the
model-side half: `SummationMPNN.forward` still takes a dense `[B, N, N, E]` tensor and converts it
to COO on arrival, and `Workflow.loss` still takes a densified target, so a mini-batch at
`max_n_nodes` 300 and `batch_size` 1000 still costs about 1.44 GB of VRAM for `edges` (1.81 GB on
the conditional path, which copies it into `edges_ext`) and 509 MB for the target. Those are VRAM,
not host RAM, and no GPU this project targets fails on them, which is why they are listed here
rather than fixed. The generators' own incremental dense `self.edges` buffer is the third piece and
is untouched.

**The three features this section used to list as unbuilt are built.** The
categorical conditional metrics with their two baselines, the whole-sample
component metrics in their two-denominator form, and per-job figures for all
five job types now have callers, tests and output.

**Every key this document specified as of 2026-10-19 is emitted by a code
path**, including `eval_oracle_top10_mean` and `top100_outside_domain_rate`,
which read `evaluation_oracle` and `surrogate_training_set` and record a
categorized null naming the key to set when an experiment declares neither.
`protac_goal_directed` and `protac_selectivity` declare both; the battery
experiments declare neither, so that claim does not extend to them.

**Keys this document has specified since are not emitted**: the `r4_*` and
`s_*` external-comparison keys, the ensemble-disagreement reward-hacking
detector that replaces the surrogate gap, and the battery triage stack's stage
rates.

What follows is what has not been *verified*, which is a different claim from
what has not been written.

**Not yet built.** The decisions are made; these are the gaps between this
document and the code, in dependency order.

- **The synthetic PROTAC library is downloaded and extractable, and it is no
  longer a corpus of its own.** `scripts/download_data.py --source
  protac_splitter` fetched the 223.6 MB Zenodo archive on 2026-12-15, and
  `tpddb-create-dataset.py --enumerated-zip` reads the `PROTAC SMILES` column of
  its `smiles/dataset-synthetic-*.csv` members straight out of the zip and
  merges them with the real degraders into `tpddb_protac_combined`. That
  narrowness matters: the archive also carries
  `smiles/dataset-curated-held-out.csv`, which is **real degraders the authors
  deliberately held out**, and matching on "has a PROTAC SMILES column" would
  pull it into the training corpus. `data/datasets/protac_enumerated/` is now
  dead except for `curated_parts.csv`. Its HDF5 at `max_n_nodes` 150 is
  **measured at about 7 GB**, and the `warhead_scaffold` decomposition over 1.3M
  molecules is by far the larger cost. That size is a measurement rather than an
  estimate, taken 2026-12-15 by preprocessing a seeded 2,000-molecule random
  sample of the corpus at cap 150: 77.7 subgraphs per molecule, 5.52 KB per
  molecule on disk, 73 bytes per stored row once gzipped. It replaces an
  estimate of 27-31 GB and then 30-35 GB, both roughly five times too high
  because neither accounted for the compression the datasets are created with.
  **Draw any such sample randomly**: the corpus is sorted by heavy-atom count,
  so taking the first N molecules measures the smallest ones and gave 20.7
  subgraphs per molecule on the first attempt.
- **The element-exclusion check exists**, at `_filters.py` in the
  `battery_solvent` branch: the `no_fluorine` stage rejects any molecule
  carrying an `F` atom and records its own pass rate. It is written there
  rather than in `property_window_rate`, whose registry is nine RDKit
  descriptors and which raises on anything else. The battery objective's
  `S_f,3` term still has no implementation of its own.
- **The third triage stack exists and stops part-way, loudly.**
  `battery_solvent` is the third entry in `TRIAGE_STAGES`, which is now
  selected by stack name rather than by the `bifunctional` boolean — a
  battery experiment used to set `bifunctional: false` and so run the
  drug-like stack in silence, where the MCF alerts reject the formates,
  formamides and acyclic acetals the solvent campaign searches for. Of its
  **four** stages two are computable, `no_fluorine` and the
  `synthesizability` gate added 2026-12-15, and two are not:
  `dielectric_constant` needs
  LF-MLR-DC-200's coefficients, published only as raster Figure S15, and
  `chelation_propensity` needs four conformer-averaged features at 50 ETKDG
  embeddings per molecule with no cached implementation. Both are in
  `_BATTERY_STAGE_BLOCKERS` and `triage` raises `MissingStage` naming them, so
  every battery `_filtered` metric is a categorized null rather than a number
  another dataset's stack produced.
- **`protac_goal_directed` now holds five campaigns at three seeds each** —
  fifteen `rl_*` jobs and fifteen matching `generate_*` samplers — closing
  the part of this gap that applied to it. The panel is SMARCA2, AR and KRAS,
  which this document's design already named and which had no jobs until
  2026-11-15, plus **BCL2L1 and PARP1**, added on request. `mg_goal_directed`,
  `protac_selectivity` and `battery_goal_directed` still hold one campaign
  each at three seeds. **The conditional panels were moved onto the settled
  targets on 2026-12-13** and no longer name the superseded ones:
  `protac_conditional` is SMARCA2 / AR / KRAS and `mg_conditional` is
  GSPT1 / VAV1 / CK1-alpha, both resolved through `target_symbol_map.tsv`, so a
  conditional class and a reward target name the same molecules. **Rebuilt
  2026-12-15 and again on Arrhenius 2026-12-17** against TPDdb merged with
  AutoTPD+: the degrader panel is **8,358** molecules (AR 4,671 / KRAS **2,719** /
  SMARCA2 968) with none dropped for multi-class annotation, and the glue panel is
  **2,262** (GSPT1 1,730 / CSNK1A1 **328** / VAV1 204) with 731 dropped. The 12-15
  pull gave 8,357 and 2,261; one KRAS degrader and one CK1-alpha glue arrived with
  the December AutoTPD+ snapshot, and nothing else in either panel moved. **Both
  databases are living, so these are a snapshot and not a constant** — the figure
  to trust is the one in the corpus's own `PROVENANCE.json`.

  **429 target strings across 4,561 degrader records resolve through no row of
  `target_symbol_map.tsv` and contribute no class**, led by ERbeta at 776 records,
  METTL14 and METTL3 at 349 each and HIF1A at 204. For the panel that is correct
  and not a gap: a molecule annotated only against ERbeta belongs in none of the
  three classes. It is recorded because it is a different behavior from the one
  this document asserts for LABEL selection, which raises on an unmapped string,
  and because those counts say what curating more of the map would buy. The glue
  side is nearly covered: 3 strings in 4 records.

  **One MG class now sits below the 300-molecule floor rather than two, and the
  maintainer ratified the exception on 2026-12-15**, so it is settled rather
  than open and is not to be reopened as a defect. CK1-alpha was 260 and is 328, lifted
  by the AutoTPD+ merge. VAV1 is 204 and stays, because it is the panel's
  POSITIVE CONTROL and the floor governs conditional claims rather than
  controls: a control's job is to fail loudly if the mechanism is broken, which
  needs separability and not count. Measured
  2026-12-15 by the committed `scripts/measure-mg-panel-separation.py`, VAV1
  shares **none of its 102 Murcko scaffolds** with either other class and sits
  at median maximum ECFP4 Tanimoto 0.356 and 0.329 from them, while GSPT1 and
  CK1-alpha sit at 0.456 and 0.534 of each other and share three scaffolds. So
  GSPT1 against CK1-alpha is the hard contrast and VAV1 is the control, which is
  what `mg_conditional/instructions.md` asserted from 2026-12-13 without
  measuring. VAV1 is additionally the only glue target whose two potency
  endpoints are measured on the same compounds, 49 of 49. **Its per-class
  numbers are still read against a denominator of 204 and are not a conditional
  result on their own.** This replaces the open question TODO 100 left.

  All five PROTAC campaigns share one reward, `pooled/pdc50.pickle`, with the
  target selected at scoring time by `assay_context.poi`; adding a target is a
  one-line nested override, because config layers merge recursively. A POI the
  fit never saw is refused rather than defaulted. **Read the within-target
  column, which is the only one that governs a fixed-POI campaign** — the
  overall warhead-scaffold-grouped R² of +0.454 is mostly between-target
  variance, worth nothing when the POI is fixed:

  | Target | within-target R² | RMSE | label SD | label rows | distinct compounds |
  |---|---|---|---|---|---|
  | BCL2L1 | +0.486 | 0.308 | 0.429 | 53 | 53 |
  | SMARCA2 | +0.390 | 0.664 | 0.850 | 241 | 186 |
  | PARP1 | +0.170 | 0.240 | 0.263 | 12 | 12 |
  | KRAS | +0.160 | 0.397 | 0.433 | 89 | 89 |
  | AR | +0.031 | 0.603 | 0.612 | 344 | 187 |

  **Every figure in that table is from a fit on TPDdb alone, with censored
  measurements dropped and replicates averaged however they disagreed. All three
  of those changed on 2026-12-18**, so the label-row column moves a long way and
  the R² values correspond to none of the new counts until the fits are re-run:

  | target | label rows then | now, merged | Dmax then | now |
  |---|---|---|---|---|
  | SMARCA2 | 241 | **388** | 208 | **316** |
  | AR | 344 | **604** | — | **639** |
  | KRAS | 89 | **233** | — | **124** |
  | BCL2L1 | 53 | **76** | 26 | **32** |
  | PARP1 | 12 | **33** | **0** | **12** |

  Three things moved together: AutoTPD+ is merged in before curation, censored
  rows are kept at the bound, and replicates spreading more than 1.0 pDC50 log
  unit or 0.30 Dmax are reconciled rather than averaged. **PARP1 Dmax exists at
  all only because of the merge.** Read the table as a record of the
  drop-censored fits, replace it wholesale after the refit, and do not mix a new
  count with an old R². `RUN.md` § C states the rule and the sensitivity check it
  requires.

  Median across all 18 targets is +0.095 and eight are no better than their
  own mean. **Data volume and fit quality are inverted across this panel**: AR
  has the most labeled compounds and the worst fit, and pooling does not
  rescue it (+0.031 pooled against +0.061 as a dedicated fit), so the
  constraint is the featurization and the potency surface rather than the
  measurement count. **PARP1's twelve compounds** are the same regime this
  document elsewhere says cannot support a per-target error estimate; it is
  wired as an exploratory arm. **All twelve are pDC50 and PARP1 has no Dmax at
  all**, measured 2026-12-18, so the target-by-endpoint grid is ragged and the
  composite reward has only one of its two halves there. BTK is the same shape
  — its pDC50 and Dmax compound sets are disjoint — and EGFR has two Dmax
  compounds. `tpddb-activity-labels.py` therefore **exits non-zero on a
  target-endpoint pair with no measurements** rather than writing a header-only
  table, and each `fit.sh` skips that pair and says which: an empty table used
  to surface as `train-surrogate.py`'s "No parseable molecules in the input",
  which names SMILES for a problem that is about coverage, and it took the other
  nine fits down with it. The `n` in `pooled/pdc50.log` is twice the
  label-row count, because `--augment-unspecified` copies every row naming a
  cell line with an `unspecified` reading, and those copies are not
  independent measurements.

  **BCL-xL is BCL2L1**, folded by `data/surrogates/target_symbol_map.tsv`;
  there is no separate BCL-xL campaign. **Neither target supports a molecular-
  glue campaign**: both return zero rows from the glue activity table for both
  endpoints, which is an absence of data rather than a modeling problem.
- **Battery cannot be pooled, and the entry that implies it should be is
  wrong.** Pooling means one model across targets with the target supplied as
  a one-hot input. Battery has no target: permittivity, donor number, redox
  potential, viscosity and melting point are properties of the molecule
  alone, with no POI, no E3 ligase and no cell line, so there is no axis to
  pool over and no indicator to set at scoring time. There is also nothing to
  fit: `data/raw/battslm/SolvFunc-87.csv` carries `DC_Pred`, `DN_Pred`,
  `HOMO_Pred` and `LUMO_Pred`, which are **outputs of the unreleased upstream
  models** rather than measurements, `KBS-409.csv` carries no property column
  at all, and `RX-392.csv` is not on disk. No `surrogate_battery_*` directory
  exists, `battery_goal_directed` declares no `oracles:` block, and its
  `instructions.md` says the oracle is unwritten. The analogue of pooling here
  would be one multi-task model over the five properties, which is a different
  construction and still needs the labels. "Three pooled ensemble oracles, one
  per program" should read as two.
- **The PROTAC pooled ensembles exist and are the reward.**
  `surrogate_protac_optimization/pooled/{pdc50,dmax}.pickle` are fitted across
  every target at once over the fingerprint plus one-hot POI, E3 ligase and
  cell line, and the target is selected at scoring time by `assay_context.poi`
  in the oracle block rather than baked into the artifact, so one pickle
  serves every campaign. Cell line carries an `unspecified` value the model is
  trained on, because a generated molecule has no assay context. A pooled fit
  whose target is not named is refused rather than defaulted to the modal
  training target. **MG is pooled the same way and every arm of it fails**: 117 pDC50
  rows over 10 canonical POIs and 188 Dmax rows over 8, giving scaffold-grouped
  R^2 +0.238 and +0.176 with four of five folds each, and POI-grouped -1.554
  and -0.032 with two of five. None is wired; `mg_goal_directed` scores on
  its chemotype-selectivity classifier instead, which now exists -- see the
  entry below. The glue Dmax label has a
  **negative** noise ceiling -- replicate disagreement 0.268 against a total
  spread of 0.226 -- so it carries no reproducible signal and is not a
  modeling problem. The per-target directories of both programs remain as
  diagnostics. Dmax is fitted and deliberately
  not combined into the reward; see that directory's `PERFORMANCE.md` for why,
  and read the within-target column there before trusting any pooled R^2.
- **The POI normalization this entry asked for exists**, at
  `data/surrogates/target_symbol_map.tsv`: **275** curated rows, resolving the
  AR alias family, the KRAS mutants, `BCL-xL`/`BCL2L1` and the composites,
  tagging non-human and ambiguous strings, and raising on an unmapped one.
  Label selection and fold grouping both resolve through it. It read 273 here
  against a file of 274 until 2026-12-18, when `ER&α` was added: that is upstream
  mojibake for `ERα` in TPD-2V51GW of the MG main table, whose own
  `Target ID` of `P31947/P03372` settles it as `SFN;ESR1` rather than leaving it
  to be guessed. **The raise found it** — the glue selectivity fit stopped there
  rather than grouping on a string nothing recognized, which is the file doing
  its job. The 88 that used
  to be quoted here was the raw-string count including TPDdb's `.`
  placeholder; the pooled pDC50 table holds **18** canonical POIs from 25 raw
  strings. **AutoTPD+ does not go through it**, since 2026-12-18: its
  `Degradation_Target_Gene` is already a canonical symbol, so a curated row still
  wins where one exists — keeping the two databases grouped together under one
  alias family — and otherwise the symbol stands for itself when it looks like an
  HGNC one. 285 of AutoTPD+'s 368 PROTAC genes are canonical and simply absent
  from this TPDdb-derived map, which is why routing them through it raised rather
  than resolving. The HGNC-shape guard is what still excludes `Cd274`, mouse
  capitalization for the ortholog of human CD274.
  For TPDdb it covers both the activity tables' `Target Symbols` and the MG
  main table's `Target Symbol`: an exact row always wins, and only a string
  with no row is decomposed on `;` and resolved component by component, which
  is the file's own rule 3 applied by code. That fall-back is what made the
  144 composite annotations of the MG main table reachable without curating
  each whole string, and an unmapped COMPONENT still raises. The three
  committed activity tables are byte-identical across the change. Cell lines
  are still only lowercased, and the E3 ligase column is still not
  normalized.
- **The MG chemotype-selectivity classifier is the reward for
  `mg_goal_directed`**, at
  `experiments/surrogate_mg_optimization/gspt1_selectivity.pickle`, **written by
  that directory's `fit.sh` and not carried in a clone** -- no pickle is, since
  2026-12-16. Its three `rl_gspt1` jobs named
  `data/surrogates/mg_gspt1_classifier_oracle.pickle`, which was on no disk and
  which no script wrote, so the campaign was unrunnable; the label builder is now
  `tpddb-activity-labels.py --endpoint selectivity`. The label is an
  ANNOTATION and not a measurement: 1 when the only protein TPDdb reports a
  molecule against is GSPT1, 0 otherwise, including the 1,084 molecules that
  degrade GSPT1 non-selectively. 1,342 positives over 5,981 molecules.
  Scaffold-grouped ROC-AUC 0.999 (SD 0.002), but a Murcko scaffold does not
  separate a congeneric series, so the number to read is the
  publication-grouped 0.946 (SD 0.061) -- and the **nine descriptors with no
  fingerprint reach 0.909**, because the GSPT1-selective molecules are
  systematically larger and more polar (TPSA 129 against 93, MW 558 against
  460). Drift to big polar molecules is therefore the predictable hack rather
  than a surprise, and `mg_goal_directed/experiment.yaml` now declares a
  `property_window` on the positive class's own range so it is measured.
  **At the operating point the margin is wider than the AUC makes it look**:
  at `success_threshold` 0.70 the fingerprint fit's out-of-fold precision is
  0.706 against the ablation's 0.405, with 95% intervals [0.471, 0.882] and
  [0.262, 0.548], which is why it is kept as the reward. **Those figures are
  per PUBLICATION and that is the only unit this label supports**: all 225
  publications in the table are single-class, so the 499 molecules called at
  0.70 are 17 observations and one patent is 48% of them. The per-molecule
  figures, 0.926 and 0.745, were quoted here until 2026-10-28 and are not
  estimates of anything. `success_threshold` is accordingly a stated choice
  rather than a derivation -- no threshold reaches 90% per-group precision --
  and `train-surrogate.py` prints the per-group table with its clustered
  interval for any grouped-CV classifier. Read
  `experiments/surrogate_mg_optimization/PERFORMANCE.md` first.
- **`benchmark_sample_efficiency` is built as configuration and cannot run
  yet.** Its `experiment.yaml`, `instructions.md` and all thirty job
  directories exist — five tasks at three seeds, each with its `rl_*` campaign
  and its `generate_best_agent_*` sampler — and `SklearnOracle` grew the
  `use_features` flag the DRD2 classifier needs, verified to reproduce the 2017
  folding bit-for-bit. Three things are missing, in dependency order.
  **The three classifier pickles are not on disk.** `tools/install.sh` fetches
  them to `tools/pmo-oracles/` and asserts each separates its own reference
  actives from inactives; that has run on no machine, so whether the artifacts
  unpickle under a modern scikit-learn is **unverified** and is the single
  biggest risk in this experiment. They were written around 2019 and the
  fallback — their own interpreter at a pinned scikit-learn, the pattern
  PROTAC-Splitter and RetroTAC already use — is specified in `tools/README.md`
  and not built. **`oracles.guacamol_bridge` does not exist**, so the
  `sitagliptin_mpo` and `deco_hop` jobs fail at construction, which is correct:
  `PythonOracle` imports its target when the job starts, and an RL campaign
  with no reward must not run. GuacaMol cannot be a project dependency — it
  requires `rdkit-pypi`, a different distribution from the `rdkit` this project
  uses, with no current macOS arm64 wheels — so it goes in its own interpreter
  and the bridge is a subprocess. **And the three ExCAPE-DB training subsets
  are not on disk**, so `top100_outside_domain_rate` is a categorized null for
  all five tasks.
- **The surfactant program is built as configuration; the corpus arrived on
  2026-12-18 and only the pCMC model is still pending.** Both experiments,
  their `instructions.md`, their job directories, the `surfactant` triage stack
  and `scripts/surfactant-create-dataset.py` exist, and the in-house corpus
  (1,510 molecules from SurfPro and SurfPro2) was built into
  `data/datasets/surfactant/` with a vocabulary strictly inside `prior_small`'s
  (see *The surfactant program* above), so `prior_small` is NOT blocked. Still
  missing: **the in-house pCMC model** at `data/surrogates/surfactant_pcmc.pickle`,
  with its transform bounds, without which `surfactant_goal_directed` refuses to
  start. Two numbers in `surfactant_transfer/experiment.yaml` remain marked to
  re-verify against the delivered corpus: `property_window`'s ceilings and the
  walltimes.
- **`evaluate_external_sample` is not implemented and neither
  `reinvent4_benchmark` nor `saturn_benchmark` exists**, so both external arms
  are specified and unrunnable. Saturn additionally needs its scoring patch.
  What this is no longer blocking: the four application programs, which as of
  2026-12-14 carry virtual screening alone and need nothing from either tool.
- **Neither `*_conditional_esm2` experiment exists**, and ESM-2 needs its own
  `conditioning.source`: `condition_dim` is bound to the count of named property
  columns by four separate validations, and five places decode the condition by
  thresholding at 0.5, so the categorical metric path needs rewriting.
- **`tools/README.md` now carries the battery assets, PiNet2 and ESM-2**, and
  RSE_Atlas with the four literature APIs under *Reserved, not installed*. The
  claim in [External tools](#external-tools) that the inventory covers the
  battery assets had been false, which was a bug by that section's own rule;
  the Batt-SLM entry records the split pin — `HEAD` for the files current at
  the tip, `f2fe0b0` for the two deleted from it — and names
  `scripts/download_data.py --source battslm` rather than `install.sh`, since
  they are data and need `git-lfs`.
- **`manuscript/experiment-plan.md` still describes the superseded grid in
  places**, and now says so at the top. Its experiment list and its heavy-atom
  size table were brought current on 2026-12-15; the rest of the file was not,
  and `PROGRAM.md` is the index to read instead.

**Decisions that are not mine to take.**

- **No ordering is expressed as a SLURM job dependency.** `config/slurm.sh.template`, `submit.py`
  and every rendered `run.sbatch` carry no `--dependency=afterok`, so the session table in `RUN.md`
  is prose and nothing stops a job being submitted before the job that writes its input finishes.
  *Recommendation:* add an `--after <jobid>` flag to `submit.py` that renders the dependency line.
  It is listed here rather than done because this document specifies `submit.py` as one positional
  argument and one optional flag, and widening that is an interface decision.
- **All three molecular glue oracles sit below the ~100-compound floor**, at 49,
  30 and 29 distinct labeled compounds for VAV1, GSPT1 and CK1α, and CK1α's 10
  pDC50 compounds will not support a per-target error estimate. Pooling across
  all 88 glue targets raises the training sets to 117 rows for pDC50 and 190 for
  Dmax, which is the reason the oracles are pooled. Whether that suffices
  depends on what merging MolGlue-DB adds, which is unmeasured. **This is about
  the ORACLE label sets and is still open.** The separate question of whether
  the glue CONDITIONAL panel may carry a class below the 300-molecule floor was
  decided on 2026-12-15 and is closed: VAV1 stays as the panel's positive
  control. Do not read one as the other.

**Blocked on something I cannot obtain.**

- **MolGlue-DB.** `https://www.molgluedb.com/` responds, and nothing in this
  repository fetches or references it; the only bioactivity source wired into
  `scripts/download_data.py` is TPDdb. It is the one input that could lift the
  glue oracles off the floor, and its overlap with TPDdb is unmeasured and is
  itself worth reporting. Merging rule, agreed in advance: geometric mean for
  replicate DC50 values, arithmetic mean for pDC50 and for Dmax, and anything
  whose replicates disagree sharply is raised rather than averaged.
- **DC-200, DN-218, VISC-664 and MP-4K, the molecule lists.** Four of the five
  property datasets the paper fits surrogates on are not in the public release.
  **Re-checked 2026-12-14 against the downloaded files, because the expectation
  that they are labelled subsets of Batt-SLM is a natural one and is wrong.**
  The three CSVs on disk carry these columns and no others:
  `SolvFunc-87.csv` and `Features-NoF.csv` have `DN_Pred (kcal/mol)` and
  `DC_Pred` for 87 and 46 molecules, and `KBS-409.csv` has `SAScore` and no
  property at all. **No file on disk has a viscosity column**, the donor-number
  and dielectric columns are `_Pred` — outputs of the unreleased models, not
  measurements — and 87 and 46 rows are not 218 and 200. `Batt-SLM.smi` is
  SMILES only. So the named datasets are subsets of Batt-SLM in the sense that
  their molecules are drawn from it, but **which molecules, and with what
  measured values, is what was not released**, and that is exactly the part a
  surrogate needs.
  Verified against the complete upstream file tree, 2026-10-25: of 39
  non-checkpoint files, the only experimental labels are `RX-392.csv` with 392
  rows of redox potentials and the fitted CPI coefficients. Dielectric constant
  and donor number appear only as 87 rows of `DC_Pred` and `DN_Pred` in
  `CPI/SolvFunc-87.csv` and `CPI/Input/Features.csv`, which are *outputs* of the
  unreleased models; viscosity and melting point appear nowhere. `Batt-SLM.smi`
  carries no property columns and `Batt-P30K.h5` has no dielectric, viscosity or
  melting-point field, so the labels are not recoverable from either. The SI
  (now on disk, see below) gives each dataset's size, model architecture and
  performance but not its molecules. One source is named: **MP-4K comes from the
  Bradley open melting-point dataset**, so it is reconstructible. DC-200 and
  VISC-664 are not traced to a source and must come from the authors or be
  curated from reference data with the substitution recorded.
- **The numeric coefficients of the dielectric-constant regression.** §2.5 of
  the SI specifies the architecture exactly — a linear fit of dielectric
  constant against squared dipole moment for molecules with a dipole ≤ 4.0 D,
  and an MLR-based ensemble predicting that linear coefficient above 4.0 D,
  together denoted LF-MLR-DC-200 — but the fitted values appear only in Figure
  S15, which is a raster plot. The architecture can be reimplemented; the
  published coefficients cannot be read off.

**The Supporting Information is on disk** at
`manuscript/nn6c06255_si_001.pdf`, and the main PDF is obtainable at
`research.chalmers.se/publication/553200`. This section previously recorded both
as unreachable. What the SI settles:

- **Batt-SLM's selection criteria and resampling procedure in full** (§1), so
  `scripts/battslm-create-dataset.py` can be written faithfully rather than by
  hand: elements H/C/N/O/F/P/S/Cl, 2 < heavy atoms < 17, MW < 600 Da, fewer than
  2 aromatic rings, charge-neutral and non-radical, no isotopic or isomeric
  SMILES, contains C and at least one O or N, aprotic (no O-H, N-H, S-H), and a
  minimum Tanimoto similarity to the 174-molecule F/P-holdout of 0.20.
- **PiNet2-P3's architecture (Table S1) and validation MAEs (Table S2)**:
  dipole moment 0.062 ± 0.002 D, HOMO 76.55 ± 1.74 meV, LUMO 53.62 ± 3.36 meV,
  EA 139.67 ± 6.46 meV, IP 81.72 ± 4.36 meV, averaged over three models.
- **The Figure 8 verification funnel, stage by stage** — see
  `experiments/battery_goal_directed/instructions.md`.

**PubChem-120K is real, and this section previously said it never existed.**
Figure S3 of the SI defines it: *"a control dataset, where 119,995 molecules
were uniformly sampled in terms of the number of heavy atoms from PubChem"*. So
the 119,995 that used to sit at `preprocess_pubchem120k/config.yaml:12` was not
unsourced after all — it is exactly the SI's number. What is true is that it is
a **chemical-space control** used for the comparison in Figures S3b and S3c, not
a prior training corpus: the paper's prior trains **directly on Batt-SLM**,
115,756 molecules, random split with a 5,000-molecule test set, and there is no
transfer-learning stage anywhere in it. **`battery_transfer` exists again as of
2026-12-15, and that is not a reversal of the reasoning above — it is what
preserves it.** The old `battery_transfer` was deleted because it reconstructed
a stage the source work does not have. The new one keeps that stage as the
*control*: `battery_transfer/jobs/scratch_control` is literally the job
`battery_prior/jobs/prior_battslm` was, training directly on Batt-SLM exactly as
the paper does, and `transfer_arm` is this project's own addition beside it. The
funnel is therefore reported from the arm that reproduces the publication, and
the comparison between the two arms is a separate claim. `battery_conditional`
and `battery_goal_directed` resume from `transfer_arm`. If the chemical-space
comparison is ever wanted, PubChem-120K's sampling procedure is now known.

**`battp30k` is built.** `scripts/battp30k-create-dataset.py` reads all 29,519
molecule groups of `data/raw/battslm/Batt-P30K.h5` — none unparseable,
multi-fragment, oversized or duplicated — and writes
`battp30k_dipole.smi` with SMILES and the dipole norm, plus
`battp30k_metadata.tsv` with all six DFT labels. Two files rather than one
because a preprocess job asserts exactly `condition_dim` property columns and
`battery_conditional` sets `condition_dim: 1`. Verified end to end: a
200-molecule subset preprocesses to a `condition_vector` of shape (1661, 1).
It writes **no `dc` column**, deliberately: the dielectric constant is reached
from the dipole through the LF-MLR-DC-200 regression whose coefficients are
published only as a raster figure, so a `dc` column would be fabricated. The
dipole here is also the single-conformer DFT value, not the
three-lowest-conformer average the published chain uses, and the two must not be
mixed in one table. The stale claim that the upstream file is a 134-byte Git LFS
pointer is gone from every file that carried it, checked 2026-12-17.

**`data/datasets/battslm/` has a builder now**, at
`scripts/battslm-create-dataset.py`, and it checks the delivered corpus against
every one of Batt-SLM's published selection criteria rather than trusting it.
Three fail. **29,484 molecules of 115,756 (25.5%) have a maximum Tanimoto to the
174-molecule F/P-holdout below the stated 0.20 floor** — either our fingerprint
differs from theirs or the criterion was applied before the heavy-atom
resampling that follows it in the SI's own description, and a quarter of the
prior corpus is not deleted on an ambiguous reading, so it is reported and kept.
The other two are enforced because their molecules are malformed rather than out
of scope: 21 carry redundant natural-abundance isotope labels (`[14N]`, `[16O]`,
`[12C]`) that survive canonicalization, so the same molecule with and without
the label canonicalizes to two strings and every novelty comparison against the
corpus would treat them as distinct; a disjoint 21 carry degenerate
fused-aromatic systems (`c1cc2oc1=2`) that parse and are not chemistry. The
corpus is 115,714 molecules.

**The battery tools are inventoried.** `tools/README.md` carries the Batt-SLM
repository assets with their split pin, PiNet2 — which
`battery_conditional/instructions.md` names as the predictor needed to measure
achieved dipole on generated molecules, and which is **not installed**, only its
loader scripts — and ESM-2 for the two `*_conditional_esm2` experiments that do
not exist yet. What is recorded is not the same as what is installed: three of
the four entries say "not installed, and no code reaches for it", which is the
inventory doing its job rather than a claim that the dependency is satisfied.
The assertion above that the inventory "covers PROTAC-Splitter, RetroTAC,
REINVENT4 and the battery assets" is now true; it was false until 2026-11-14,
and a dependency used but not recorded there is a bug by the rule in
[External tools](#external-tools).

**Unverifiable without the cluster — the arrival checklist.** Run these in this
order on Arrhenius before submitting anything. They are ordered by how early a
failure would waste the most time, and each says what the failure looks like,
because several of them fail as something other than themselves.

0. **That `apptainer build` works at all, TWICE**, since everything below
   happens inside an image and Arrhenius needs one per architecture — aarch64
   for the `gpu` partition, x86-64 for `cpu`. *The failure looks like:* a
   permission error from the build, if `--fakeroot` is not permitted, which the
   documentation does not say either way. `RUN.md` Step 3 names what to try and
   the native install to fall back to. **The aarch64 image was built on a GPU node
   on 2026-12-17 and runs**, which answers this for that half: the build is
   permitted and the definition is no longer documentation-derived where that
   image exercised it. **Both images are built**: x86-64 on 2026-12-16 and aarch64
   on 2026-12-17, each with `--fakeroot` and each about 19 GiB.
1. **The torch wheel, and this is the aarch64 question. Answered 2026-12-17: it
   is a CUDA build.** The self-test on a GH200 node reports `torch 2.14.1+cu130`,
   CUDA 13.0, driver 580.196.11 and the device at capability 9.0, so the
   assertion in `%post` and `%test` never fired and nothing had to be layered over
   the lock. The paragraph below is kept because it is what the assertion guards
   against and what to read if a rebuild ever stops there. On x86-64 the PyPI
   build `uv.lock` resolves is already a CUDA build and nothing is layered over
   the lock. On the GPU partition's aarch64 nodes that has historically not held
   — the wheel was CPU-only — so the assertion that `torch.version.cuda` is not
   `None`, in both `%post` and `%test`, is what decides. *The failure looks
   like:* a build that stops with that assertion, which is the good case and
   whose fix is the cu130 line in the comment above it; or, on the native route,
   which has no such assertion, a job that runs, produces correct metrics, and
   takes the CPU walltime. Inside a SLURM allocation an absent accelerator is
   fatal rather than a fallback, which is the second guard on the same failure.
   **A job landing on the default `cpu` partition presents the same way**, which
   is why `-p gpu` is always emitted.
2. **Whether the Lmod `module` function survives into the batch script.** It is
   a shell function, and a non-login shell does not have it. *The failure looks
   like:* a missing shared library three steps later, which reads as a build
   problem rather than a login-shell problem. The template asserts it in its
   first seconds, so this one fails loudly and early by design. **Arrhenius
   needs no module loads on the container route** — the documentation names no
   module for Apptainer and the Python environment is inside the image — so with
   `modules: []` the assertion is inert and nothing exercises it. The native
   route is where `GPU/buildenv-nvhpc/25.9-cu13.0` or `buildenv-intel/2025b-eb`
   would go, and GPU-prefixed modules load only on the GPU partition.
3. **RetroTAC and PROTAC-Splitter import under x86-64**, checked inside
   `$GI2_SIF_CPU` from a login node on 2026-12-17; **aarch64 is still open**,
   since a login node cannot run that image. Both are Python with compiled
   dependencies, and xgboost cannot initialize its OpenMP runtime under the dev
   machine's sandbox, so neither could be tested here at all; the image's
   `%test` checks that their interpreters exist, not that they import. *The failure looks like:* an import error in a subprocess whose
   stderr the metric layer reports as `MissingInput`, so `retrotac_*` and every
   `warhead_*` key record an explicit null with the reason and the job still
   completes. A sparse component table is the symptom to look for.
4. **REINVENT4's platform gating, and whether the three vendored classifiers
   unpickle.** REINVENT4 pins `torch==2.12.0`, which publishes wheels for
   `manylinux_2_28_aarch64` and `x86_64` and none for macOS arm64, so
   `tools/install.sh` installs it inside the image and skips it here with a
   message. *The failure looks like:* a baseline arm that silently never ran.
   The fairness conditions are asserted by `experiments/*_benchmark/submit_*.py`
   against the mirrored job's `results/config.resolved.yaml`, so what to check
   is that those assertions pass rather than that somebody read them. The
   classifiers are the sharper risk and they gate three of the five benchmark
   tasks: they are scikit-learn pickles from about 2019 and nothing has yet
   tried to load one. *The failure looks like:* either a loud unpickling error,
   which is the good case, or a model that loads and scores — which is the bad
   case, because a silently mis-restored tree ensemble returns plausible
   probabilities. The installer's assertion that each separates its own
   reference actives from inactives is what distinguishes the two, so run it and
   read it; a benchmark number from a classifier that failed that check is not
   a number. Both baselines and all five tasks are goal-directed only, so none
   of this blocks a program experiment.
5. **Every walltime and memory request.** They are now derived rather than
   guessed: `scripts/estimate-walltime.py` applies `RUN.md`'s procedure to the
   measured CPU per-unit costs and writes the number and its derivation into
   each job's config. **They are CPU extrapolations.** Training will finish well
   inside them on a GPU and generation will gain much less, because generation
   is a sequential autoregressive loop with a Python-level decode. *The failure
   looks like:* a job killed at 99%, which produces nothing but its last
   checkpoint. Twenty-one jobs could not be sized at all because their dataset
   is not built yet; re-run the script once it is.

Open defects are in `TODO.md`, which is the maintainer's log and is
deliberately gitignored rather than shipped: a clone does not have it. Append to
it; do not work from it without being asked. What a new person needs from it is
paraphrased in `TEAM.md`'s gotchas.
