# GraphINVENT2

A graph-based molecular generative model for 2D molecular generation. It extends the original
GraphINVENT with conditional generation, and keeps transfer learning and RL-guided optimization while
making both easier to use and more efficient.

This is a research codebase with one maintainer. It is not a library, a product or a framework.

**If you have just joined the project, read [TEAM.md](TEAM.md) first**, then run from
[RUN.md](RUN.md). TEAM.md says who runs which program, what a finished experiment looks like,
which number is the result for each experiment type, and what to do on your first day without a
cluster. RUN.md opens with a checklist that is the whole sequence in order, and nothing else here is
a runbook.

The rest answer different questions, and you need none of them to run a job:

| | |
|---|---|
| **[AGENTS.md](AGENTS.md)** | the specification. What the system is, what it guarantees, what every job type and every metric means |
| **[PROGRAM.md](PROGRAM.md)** | the index. One table across all five programs: prior, fine-tuning set, RL and conditional objective, evaluation, and which filters each one applies. Also the authority on the three-prior structure and the edge vocabulary |
| **[GLOSSARY.md](GLOSSARY.md)** | the vocabulary. Every domain term, from PROTAC and E3 ligase to dative bond and triage stack |
| **[manuscript/experiment-plan.md](manuscript/experiment-plan.md)** | the science. What we are running and why |
| **[CONTRIBUTING.md](CONTRIBUTING.md)** | the conventions. Code style and what to run before you commit. Nothing runs automatically on `git commit`: there is no formatter, no linter and no hook |
| **[tools/README.md](tools/README.md)** | the external dependencies. What each is, which metrics need it, its pin, and what records null without it |
| **[NOTICE](NOTICE)** | the third-party work this repository contains, ports or builds on, with licences and the citations each asks for |

The walkthroughs in [tutorials/](tutorials/) are one per job type, each runnable end to end on a
laptop CPU in a few minutes.

## What is being optimized

Five programs, each one chemistry with its own task corpus, its own size regime and its own
oracle. **All of them start from the same base corpus.** Since 2026-12-15 every prior trains on
ZINC250k and nothing else, and a program becomes itself at the transfer step; there are three
priors, differing only in `max_n_nodes`, because that key sets the width of every stored tensor and
one checkpoint cannot serve two size regimes.

| Program | Task molecules | Prior | Optimized toward | Triage stack | State |
|---|---|---|---|---|---|
| PROTAC | bifunctional degraders, 150 heavy atoms | `prior_medium` | predicted pDC50, per target | `bifunctional` | five campaigns, oracle fitted |
| molecular glue | glues, 75 | `prior_small` | GSPT1-selectivity classifier | `drug_like` | one campaign, oracle fitted |
| battery | electrolyte solvents, 75 | `prior_small` | permittivity, donor number | `battery_solvent` | **no oracle**: the labels are not in the public release |
| surfactant | amphiphiles, 75 | `prior_small` | in-house pCMC model | `surfactant` | **no corpus and no model**: both pending |
| coordination cage | organic and M₄L₆ cages, 440 | `prior_large` | — | `coordination_cage` | **no optimization stage**: prior and transfer only |

**The edge vocabulary is the same four features for every program** — SINGLE, DOUBLE, TRIPLE,
DATIVE — and that is what lets one prior serve the cage program at all: `use_dative_bonds` sets the
tensor width, so a prior trained without it could never be fine-tuned onto a metal-organic corpus.
Aromatic rings are stored in their Kekulé form.

**Read the State column before quoting a number.** Bold there marks what is missing, and three of the
five programs are missing something that stops a number coming out at all. Only PROTAC and molecular
glue have an oracle on disk, and `AGENTS.md` § Status is the authority on what exists versus what is
specified — this table is an index, not a claim that any of it has run.

Each program's `instructions.md` states what it claims, in what order its jobs run, and what it looks
like when it has gone wrong. **Virtual screening is every program's only baseline**: a generative
method that does not beat a random draw at matched oracle budget has demonstrated nothing.

**The comparison against REINVENT4 and Saturn is not inside any program.** It is one experiment,
`benchmark_sample_efficiency`, on five standard tasks — DRD2, JNK3, GSK3β, Sitagliptin MPO and Deco
Hop — following the PMO protocol of 10,000 oracle calls scored by `auc_top10`. A comparison on a
bespoke surrogate measures the surrogate.

## Install

Python 3.13. `pyproject.toml` and `uv.lock` are the single source of truth; nothing else declares a
dependency.

**On a cluster, build the container. That is the supported way to run there.**

```bash
apptainer build --fakeroot "$GI2_SIF_GPU" container/graphinvent.def   # in a job on the gpu partition
apptainer build --fakeroot "$GI2_SIF_CPU" container/graphinvent.def   # and one on the cpu partition
```

One definition, **two images on Arrhenius**, because its `gpu` partition is aarch64 and its `cpu` and
`fat` partitions are x86-64; `submit.py` picks between them per job. Each build also installs
PROTAC-Splitter, RetroTAC, REINVENT4 and GuacaMol in their own interpreters and downloads the
RetroTAC ensemble and the three benchmark classifiers, so a compute node needs no network. Images are
built per machine and never committed or copied, since the architecture decides which torch wheel is
correct inside. `container/graphinvent.def` says what is in them and why; `RUN.md` Step 3 is the
procedure, including why each build runs in a job rather than on a login node.

**On a laptop, a native environment**, because Apptainer does not run on macOS and a container cannot
reach MPS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv venv --python 3.13 .venv
source .venv/bin/activate
uv sync --frozen --extra metrics --extra surrogates
uv pip install -e . -e ".[dev]"
bash tools/install.sh              # PROTAC-Splitter, RetroTAC, REINVENT4, GuacaMol, MCF data
```

This is also the fallback if a cluster refuses an unprivileged image build. It installs exactly the
lock. On x86-64 — a laptop, or Arrhenius' `cpu` partition — the PyPI torch wheel is already a CUDA
build and nothing is layered over it; whether the aarch64 wheel is one too is unverified, and the
image's `%post` assertion is what settles it there. This route carries no such assertion, so a wrong
wheel here runs at CPU speed instead of failing. `RUN.md` Step 3 has the check.

Every external tool that is not a plain install is inventoried in
[tools/README.md](tools/README.md), including this image.

## Run a job

```bash
python submit.py experiments/<experiment>/jobs/<job>            # local
python submit.py experiments/<experiment>/jobs/<job> --slurm    # submit to SLURM
```

One positional argument, one optional flag. The runner is a command-line choice and never a config
key, so the same job directory runs on a laptop and on a cluster unchanged. Run from the repository
root.

Every run lives in an experiment directory and writes nothing outside one:

```
experiments/<experiment>/
    experiment.yaml      settings shared by all jobs here
    instructions.md      what this experiment claims and in what order its jobs run
    results/             cross-job aggregates: aggregate.json and report.html over seeds
    jobs/<job>/
        config.yaml      this job's settings
        run.sbatch       rendered from the one SLURM template
        results/         metrics.json, molecules.smi, report.html
        checkpoints/     model state
        logs/            stdout, stderr, convergence.log, tensorboard
```

Configuration is three layers merged key by key, later winning: `config/defaults.yaml`, then the
experiment's `experiment.yaml`, then the job's `config.yaml`. Omitting a key *is* inheriting it. The
merged result is written to the job's `results/config.resolved.yaml`, so every run records what it
ran with.

## Five job types

| job_type | What it does |
|---|---|
| `preprocess` | SMILES file to training-ready HDF5, and the three data splits |
| `unconditional` | train a generative model; transfer learning is this with `resume_from` set |
| `conditional` | train a model that conditions on property values or a class label |
| `goal_directed` | optimize a trained model toward an oracle with policy-gradient RL |
| `generate` | sample molecules from a checkpoint and evaluate them |

## Build the data

```bash
python scripts/download_data.py                       # all sources, checksummed, idempotent
python scripts/zinc-create-dataset.py --output data/datasets/zinc250k
python scripts/tpddb-create-dataset.py --modality protac --output data/datasets/tpddb_protac
python scripts/surfactant-create-dataset.py --input <in-house file> --output data/datasets/surfactant
```

Raw downloads are not committed; their manifests are, so every number is traceable to a dated
snapshot. `scripts/` also holds the activity-label parser, the surrogate trainer, the screening
baseline and the cross-seed aggregator. Each prints what it did and writes its own provenance,
including the RDKit version it ran under — the canonical SMILES a corpus is keyed on is RDKit's, so a
rebuild under another release can differ in stereo-bond notation while holding the same molecules.

Two pre-flights run over whatever is built, and both are worth reading before a preprocess job:

```bash
python scripts/check-kekulization.py      # gates: the edge vocabulary has no aromatic channel
python scripts/check-stereochemistry.py   # reports: how much stereochemistry the graph discards
```

The second is not a pass or a failure. `use_chirality` is false, so the model cannot represent the
stereochemistry 63% of ZINC250k carries, and stereoisomers of one molecule are one graph — that is a
modeling decision, and the script is what keeps it from being taken by default.

## Check what you changed

```bash
pytest                                      # the test suite
python scripts/check-experiments.py         # every job config resolves, every input exists
python scripts/estimate-walltime.py         # the derived walltime per job
python manuscript/check-manuscript.py       # the manuscript's mechanical checks
```

## Results

Metrics go to `results/metrics.json` as `{schema_version, run, metrics, unavailable}`, with the
`metrics` block flat and keyed exactly as `AGENTS.md` tabulates. A null always carries a reason and a
category, so a missing number can be told from an undefined one. `results/report.html` renders the
same file and opens offline.

Across seeds, `scripts/aggregate-seeds.py` writes `experiments/<experiment>/results/aggregate.json`
and a matching report. Nothing reported should come from a single seed.

## Citing

GraphINVENT2 builds on GraphINVENT: Mercado et al., *Mach. Learn.: Sci. Technol.* 2:025023 (2021),
and the RL formulation of Atance et al., *J. Chem. Inf. Model.* 62:4863 (2022).
