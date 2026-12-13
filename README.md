# GraphINVENT2

A graph-based molecular generative model for 2D molecular generation. It extends the original
GraphINVENT with conditional generation, and keeps transfer learning and RL-guided optimization while
making both easier to use and more efficient.

This is a research codebase with one maintainer. It is not a library, a product or a framework.

**If you have just joined the project, read [TEAM.md](TEAM.md) first**, then run from
**[RUN.md](RUN.md)**. TEAM.md says who runs which program, what a finished experiment looks like,
which number is the result for each experiment type, and what to do on your first day without a
cluster. RUN.md opens with a checklist that is the whole sequence in order, and nothing else here is
a runbook.

The rest answer different questions, and you need none of them to run a job:

| | |
|---|---|
| **[CLAUDE.md](CLAUDE.md)** | the specification. What the system is, what it guarantees, what every job type and every metric means |
| **[GLOSSARY.md](GLOSSARY.md)** | the vocabulary. Every domain term, from PROTAC and E3 ligase to dative bond and triage stack |
| **[manuscript/experiment-plan.md](manuscript/experiment-plan.md)** | the science. What we are running and why |
| **[CONTRIBUTING.md](CONTRIBUTING.md)** | the conventions. Code style, what the hooks do, and what to run before you commit |
| **[tools/README.md](tools/README.md)** | the external dependencies. What each is, which metrics need it, its pin, and what records null without it |

The walkthroughs in **[tutorials/](tutorials/)** are one per job type, each runnable end to end on a
laptop CPU in a few minutes.

## Install

Python 3.13. `pyproject.toml` and `uv.lock` are the single source of truth; nothing else declares a
dependency.

**On a cluster, build the container. That is the supported way to run there.**

```bash
apptainer build graphinvent.sif container/graphinvent.def
```

One command on a login node, and it also installs PROTAC-Splitter, RetroTAC and REINVENT4 and
downloads the RetroTAC ensemble, so a compute node needs no network. Then set `slurm.container` to
the `.sif` and every submitted job runs inside it. The image is built per machine and is never
committed or copied between clusters: which torch wheel is correct inside it depends on the
architecture it was built on. `container/graphinvent.def` says what is in it and why; `RUN.md` Step 3
is the procedure.

**On a laptop, a native environment**, because Apptainer does not run on macOS and a container cannot
reach MPS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv venv --python 3.13 .venv
source .venv/bin/activate
uv sync --frozen --extra metrics --extra surrogates
uv pip install -e . -e ".[dev]"
bash tools/install.sh              # PROTAC-Splitter, RetroTAC, REINVENT4 and the MCF data
```

This is also the fallback if a cluster refuses an unprivileged image build. On Linux aarch64 the
CUDA wheel then goes on top of the locked one, because the locked resolution is the CPU-only build
there; `RUN.md` Step 3 has the line and the check that it worked.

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
```

Raw downloads are not committed; their manifests are, so every number is traceable to a dated
snapshot. `scripts/` also holds the activity-label parser, the surrogate trainer, the screening
baseline and the cross-seed aggregator. Each prints what it did and writes its own provenance.

## Check what you changed

```bash
pytest                                      # the test suite
ruff check . && ruff format --check .
python scripts/check-experiments.py         # every job config resolves, every input exists
python scripts/estimate-walltime.py         # the derived walltime and memory per job
python manuscript/check-manuscript.py       # the manuscript's mechanical checks
```

## Results

Metrics go to `results/metrics.json` as `{schema_version, run, metrics, unavailable}`, with the
`metrics` block flat and keyed exactly as `CLAUDE.md` tabulates. A null always carries a reason and a
category, so a missing number can be told from an undefined one. `results/report.html` renders the
same file and opens offline.

Across seeds, `scripts/aggregate-seeds.py` writes `experiments/<experiment>/results/aggregate.json`
and a matching report. Nothing reported should come from a single seed.

## Citing

GraphINVENT2 builds on GraphINVENT: Mercado et al., *Mach. Learn.: Sci. Technol.* 2:025023 (2021),
and the RL formulation of Atance et al., *J. Chem. Inf. Model.* 62:4863 (2022).
