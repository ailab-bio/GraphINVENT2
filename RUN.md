# RUN.md

**This is the file to follow. The checklist below is the whole sequence; everything after it is reference you
read only when a step needs explaining or something goes wrong.**

Three other documents exist and none of them is a runbook: `CLAUDE.md` is the specification, which says what a
metric means; `manuscript/experiment-plan.md` is the science, which says why an experiment exists; and each
`experiments/<name>/instructions.md` says what that one experiment claims and how to read its output. You do not
need any of them to run jobs.

---

# THE CHECKLIST

Work down it. Each line is one thing to do, in order; where two lines are marked **(parallel)** they do not
depend on each other. The **detail** column points at the section further down that explains the step.

## A. Get the cluster working (once, about an hour of your attention)

**Read [Storage](#storage-three-areas-and-only-one-is-yours-to-fill) before A1.** Berzelius has three
storage areas, one 20 GB, and putting the clone or the image in the wrong one fails hours later on a
quota rather than immediately.

| | Do this | Done when | Detail |
|---|---|---|---|
| A1 | Log in; find your account and your project directory | `projinfo` and `ls /proj` each print something, and they **differ** | [Step 1](#step-1-log-in-and-record-your-project) |
| A2 | Put `BZ_PROJECT` and `BZ_PROJECT_DIR` in `~/.bashrc` | `echo "$BZ_PROJECT $BZ_PROJECT_DIR"` prints two different non-empty strings | [Step 2](#step-2-put-the-two-project-values-in-your-shell) |
| A3 | Clone into `/proj`, then `source scripts/cluster-env.sh` | it prints `cluster-env: ready` and five paths, all under `/proj` | [Step 3](#step-3-clone-into-the-project-filesystem) |
| A4 | **Build the Apptainer image, inside an interactive job** | `apptainer run --nv "$PROJ_SIF" -c "import torch; print(torch.version.cuda)"` prints a version, not `None` | [Step 4](#step-4-build-the-environment) |
| A5 | **Nothing to edit** — confirm `$BZ_PROJECT` and `$PROJ_SIF` reached the rendered script | `run.sbatch` carries `#SBATCH -A <your account>` and an `apptainer exec` line | [Step 6](#step-6-check-the-account-and-image-reached-the-config) |
| A6 | Submit the self-test | it reports CUDA true and `/proj` writable from inside the image | [Step 5](#step-5-submit-the-self-test) |
| A7 | Run one tutorial job through SLURM | a `metrics.json` appears | [Step 7](#step-7-run-one-development-job-through-slurm) |
| A8 | **Measure one epoch on the GPU** and update the anchors | `scripts/estimate-walltime.py` numbers come from your hardware | [Step 8](#step-8-measure-one-epoch-on-the-gpu-before-trusting-any-walltime) |

**A4 is on a compute node, not a login node**, which is what NSC documents. Step 4 has the two
paste-safe blocks; `interactive` replaces your shell, so it cannot share a block with the build.

**Do not skip A8.** Every walltime in the repository is a laptop-CPU extrapolation until you do.
Berzelius caps a job at **72 hours** and `submit.py` now refuses to render anything longer, so an
over-cap job fails locally with an explanation rather than being rejected by `sbatch` after its
preprocess job has already run.

**A4 replaces four steps that used to be separate**, and that is the reason the container is the
default: the image build runs `tools/install.sh`, and it downloads the **1.5 GB** `ailab-bio/RetroTAC`
ensemble while it still has a network. A compute node with no outbound network cannot fetch that
mid-job, and before the image that meant warming a cache on the login node and remembering to.

One thing the build cannot do for you. **`QUALITY_RETROTAC_MIN` is not calibrated.** Its 0.30 was set
so that `retrotac >= 0.30` passed 94.0% of `manuscript/evidence/splitter_sample_500.smi` -- a file
your clone does NOT have, since `manuscript/` is gitignored in full, so ask for it or redraw and
record the redraw -- under the
single-GNN model the published ensemble replaced on 2026-11-14. Re-measure the pass rate on the
ensemble and either confirm 0.30 or move it, recording which in `src/metrics/_budget.py`. Until then
no bifunctional `quality_filtered_top10_mean` or triage rate should be reported. It has to happen on
the cluster: xgboost cannot initialize its OpenMP runtime under the dev machine's sandbox, so the
splitter and the ensemble are both untested there.

## B. Get the data and check it will preprocess (about two hours, mostly waiting)

| | Do this | Done when | Detail |
|---|---|---|---|
| B1 | `python scripts/download_data.py --source tpddb --source autotpd --source zinc --source battslm --source protac_splitter` | a `MANIFEST.json` in each `data/raw/*` | [Step 2.2](#step-22-the-downloads) |
| B2 | Build the corpora (commands below) | the row counts below match | [Step 2.3](#step-23-build-the-degrader-datasets) |
| B3 | Re-render the sbatch scripts with cluster paths | `run.sbatch` files carry your project path | [Step 2.1](#step-21-re-render-every-sbatch-with-cluster-paths) |
| B4 | **Kekulize every corpus as a pre-flight** (command below) | 0 failures on each, or you know which molecules to drop | [B4 below](#b4-the-kekulization-pre-flight) |
| B5 | `python scripts/check-experiments.py` | far fewer "RESOLVE FAILED" lines than before B2, and **`0 inputs a job names that do not exist`** | — |

**Re-pull AutoTPD+ immediately before B2 and do not reuse a cached copy.** It is a
*living* database that Yaochen updates monthly; two pulls hours apart on
2026-12-15 returned different files, different sha256 and different row counts
(MG 856 → 869, PROTAC 6,766 → 6,929). The `MANIFEST.json` is the only record of
which release a corpus was built from, and it **is** committed while the raw
files are not.

### B2: the build commands

```bash
# ZINC250k, THE CORPUS ALL THREE PRIORS TRAIN ON. Do this one first: without it
# every job in section D fails on a missing `smiles_file`, and that is three
# preprocess jobs and three multi-day training runs.
#
# The output FILENAME is derived from the directory name, so the directory has
# to be `zinc250k` exactly -- that is what `prior_small`, `protac_prior` and
# `cage_prior` all name as `data/datasets/zinc250k/zinc250k.smi`.
#
# The raw release is a CSV whose SMILES field is double-quoted and contains a
# newline inside the quotes, so each record spans two physical lines; pointing a
# preprocess job at the CSV makes it read a leading `"` as part of the first
# molecule and fail on line 1. This script is the one place that is parsed.
python scripts/zinc-create-dataset.py --output data/datasets/zinc250k
# Expect: 249455 usable, 0 unparseable, 0 multi-fragment, 0 over the size cap.

# The PROTAC task corpus: real degraders AND the enumerated recombinant library,
# merged into ONE corpus and deduplicated on canonical SMILES. This is what the
# single transfer stage trains on.
python scripts/tpddb-create-dataset.py --modality protac \
    --max-heavy-atoms 150 \
    --enumerated-zip data/raw/protac_splitter/Datasets.zip \
    --output data/datasets/tpddb_protac_combined/

# The real degraders alone. Still needed: the conditional, goal-directed and
# selectivity experiments all read it.
python scripts/tpddb-create-dataset.py --modality protac \
    --max-heavy-atoms 150 --output data/datasets/tpddb_protac/

# The glue task corpus.
python scripts/tpddb-create-dataset.py --modality glue \
    --max-heavy-atoms 75 --output data/datasets/tpddb_glue/

# The two CONDITIONAL corpora, which are different datasets and not a flag on
# the ones above: the class columns change the HDF5.
python scripts/tpddb-create-dataset.py --modality protac --max-heavy-atoms 150 \
    --conditioning-classes SMARCA2,AR,KRAS \
    --output data/datasets/tpddb_protac_cond/
python scripts/tpddb-create-dataset.py --modality glue --max-heavy-atoms 75 \
    --conditioning-classes GSPT1,VAV1,CSNK1A1 \
    --output data/datasets/tpddb_glue_cond/

# Battery and cages.
python scripts/battslm-create-dataset.py
python scripts/battp30k-create-dataset.py
```

**`--max-heavy-atoms` is set to the program's `max_n_nodes` on purpose.** It
makes the corpus and the model's cap agree, so an oversized molecule is excluded
by the *builder* — with the count in `PROVENANCE.json` — rather than silently
inside a preprocess run. Measured on the 2026-12-15 pull:

| corpus | molecules | heavy atoms | excluded by the cap |
|---|---|---|---|
| `zinc250k` | **249,455** | 6–38 | none; no cap is applied |
| `tpddb_protac` (real only) | **23,276** | 3–141 | **4**, at 151–193 |
| `tpddb_glue` | **5,523** | 13–71 | none |
| `tpddb_protac_combined` | ~1.32M | 3–141 | the same 4 |

The four excluded PROTACs are real published degraders rather than extraction
artifacts. Excluding them is a stated cost of the cap, not a claim they are wrong.

### B4: the kekulization pre-flight

**Run this before submitting any preprocess job.** The edge vocabulary is
SINGLE / DOUBLE / TRIPLE / DATIVE as of 2026-12-15 — four features, no aromatic
channel — so preprocessing kekulizes every molecule, and a molecule RDKit cannot
kekulize raises and stops the whole run. Finding that out 40 hours into a 1.3M
molecule job is the failure this step exists to prevent.

```bash
.venv/bin/python - <<'EOF'
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
corpora = {
    "zinc250k": "data/datasets/zinc250k/zinc250k.smi",
    "tpddb_glue": "data/datasets/tpddb_glue/tpddb_glue.smi",
    "tpddb_protac": "data/datasets/tpddb_protac/tpddb_protac.smi",
    "tpddb_protac_combined": "data/datasets/tpddb_protac_combined/tpddb_protac_combined.smi",
    "battslm": "data/datasets/battslm/battslm.smi",
    "cage_organic": "data/datasets/cage_organic/cage_organic.smi",
}
for name, path in corpora.items():
    bad, n = [], 0
    try:
        handle = open(path)
    except FileNotFoundError:
        print(f"{name:<24} not built"); continue
    with handle:
        for line in handle:
            smi = line.split()[0].strip() if line.split() else ""
            if not smi or smi.upper() == "SMILES":
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            n += 1
            try:
                Chem.Kekulize(mol, clearAromaticFlags=True)
            except Exception:
                bad.append(smi)
    print(f"{name:<24} {n:>9} parsed, {len(bad):>5} cannot kekulize")
    for smi in bad[:5]:
        print(f"    {smi}")
EOF
```

**Expected: 0 failures everywhere.** ZINC250k was measured at 1500/1500 with
zero failures; the other corpora were queued and the measuring jobs were killed
by memory pressure before reporting, so **they are genuinely unmeasured** and
this is the step that measures them. If a corpus reports failures, drop those
molecules from it and rebuild — a molecule RDKit cannot kekulize is almost
always a valence-broken extraction artifact. Setting `use_aromatic_bonds: true`
for one dataset is the other option and it is a bad one: it widens
`n_edge_features` to 5 and makes that dataset's checkpoints incompatible with
every other dataset's, which breaks the shared-prior structure entirely.

## C. The kill point (45 minutes, and it can end the program)

| | Do this | Done when | Detail |
|---|---|---|---|
| C1 | `bash experiments/surrogate_protac_optimization/fit.sh` | held-out R² printed for pDC50 and Dmax, three targets | [Step 2.4](#step-24-fit-the-protac-surrogates-which-is-a-kill-point) |
| C2 | `bash experiments/surrogate_protac_evaluation/fit.sh` | same, on all data | same |
| C3 | Read the R² against the mean-prediction baseline | **you have decided whether to continue** | `experiments/surrogate_protac_optimization/instructions.md` |

**If C3 fails, `protac_goal_directed` and `protac_selectivity` do not run.** That is a result, and it gets
reported rather than retried.

C is independent of D and E. It gates the optimization campaigns only, so start
it whenever and do not let it hold up the priors.

## D. Train the three priors (days of wall clock, minutes of yours)

**There are three priors, and every one of them trains on ZINC250k.** They differ
only in `max_n_nodes`, and a program becomes itself at the transfer step. See
`PROGRAM.md` § "The prior structure" for why, and for the four costs it incurs.

| | Submit | `dataset_dir` | cap | Serves |
|---|---|---|---|---|
| D1 | `prior_small/jobs/preprocess_zinc`, then `prior_small/jobs/prior_zinc` | `zinc250k_n75` | 75 | glue, battery, surfactant, the benchmark |
| D2 | `protac_prior/jobs/preprocess_zinc`, then `protac_prior/jobs/prior_zinc` | `zinc250k_n150` | 150 | PROTAC |
| D3 | `cage_prior/jobs/preprocess_zinc`, then `cage_prior/jobs/prior_zinc` | `zinc250k_n440` | 440 | coordination cage |

The three rows are **independent of each other** and can run at once. Within a
row the preprocess job must finish before the training job starts.

**Three preprocess runs of one corpus is not a mistake.** `max_n_nodes` sets the
width of every stored tensor, so one split set cannot serve two caps; the three
write to three `dataset_dir`s and share one `smiles_file`. Pointing two of them
at one directory **raises** rather than corrupting it, because `max_n_nodes` is
in `Workflow.SPLIT_IDENTITY_KEYS`. `data/datasets/zinc250k_n75/SOURCES.md`
carries this.

**D1 has a blocker you must decide about before submitting it.**
`prior_small/jobs/preprocess_zinc` names three corpora in `extra_dataset` —
the glue corpus, Batt-SLM and **the surfactant corpus, which has not arrived**.
That list is what gives the prior and its three task models one feature
vocabulary, and the surfactant corpus is the only one in the project whose
`formal_charge` vocabulary carries −1 and +1. So:

- **Wait for the corpus** if you can. Building without it yields a checkpoint
  `surfactant_transfer` structurally cannot load.
- **Or drop the entry and accept a rebuild.** The glue and battery programs then
  work immediately and the prior run has to be repeated once the surfactant
  corpus lands.

There is no third option: the vocabulary is baked into the checkpoint.

**D1 is also the one job with no walltime headroom, and you should know that
before you submit it.** `prior_small/jobs/prior_zinc` asks for **72:00:00**,
which is exactly Berzelius' documented maximum, so there is nothing to raise it
to. The other two ask for 48 hours. All three are **laptop-CPU extrapolations**
until A8 replaces the anchors — the CPU estimate for this job is about 128 hours,
which is where that number in the walltime table comes from, and a GPU is
expected to come in far under the 72 asked for. Expected is not measured.

So if A8's measurement says 40 epochs at cap 75 will not fit in 72 hours, the
remedy is not a longer job. It is one of:

- **Let it be killed and resubmit it.** A training job writes
  `model_restart_<epoch>.pth` every epoch, so a kill at the wall costs **at most
  one epoch**. Set `restart: true` in the job's config and resubmit; it finds
  its own state, including the optimizer and the learning-rate schedule. This is
  the ordinary remedy and it needs no config surgery —
  [What survives a walltime kill](#what-survives-a-walltime-kill) is the table
  of what each job type recovers. Note that `restart: true` is the key for
  resuming *this* job; `resume_from` is a different thing, naming *another*
  experiment's checkpoint for transfer learning.
- **A larger batch size**, if [the tuning
  procedure](#the-batch-size-tuning-procedure) shows headroom on a 40 GB card.

Nothing orders the resubmission for you. There is no `--dependency` flag in
`submit.py`, so a chained run is submitted by hand once the previous one lands,
and the same applies to the preprocess-then-train pair in every row above.

## E. The first real test: the PROTAC transfer-learning program

**Do this before anything else downstream.** It is the shortest path from a
trained prior to a number that means something, it exercises the whole chain —
preprocess, transfer, control, sample, report — and it is the program whose
restructure is newest and therefore least proven.

| | Submit | Waits on | Note |
|---|---|---|---|
| E1 | `protac_transfer/jobs/preprocess_combined` | B2, B4 | **Start this first; it is the long pole of the whole run.** |
| E2 | `protac_transfer/jobs/scratch_control` | E1 | needs no prior |
| E3 | `protac_transfer/jobs/transfer_arm` | E1 **and** D2 | |
| E4 | `protac_transfer/jobs/generate_transfer`, `generate_scratch` | E2, E3 | **these produce the reported numbers** |
| E5 | `python scripts/aggregate-seeds.py experiments/protac_transfer` | E4 | |

**E1 is measured in days, not hours, and you should submit it before you submit
anything in D.** `split_type: warhead_scaffold` decomposes **every molecule in
the corpus** with PROTAC-Splitter to group it by warhead scaffold — decomposition
is not only a metric — and the corpus is now ~1.32M molecules rather than 23,276,
because the enumerated library is merged into it. At the `xgboost` splitter's
0.143 s per molecule that is tens of hours even across the 8 interpreters
`metrics._components.splitter_workers()` uses. The on-disk cache at
`tools/splitter-cache/` is keyed by splitter model and holds `adaptive.json`
with 2,933 entries and **no `xgboost.json`**, so it starts cold. Submit it, let
the cache fill, and do not re-run it casually.

`protac_conditional` uses `split_type: scaffold` and is unaffected, as are MG,
battery and cage, which are not bifunctional.

**What "it worked" looks like.** `transfer_arm` reaches a lower validation loss
in fewer epochs than `scratch_control`, and its `generate_transfer` sample has a
heavy-atom distribution overlapping the degrader corpus's rather than ZINC's.
**What a real negative looks like:** both arms converge to the same loss in the
same number of epochs. That is a reportable result about transferring from a
38-heavy-atom prior onto a 141-heavy-atom corpus, not a bug — and it is a live
possibility, because the base:task ratio is now inverted at 0.19 : 1.

## F. Everything else (submit once E has reported)

| | Submit | Jobs | Waits on |
|---|---|---|---|
| F1 | the remaining preprocess jobs | `*/jobs/preprocess_*` | B2 |
| F2 | the four other transfer pairs **(parallel)** | each `{mg,battery,surfactant,cage}_transfer/jobs/transfer_arm` **and** `scratch_control` | D for the arm, F1 for the control |
| F3 | the conditional models **(parallel)** | the three `*_conditional/jobs/train` | F1 |
| F4 | the optimization campaigns | **`mg_goal_directed/jobs/rl_gspt1`** is the one that runs today. `protac_goal_directed/jobs/rl_smarca2` needs E and C3. `protac_selectivity/jobs/rl_selectivity` and `battery_goal_directed/jobs/rl_nonf_lowdc` are blocked on artifacts nothing writes — see below | C3, F2 |
| F5 | the benchmark campaigns, **15 jobs**, five standard tasks at three seeds | `benchmark_sample_efficiency/jobs/rl_*`. Blocked: three tasks need the vendored classifiers verified by `tools/install.sh`, two need `oracles.guacamol_bridge`, which is unwritten. They resume from `prior_small/jobs/prior_zinc`, not from a prior of their own | D1 |

`scratch_control` is the from-scratch control and does **not** wait on a prior.
Submitting it alongside the preprocess jobs is fine and saves a day.

**For battery and surfactant the `scratch_control` IS the published procedure.**
The source work for battery trains directly on Batt-SLM with no transfer stage,
so that arm is the reproduction and `transfer_arm` is this project's addition.
Report the funnel from the control; report the comparison separately.

## G. Sample and report (an hour of yours, hours of wall clock)

| | Do this | Jobs |
|---|---|---|
| G1 | Submit every remaining sampling job | `*/jobs/generate_*` |
| G2 | Run the screening baselines. Not jobs: a random draw plus surrogate calls, so no allocation is needed | `python scripts/screen-library.py experiments/<exp>/jobs/<rl_job> --library <name>`, then set that job's `screening_baseline_results` to the `results/screening_<name>.json` it wrote |
| G3 | Aggregate across seeds, per experiment | `python scripts/aggregate-seeds.py experiments/<name>` |
| G4 | Open `experiments/<name>/results/report.html` | — |

Nothing is reported from a training job. Each experiment's `instructions.md` names the sampling job that
produces its numbers.

## What is NOT in this checklist, and why

*Re-checked against the tree on 2026-12-15.*

| | Why it is absent |
|---|---|
| the REINVENT4 and Saturn baselines | they are not jobs and `submit.py` cannot run them. They live in `experiments/reinvent4_benchmark` and `experiments/saturn_benchmark`, **neither of which exists yet**, are launched by their own `submit_*.py` with those tools' config structures, and their molecules would be scored by `evaluate_external_sample`, which is unimplemented. Saturn's published PMO numbers are at a **1,000**-call budget, so quote them against `auc_top10_at_1k` and never against `auc_top10` |
| `protac_selectivity`, all three `rl_selectivity` jobs | they name `data/surrogates/protac_delta_pdc50_oracle.pickle`, which is **not on disk and no `fit.sh` writes it**. The delta-pDC50 model is specified nowhere. **F4 above still lists this job; do not submit it** |
| `battery_goal_directed`, all three `rl_nonf_lowdc` jobs | `score_components: ["battery_s7"]` with no `oracles:` block, and the six S7 scoring terms are unimplemented. It raises at startup by design and stays failing until they exist |
| the whole surfactant program | the in-house corpus and the pCMC model have not arrived. **As of 2026-12-15 this also blocks `prior_small` from being built in its final form** — see D1 |
| `cage_goal_directed` | no directory, no objective specified. `cage_transfer` runs; the optimization stage does not exist |
| the `cage_moc` second transfer stage | the metal-organic corpus does not exist. `scripts/cod-fetch-cages.py` and `cage-create-dataset.py --source moc` are written, and the CIF reader **has never been validated end to end against a known structure** — see `cage_transfer/instructions.md`, which makes that a gate on the entire metal-organic half |

**Rows that used to be here are gone, because the work landed:**

- **`protac_prior` is unblocked.** It no longer waits on
  `protac_enumerated.smi`: it trains on ZINC250k at cap 150, and the enumerated
  library is read straight out of the Zenodo zip into the combined task corpus
  by `tpddb-create-dataset.py --enumerated-zip`.
- **`mg_goal_directed` is runnable.** Its reward is the chemotype-selectivity
  classifier at `experiments/surrogate_mg_optimization/gspt1_selectivity.pickle`,
  which is on disk. Read that directory's `PERFORMANCE.md` before quoting
  `success_rate` — the label is an annotation, the operating point is per
  PUBLICATION and not per molecule, and `success_threshold: 0.7` is a stated
  choice rather than a derivation.
- **The battery program runs as far as `battery_conditional`.**
  `data/datasets/battp30k/battp30k_dipole.smi` is built (29,519 molecules), and
  Batt-SLM is 115,714 molecules. PubChem-120K is not needed.

---

# Reference

Everything below explains a line of the checklist. Read it when you need it.

---
# Part 1: from nothing to a working GPU job

**The cluster is Berzelius Ampere**, NSC's DGX system for AI and ML. Everything
here was written on a MacBook with no cluster access and no NVIDIA GPU: the
local commands were run, **nothing involving SLURM, CUDA or Apptainer was**. The
cluster facts come from the NSC documentation and are marked where they were
checked against it. Treat the expected output as a prediction to check.

The whole of Part 1 is about an hour of attention, with the slow parts submitted
and left.

---

## Storage: three areas, and only one is yours to fill

**Read this before you copy anything anywhere.** Berzelius has three storage
areas and they are easy to confuse. Putting the clone, the image or a results
tree in the wrong one does not fail immediately — it fails hours later, on a
quota, with the job half done.

| Area | Size | Backed up | What belongs there |
|---|---|---|---|
| `/home/$USER` | **20 GB**, 1 M files | nightly | `~/.bashrc` and `~/.ssh`. **Nothing else** — no clone, no image, no caches, no output |
| `/proj/<dir>/users/$USER` | **2,000 GiB**, 2 M files, **per project not per user** | **no** | The clone, the image, the data, every result |
| `/scratch/local` | node-local NVMe | no | Staging inside a job only. **Erased between jobs.** Copy anything you want back to `/proj` before the job ends |

Two consequences worth stating once:

- **The file count is a quota too**, two million per project, and it is shared
  by everyone on the project. This is the reason the environment is a container
  rather than a conda tree: a conda environment is on the order of a hundred
  thousand small files on a parallel filesystem, and NSC documents relocating
  `~/.conda` to `/proj` precisely because such environments are large. An
  Apptainer image is **one file**.
- **The project directory is not backed up.** Raw downloads are re-fetchable and
  derived files are rebuildable, which is why neither is committed; the thing
  that is neither is a trained checkpoint.

### The account and the directory are different strings

This trips nearly everyone. `projinfo` prints the **SLURM account** you charge
jobs to. `ls /proj` shows the **directory name** your storage lives under. They
may look alike. They are not interchangeable, and using one where the other
belongs fails in two different confusing ways — a rejected submission, or a
path that does not exist.

**Neither appears anywhere in this repository**, which is public: an account
identifies a funded project. Both are read from your shell.

---

## Step 1: log in and record your project

Berzelius Ampere and Berzelius Hopper are **separate clusters** with separate
login hosts and separate allocations. This document is Ampere; the Hopper
differences are in one section at the end.

```bash
ssh <username>@berzelius.nsc.liu.se
```

That is the load-balanced endpoint; `berzelius1` and `berzelius2` are the direct
hosts behind it. Expect a password prompt and then a one-time code.

Then find the two strings and check what you have:

```bash
projinfo
ls /proj
nscquota
```

- **MY TIME:** 5 minutes
- **WALL CLOCK:** immediate
- **DEPENDS ON:** nothing
- **CHECK BEFORE CONTINUING:** `projinfo` prints an account, `ls /proj` shows a
  directory you can enter, and `nscquota` reports room. Budget from
  [Storage](#storage-and-the-data-root): tens of GB for a drug-like dataset, and
  the combined PROTAC corpus preprocesses to about 7 GB.
- **IF IT FAILED:** no project directory means no allocation on the project
  filesystem, and nothing below works. Sort that first. A GPU-hour allocation
  and a storage allocation are separate things and you need both.

---

## Step 2: put the two project values in your shell

This is the one piece of per-person configuration, and it lives in `~/.bashrc`
rather than in the repository.

**You may already have these.** `BZ_PROJECT` and `BZ_PROJECT_DIR` are not
specific to this project — they name your Berzelius account and your `/proj`
directory, so any other project of yours on this cluster wants the same two
values. Check first:

```bash
echo "${BZ_PROJECT:-UNSET} ${BZ_PROJECT_DIR:-UNSET}"
```

If that prints two different non-empty strings, **skip to Step 3**; you are done
with this step.

**Otherwise paste this block on its own.** It only appends to a file, and the
`grep` guard makes it safe to paste twice:

```bash
grep -q 'BZ_PROJECT_DIR' ~/.bashrc || cat >> ~/.bashrc <<'EOF'
# Berzelius. The account and the directory are DIFFERENT strings:
# `projinfo` prints the first, `ls /proj` shows the second.
export BZ_PROJECT=<the account projinfo printed>
export BZ_PROJECT_DIR=<the directory ls /proj showed>
EOF
```

Now edit the two placeholders in `~/.bashrc` to your real values, then **paste
this second block on its own** — it replaces the shell, so nothing after it in
the same block would run:

```bash
exec bash -l
```

- **MY TIME:** 3 minutes
- **WALL CLOCK:** immediate
- **DEPENDS ON:** 1
- **CHECK BEFORE CONTINUING:** `echo "$BZ_PROJECT $BZ_PROJECT_DIR"` prints two
  non-empty, **different** strings. If they are the same, you have pasted one
  value twice; go back to `projinfo` and `ls /proj`.
- **IF IT FAILED:** a placeholder left unedited shows up as a literal `<the`
  in the output. `~/.bashrc` is one of the two things that belong in `/home`.

**These two are the only GraphINVENT2 values in `~/.bashrc`, and that is
deliberate.** If you keep other projects on this cluster you may be used to
putting their derived paths there too — a data root, a repository root, an image
path. This project derives its three (`PROJ_DATA`, `PROJ_ROOT`, `PROJ_SIF`) in
`scripts/cluster-env.sh` instead, which you source once per session in Step 3.
The reason is that the guard in that script, which refuses to run outside
`/proj`, only helps if it runs; a path exported from `~/.bashrc` is present in
every shell whether or not the clone is where it should be. So **`$PROJ_ROOT`
is empty in a fresh login shell, and that is correct** — source the script and
it appears.

---

## Step 3: clone into the project filesystem

```bash
mkdir -p "/proj/$BZ_PROJECT_DIR/users/$USER"
cd "/proj/$BZ_PROJECT_DIR/users/$USER"
git clone <repo-url> GraphINVENT2
cd GraphINVENT2
source scripts/cluster-env.sh
```

`scripts/cluster-env.sh` defines `$PROJ_DATA`, `$PROJ_ROOT` and `$PROJ_SIF` from
the two values in Step 2, points Apptainer's cache away from your 20 GB home,
and **refuses to succeed if the working directory is not under `/proj`**. Source
it at the start of every session. Every instruction below uses those variables
rather than a literal path.

- **MY TIME:** 2 minutes
- **WALL CLOCK:** under a minute
- **DEPENDS ON:** 2
- **CHECK BEFORE CONTINUING:** `cluster-env: ready` and five paths, all under
  `/proj`. Then `pwd -P` equals `$PROJ_ROOT` and contains **no spaces**.
- **IF IT FAILED:** the guard prints what it expected and how to move a clone
  that landed in the wrong place. A path containing spaces breaks the editable
  install, which is why the laptop copy runs `python submit.py` from the repo
  root; on the cluster, just avoid it.

---

## Step 4: build the environment

**The container is how a cluster job runs, and this is the only supported way to
build it.** NSC states it plainly: "Build Apptainer images on a compute node, not
a login node." So the build happens inside an interactive job.

**Paste this block on its own** — `interactive` replaces your shell, so nothing
after it in the same block would run:

```bash
interactive -A "$BZ_PROJECT" --gpus=1 -C thin -t 01:00:00
```

You are now on a compute node, in a fresh shell, with none of Step 2's exports
resolved against this directory. **Paste the second block there:**

```bash
cd "/proj/$BZ_PROJECT_DIR/users/$USER/GraphINVENT2"
source scripts/cluster-env.sh
mkdir -p "$APPTAINER_CACHEDIR"
apptainer build --fakeroot "$PROJ_SIF" container/graphinvent.def
exit
```

Four things in there are load-bearing:

- **`--fakeroot`**, which is what NSC documents for an unprivileged build.
- **`$APPTAINER_CACHEDIR` under `/scratch/local`**, set by `cluster-env.sh`.
  Apptainer's cache defaults to `~/.apptainer`, and an 8–10 GB image against a
  20 GB home quota fails partway through. The NSC pages do not mention these two
  variables; they are set because the arithmetic says the default will not fit.
- **`$PROJ_SIF`**, which puts the image on the project filesystem rather than in
  `$HOME`.
- **`exit`**, which releases the GPU. An interactive session is charged for its
  whole wall time whether or not you are using it.

The image is gitignored and is never copied between machines.

The image holds the project's dependencies resolved from `uv.lock`, plus
PROTAC-Splitter, RetroTAC and REINVENT4 in their own interpreters and the
RetroTAC ensemble weights, so a compute node needs no network at all. What it
does not hold is the repository or the data: both are bind-mounted, so editing
a config or a source file takes effect without a rebuild. **Rebuild when
`uv.lock`, `pyproject.toml` or `tools/install.sh` changes** — nothing checks
that for you, and a stale image is a silently old environment rather than an
error. The header of `container/graphinvent.def` says what is inside and why.

**Why the image is not committed.** It is 8–10 GB, and it is built against the
machine it runs on. Berzelius is x86_64 on both its clusters, where the PyPI
torch wheel is already a CUDA build, so there is no architecture branch left in
the definition — one existed for Arrhenius until 2026-12-15 and went with that
cluster. What remains is the assertion: `%post` and `%test` both check that
`torch.version.cuda` is not `None`, because a CPU-only build imports fine, runs
fine, and produces correct metrics at CPU speed rather than failing.

- **MY TIME:** 5 minutes, plus waiting for the interactive job to start
- **WALL CLOCK:** 30 to 60 minutes, mostly downloading torch and the RetroTAC
  ensemble. Charged as GPU time, so do not leave the session open afterwards.
- **DEPENDS ON:** 3
- **CHECK BEFORE CONTINUING:**
  `apptainer run --nv "$PROJ_SIF" -c "import platform, torch; print(platform.machine(), torch.__version__, torch.version.cuda)"`
  prints `x86_64`, a version of 2.11 or higher, and a CUDA version that is
  **not** `None`. The build asserts the same in `%post` and `%test`, so if it
  got this far it has already passed once; this confirms the image you have is
  the image it built.
- **IF IT FAILED:**
  - A permission error from `build` means `--fakeroot` was refused. NSC
    documents it "within certain limitations"; if it will not work, fall back to
    the native install below and record that in `TODO.md`.
  - **Out of space, or a quota error.** Check that `$APPTAINER_CACHEDIR` is
    under `/scratch/local` and not `~/.apptainer` — `source
    scripts/cluster-env.sh` sets it, and a build started before sourcing it
    writes 8–10 GB into a 20 GB home.
  - `Building wheel for <package>` means a dependency fell through to a source
    build. The image carries no compiler deliberately, so this fails rather
    than compiling for twenty minutes and then failing; check that package
    against the audit rather than adding a toolchain.
  - `apptainer: command not found` — unexpected: NSC documents Apptainer on both
    login and compute nodes, with no module load. Check `module avail` before
    concluding anything.

### The native install, which is the laptop route and the cluster fallback

Apptainer does not run on macOS and a container cannot reach MPS, so **the
laptop always uses this** and the platform guarantees in `CLAUDE.md` depend on
it continuing to work. On a cluster it is the fallback for a refused build.

```bash
module list                       # expect nothing loaded, or only what you chose

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv python install 3.13
uv venv --python 3.13 .venv
source .venv/bin/activate

uv sync --frozen --extra metrics --extra surrogates   # everything from uv.lock

uv pip install -e .                # the project itself, editable
uv pip install -e ".[dev]"         # pytest, pytest-timeout: needed to run the suite
bash tools/install.sh              # PROTAC-Splitter, RetroTAC and the MCF data
```

Without the `metrics` extra, `fcd` records null in every run and the headline
unconditional number does not exist. It is a pure-Python wheel over
torch/numpy/scipy and the ChemNet weights ship inside it, so there is nothing to
download at run time and nothing to point at a cache.

Then warm the RetroTAC ensemble, which the image build does for you and this
route does not. A compute node has no outbound network, so this has to happen
before the first job that needs it:

```bash
export HF_HOME="$PWD/tools/hf-cache"
tools/RetroTAC/.venv/bin/python -c "
from retrotac.models.ensemble import RetroTAC
m = RetroTAC.from_pretrained('ailab-bio/RetroTAC', device='cpu')
print(m.predict(['CCO', 'c1ccccc1']))"
```

Two things to avoid:

- **Do not load an `hdf5` module.** The h5py wheel bundles its own libhdf5, and
  two copies in one process abort with a version mismatch.
- **Do not create a conda environment on the project filesystem.** The file
  count is a quota — two million per project, shared — and a conda tree is on
  the order of a hundred thousand small files. NSC documents relocating
  `~/.conda` to `/proj` because such environments are large, and recommends
  containers for AI/ML work. This uv venv is a few thousand files and the image
  is one; a conda tree is the thing to keep out of both.

**This route is the fallback, not the plan.** It carries no CUDA assertion, so a
wrong torch wheel here shows up as a job that runs at CPU speed and reports
plausible metrics; and it warms no RetroTAC cache, which is the step above.

*Unverified: that `apptainer build --fakeroot` is permitted, that uv's managed
CPython 3.13 resolves on Berzelius, and every wheel resolution. All
documentation-derived. No image has been built anywhere; see TODO 102.*

---

## Step 5: submit the self-test

```bash
GRAPHINVENT_SIF=$PWD/graphinvent.sif \
    sbatch -A <your-project> scripts/cluster_selftest.sbatch
squeue -u $USER
```

`GRAPHINVENT_SIF` is what makes the self-test exercise the image rather than a
venv, and the whole point of this job is to find out whether the environment the
real jobs will use works. Leave it unset only if you took the native route.
Berzelius takes the account `projinfo` prints, as it stands: one account serves
both the GPU and the CPU partitions, and `submit.py` no longer derives a
variant of it.

- **MY TIME:** 2 minutes to submit, 5 to read the output
- **WALL CLOCK:** under 10 minutes once it starts
- **DEPENDS ON:** 4
- **CHECK BEFORE CONTINUING:** `selftest-<jobid>.out` ends with
  `PASS: all 7 checks passed.`
- **IF IT FAILED:** the script stops at the first failure and names it. The
  seven checks are, in order: the interpreter and its architecture; torch and
  CUDA; an RDKit SMILES round trip; an h5py write and read on the data root,
  which also proves the filesystem is writable from a compute node; an xgboost
  fit; a GGNN forward and backward on the GPU with finite gradients; and one
  development job end to end. Each failure message says what to do.
  - Check 2 failing with "built against CUDA" but no visible device usually
    means the driver is older than the toolkit the wheel needs. `nvidia-smi` on
    the compute node tells you the driver version.
  - Check 4 failing is a filesystem problem, not a Python one: the data root is
    somewhere the compute nodes cannot write.

The same checks run without SLURM, which is how the logic was tested:

```bash
python scripts/cluster_selftest.py          # add --require-cuda on a GPU node
```

On the laptop all seven pass in about 10 seconds.

*Unverified: everything about the sbatch route. The plain-Python route was run.*

---

## Step 6: check the account and image reached the config

**There is nothing to edit here.** This step used to say "put your account in
`config/defaults.yaml`", which was a trap: that file is tracked, this repository
is public, and an account identifies a funded project, so the instruction and
the warning underneath it contradicted each other.

Both values are read from your environment instead. `config/defaults.yaml`
ships:

```yaml
slurm:
  account: ${BZ_PROJECT}      # from ~/.bashrc, Step 2
  container: ${PROJ_SIF}      # from scripts/cluster-env.sh, Step 3
```

A `${VAR}` in any config value is expanded when the layer is read. An **unset**
variable resolves the value to null rather than to an empty string, which is
what keeps a laptop behaving as it always did: no `$BZ_PROJECT` there, so
`slurm.account` is null and `submit.py` raises its named error rather than
rendering `#SBATCH -A ` and letting sbatch reject the job minutes later.

So all this step does is confirm the two reached the rendered script:

```bash
source scripts/cluster-env.sh
python submit.py experiments/tutorial_unconditional/jobs/debug --slurm
grep -E '^#SBATCH -A|apptainer exec' experiments/tutorial_unconditional/jobs/debug/run.sbatch
```

If one project should pay for some jobs and another for the rest, override per
experiment — and name a *variable* there too, not a literal:

```yaml
# experiments/<exp>/experiment.yaml
slurm:
  account: ${BZ_PROJECT_OTHER}
```

An absolute path for the image, not a relative one: `run.sbatch` is submitted
from wherever you happen to be standing. The rendered `srun` line then reads
`apptainer exec --nv -B <repo> -B <data_root> <your.sif> python submit.py <job>`,
with `data_root` bound only when it is absolute — a relative one is inside the
repository and already covered.

- **MY TIME:** 2 minutes
- **DEPENDS ON:** 3, 4
- **CHECK BEFORE CONTINUING:** the `grep` above prints an `#SBATCH -A` line
  carrying your account and an `apptainer exec` line carrying your image path.
- **IF IT FAILED:** an empty `#SBATCH -A`, or the "slurm.account is unset"
  error, means `$BZ_PROJECT` is not set in *this* shell — Step 2 writes it to
  `~/.bashrc`, which a fresh login reads but a shell opened before that edit
  does not. A missing `apptainer exec` line means `$PROJ_SIF` is unset, which
  means `scripts/cluster-env.sh` was not sourced in this shell. Neither needs a
  file edited. If the account itself is rejected at submission, check it against
  `projinfo` and check you have not set it to the `/proj` directory name — they
  are different strings.

Nested config blocks merge key by key, so setting `account` alone keeps the
rest of the `slurm:` block.

---

## Step 7: run one development job through SLURM

```bash
python submit.py experiments/tutorial_unconditional/jobs/debug --slurm
```

- **MY TIME:** 2 minutes
- **WALL CLOCK:** a few minutes
- **DEPENDS ON:** 5, 6
- **CHECK BEFORE CONTINUING:** four things, in this order:
  1. `experiments/tutorial_unconditional/jobs/debug/run.sbatch` exists and the
     `#SBATCH` lines say what you expect. It is byte-identical to the script
     that was submitted; there is no second source of truth.
  2. `squeue -u $USER` shows the job, then stops showing it.
  3. `.../logs/slurm-<jobid>.out` ends without a traceback.
  4. `.../checkpoints/` holds a `model_restart_*.pth`, and
     `.../results/config.resolved.yaml` records what actually ran.
- **IF IT FAILED:**
  - Rejected at submission: read `run.sbatch`. The account, the partition and
    the `-t` are the usual culprits.
  - The job starts and dies immediately: the module line or the venv path. The
    script does `cd` to the repository root and runs the same `submit.py` you
    just ran, so anything that works interactively should work here.
  - Nothing in `logs/`: the `#SBATCH -o` path is absolute and is resolved
    before the script runs. If the job directory is not writable from the
    compute node, SLURM has nowhere to put the output and fails silently.

To submit by hand instead, `sbatch experiments/<exp>/jobs/<job>/run.sbatch`
does the same thing.

To watch a run, point TensorBoard at the job's log directory:

```bash
tensorboard --logdir experiments/<exp>/jobs/<job>/logs/tensorboard/
```

This needs `use_tensorboard: true`, and without it an optimization run keeps no
per-step record at all. Any run you intend to report should set it, because the
collapse of diversity over steps is the thing the metric suite exists to make
visible and it is only observable as a trajectory.

*Unverified: all of it. The rendering was tested; the submission was not.*

---

## Step 8: measure one epoch on the GPU, before trusting any walltime

**Every walltime in this repository is a CPU extrapolation.** The anchors in
`scripts/estimate-walltime.py` were measured on a laptop, and three jobs come
out above a typical partition limit because of it. The ratio between CPU and
GPU is not uniform across job types, so there is no correction factor to apply:
training is dense linear algebra and should gain the most, generation is a
sequential loop with a Python-level decode and will gain least. Measure the one
number that decides the schedule.

`prior_small/jobs/prior_zinc` is the long pole of the training work, so measure
that one. (The single longest job is `protac_transfer/jobs/preprocess_combined`,
but that is splitter decomposition on CPU rather than GPU epochs, so it tells
you nothing about the schedule below.) Build a subset, preprocess it, and time a single epoch:

```bash
# A seeded 3,000-molecule subset of the corpus you already built.
# /scratch/local is node-local and erased between jobs, which is right for a
# throwaway subset -- but it means this has to run INSIDE the interactive job,
# not on the login node, and nothing here is kept.
M=/scratch/local/$USER/zinc_epoch
mkdir -p $M/data/zinc_subset $M/jobs/pre $M/jobs/train
python - <<'PY'
import os, pathlib, random
M = pathlib.Path(os.environ["M"])
body = [l for l in pathlib.Path("data/datasets/zinc250k/zinc250k.smi").read_text().splitlines() if l.strip()]
if body[0].split()[0].upper() == "SMILES":
    body = body[1:]
random.Random(1).shuffle(body)
(M / "data/zinc_subset/zinc_subset.smi").write_text("\n".join(body[:3000]) + "\n")
PY

cat > $M/experiment.yaml <<EOF
dataset_dir: $M/data/zinc_subset
max_n_nodes: 54
seed: 1
EOF
cat > $M/jobs/pre/config.yaml <<EOF
job_type: preprocess
smiles_file: $M/data/zinc_subset/zinc_subset.smi
split_type: random
device: cpu
EOF
cat > $M/jobs/train/config.yaml <<EOF
job_type: unconditional
epochs: 1
batch_size: 1000
block_size: 0
sample_every: 1000
n_samples: 10
device: cuda
EOF

python submit.py $M/jobs/pre            # ~1 minute
python submit.py $M/jobs/train          # the number you want
```

Read the `time elapsed` line from the training job and divide by the training
subgraph count, which the preprocess job prints and `train.h5` carries:

```bash
python -c "import h5py; print(h5py.File('$M/data/zinc_subset/train.h5')['nodes'].shape[0])"
```

**Measured here for comparison**, same subset, same settings, 57,033 training
subgraphs from 2,400 molecules (23.8 per molecule):

| device | one epoch | per subgraph | 40 epochs on the full corpus | request after x1.5 |
|---|---|---|---|---|
| laptop CPU | 91.9 s | 1.612 ms | 85 h | 128 h |
| laptop MPS | 54.9 s | 0.962 ms | 51 h | 76 h |
| A100 (Ampere) | **measure it** | | | |

The MPS row is this laptop's GPU and is not a prediction of the A100; it is
there to show that the CPU row is an upper bound rather than the answer. Put
your measured per-subgraph number into `ANCHORS` in
`scripts/estimate-walltime.py` keyed by `max_nodes`, re-run it with `--write`,
and every job in the project is re-sized from a number that came from the
hardware it will run on.

If the measured number still puts `prior_zinc` above the 72-hour cluster
maximum, split it
across submissions. Training resumes from its last checkpoint with the
optimizer and the learning-rate schedule intact, so three 40-hour submissions
and one 120-hour submission reach the same model.

## Step 9: find the usable batch size

See [the batch size tuning procedure](#the-batch-size-tuning-procedure).

- **MY TIME:** 20 minutes
- **WALL CLOCK:** 30 minutes of interactive GPU time
- **DEPENDS ON:** 7

---

## Storage and the data root

Cluster home directories are small and the HDF5 files are not. Measured on a
400-molecule subset of a drug-like set, so you can scale it:

| `max_nodes` | Uncompressed bytes per subgraph | Uncompressed for 400 molecules |
|---|---|---|
| 70 | 68,182 | 679 MB |
| 85 | 87,892 | 876 MB |
| 100 | 109,402 | 1,090 MB |
| 120 | 140,882 | 1,404 MB |

Roughly one subgraph per heavy atom plus two, so a dataset of *M* molecules
averaging *A* heavy atoms with `max_nodes = N` needs about
`M × (A + 2) × bytes_per_subgraph(N)` before compression. At
`max_nodes = 100` that is about 11 MB per molecule uncompressed.

**The HDF5 is written gzip-compressed, which changes these numbers by a lot.**
`action_probs` and `edges` are one-hot and over 99% zeros. Measured on the same
400-molecule subset at `max_nodes = 120`: 1,561 MB of array data became
2.57 MB on disk, a factor of 607, and the arrays read back byte-identical to
an uncompressed run of the same preprocessing. The cost is CPU: preprocessing
went from 20.9 s to 34.3 s and two training epochs from 62.8 s to 66.7 s on
this laptop.

So plan disk from the uncompressed column divided by a few hundred, and plan
**walltime and RAM** from the uncompressed column, because that is what is
decompressed into memory. The compression ratio depends on the vocabulary and
the sparsity, so measure it on your own subset rather than trusting 607.
**Measure on a small subset before committing to a full preprocessing run.**

### Choosing `max_nodes`

`max_nodes` is the 99th-percentile heavy-atom count of the dataset, not the
maximum, because every stored tensor is padded to it and the `edges` dataset
grows with its square. Preprocessing detects the percentile itself; a value
set in the config wins, so a run stays reproducible.

```bash
python scripts/scan_features.py --corpus <your>.smi   # or the .sdf
```

That prints both the percentile and the observed maximum. On the drug-like set
here the percentile is 60 against a maximum of 72, so taking the maximum would
have made every row 44% larger for the sake of the last 1% of molecules.
Molecules above `max_nodes` are dropped before splitting and counted as
`split.n_dropped_oversized` in `preprocessing.yaml`. Check that number: if it
is far above 1% of the set, the percentile is not describing your data.

Keep the repository and the data on the project filesystem:

```
/proj/$BZ_PROJECT_DIR/users/$USER/        == $PROJ_DATA
    GraphINVENT2/                         == $PROJ_ROOT, including experiments/
    graphinvent2-x86_64.sif               == $PROJ_SIF
    data/datasets/                        the datasets
```

`data_root` in `config/defaults.yaml` is the base for any relative
`dataset_dir`, so pointing the whole project at a different filesystem is one
line:

```yaml
data_root: /proj/<project-dir>/users/<username>/data/datasets
```

A job directory's outputs are written inside the job directory, so
`experiments/` follows the clone. If you need it elsewhere, either pass the job
path directly, since `submit.py` takes any path, or symlink
`experiments -> $PROJ_DATA/experiments`. Nothing in the code assumes either
location.

---

## What survives a walltime kill

There is no way to extend a running job, so the question of what a kill costs
you decides how much of a guess the walltime can afford to be. Set
`restart: true` in the job's config and resubmit; the job finds its own state.

| job_type | Killed at the walltime, it... | What it resumes from |
|---|---|---|
| `preprocess` | **resumes** | The HDF5 files already written. It detects which of `valid.h5`, `test.h5`, `train.h5` are complete and continues from the first that is not, so a kill during `train.h5` does not redo the other two |
| `unconditional` | **resumes** | The last `model_restart_<epoch>.pth`, with the optimizer and the learning-rate schedule restored. A kill costs at most one epoch |
| `conditional` | **resumes** | The same path: it is the same training loop |
| `goal_directed` | **resumes** | The last RL checkpoint. A budget-capped run also keeps the oracle call log, so the budget already spent is not spent again |
| `generate` | **starts over** | Nothing. This is deliberate: a generate job is minutes, and `molecules.smi`, `molecules.likelihood` and `molecules.valid` have to line up by line number, so a half-written sample is worse than no sample |

Because `generate` is the one that starts over, it is also the one whose
walltime should be generous rather than tight: there is nothing to lose by
over-requesting and a whole sample to lose by under-requesting.

Previous outputs are not overwritten in place. A rerun moves the old
`results/` aside into a timestamped `_previous_run_*` directory first, so a
kill followed by a restart cannot leave one run's molecules beside another
run's metrics.

## The walltime estimation procedure

`-t` must be set explicitly on every job: Berzelius defaults an interactive
session to 2 hours, which kills a real run part-way through. There is no way to
extend a running job, so guess high -- but **the ceiling is 72 hours**, and
`submit.py` refuses to render a script above `slurm.max_time` rather than
letting `sbatch` reject it after the preprocess job has run.

1. **Run a short job of the same type.** Set `epochs` to a number that
   finishes in a few minutes, keep every other setting identical to the real
   run, and submit it.
2. **Read the per-unit cost** from `logs/convergence.log`, which has one row
   per epoch, or from the `time elapsed` line at the end of the job. For
   `generate`, use the molecules-per-second figure the job prints.
3. **Extrapolate linearly** in epochs or in molecules. Training cost per epoch
   is flat; generation cost per molecule is flat.
4. **Add the fixed costs**: preprocessing is paid once, not per epoch; each
   evaluation round at `sample_every` costs roughly one generation of
   `n_samples` molecules; the end-of-run evaluation costs one more.
5. **Multiply by 1.5 and round up to the hour.** A job killed at 99% has
   produced nothing but its last checkpoint.

`scripts/estimate-walltime.py` applies all five steps to every job and writes
the number, the memory request and the derivation into each `config.yaml`,
which the SLURM template then renders into `run.sbatch`:

```bash
python scripts/estimate-walltime.py            # print the table
python scripts/estimate-walltime.py --write    # write it into each config
```

**Every number it prints is a CPU extrapolation**, from the measured per-unit
costs below and in `manuscript/experiment-plan.md`. Nothing has been measured
on a GPU. Training will finish well inside the request there; generation will
gain much less, because it is a sequential autoregressive loop with a
Python-level graph-to-molecule decode. That asymmetry is why a CPU
extrapolation is the right thing to request rather than a correction of it.

A job whose dataset is not built yet cannot be sized, and the script says so
per job instead of printing a number derived from a molecule count nobody
measured. Re-run it after the datasets are built, then again on Berzelius with
measured numbers in place of the anchors.

**CPU numbers measured here, as a starting point.** 400 drug-like molecules,
`max_nodes` 70 (9,413 training subgraphs), batch size 250, on a 10-core Apple
M-series laptop:

| Job type | Measured | Per unit |
|---|---|---|
| `preprocess` | 17.8 s for 400 molecules | ~45 ms per molecule |
| `unconditional` | 50 s for 2 epochs | ~25 s per epoch over 9,413 subgraphs |
| `generate` | 11.3 s / 26.2 s / 47.2 s for 250 / 1,000 / 2,000 molecules | ~21 ms per molecule, plus ~6 s fixed |

These were measured after HDF5 compression was enabled, which is why
preprocessing is slower than a bare write would be; see
[Storage](#storage-and-the-data-root). Generation was measured at four sample
sizes because it has a fixed start-up cost that a single data point hides: fit
your own estimate as `fixed + n x per_molecule` rather than scaling one number.

**These must be re-measured on the GPU before they are trusted.** The ratio
between CPU and GPU will not be uniform across job types: training is dense
linear algebra and should gain the most, generation is a sequential
autoregressive loop with a Python-level graph-to-molecule decode and will gain
much less, and preprocessing is pure RDKit and numpy on the CPU and will not
gain at all. Re-run step 1 of this procedure on the GPU for each job type and
replace the table.

---

## The batch size tuning procedure

**Batch size is a hyperparameter, and changing it needs approval, not just a
job that fits.** It changes the gradient estimate and therefore the training
dynamics, and the values in use come from prior work. What follows finds the
largest value that *fits*, which is the input to that conversation, not a
license to change it.

Memory grows with batch size and with `max_nodes` together: the model holds a
`batch × max_nodes × max_nodes × n_edge_features` edge tensor and an action
probability vector linear in `max_nodes`. Measured on CPU, same 400 molecules,
one epoch, batch size 250:

| `max_nodes` | peak RSS, preprocess | peak RSS, train |
|---|---|---|
| 70 | 825 MB | 2,154 MB |
| 85 | 1,047 MB | 2,207 MB |
| 100 | 1,119 MB | 2,238 MB |
| 120 | 1,237 MB | 2,447 MB |

Those are CPU resident-set numbers and include the interpreter, the dataset
block in memory and the model. They establish the shape of the curve, not the
GPU figure. With 96 GB of HBM the limit is likely to be far above the current
default, but that extrapolation is unverified.

To find it in one sitting:

1. Grab an interactive GPU node:
   `interactive -A "$BZ_PROJECT" --gpus=1 -C thin -t 01:00:00`
   *(unverified: that `interactive` is the command on this cluster)*
2. Copy a development job directory and point it at the real dataset.
3. For `batch_size` in 250, 500, 1000, 2000, 4000: set it in the job's
   `config.yaml`, run `python submit.py <job dir>` with `epochs: 1`, and record
   `torch.cuda.max_memory_allocated()` and the wall clock for the epoch.
4. Stop at the first value that raises `CUDA out of memory`, and take the one
   below it.
5. Apply a safety margin: use **half** the largest value that fit. Peak memory
   depends on the largest molecule in the batch, so a value that survives one
   epoch on a shuffled dataset can still fail later on an unlucky batch.
6. Record the number, the `max_nodes` it was measured at, and the dataset.
   It does not transfer between datasets.

Then bring the number to a decision about whether to change the hyperparameter.

---

## The GPU efficiency policy, and the one thing it changes here

**Berzelius terminates jobs that hold a GPU without using it.** A job may be
killed when either is true:

- the moving-average power per allocated GPU is **below 100 W** — an idle A100
  draws 50 to 60 W, so idle is under the line; or
- it **holds no GPU on a GPU resource**.

Exempt: jobs under an hour old, `interactive` sessions for their first eight
hours, jobs in the `devel` or `safe` reservations, and MIG jobs.

**This repository's answer to the second rule is `slurm.partition_cpu`, and it
is not optional.** Seventeen jobs declare `gpus: 0` — every `preprocess` job and
battery's three `funnel` jobs — because they are genuinely CPU work.
`partition_cpu` is set to `berzelius-cpu` so `submit.py` emits
`#SBATCH -p berzelius-cpu` for exactly those jobs. The key was null until
2026-12-15, which emitted no `-p` at all and sent all seventeen to the default
GPU partition: the second rule, precisely. Do not set it back to null.

**The first rule is the one with an open risk, and it is the `generate` jobs.**
Generation is a sequential autoregressive loop with a Python-level decode, so
its GPU duty cycle is low by construction. How low is unmeasured. Three things
follow:

- Most `generate` jobs are budgeted at an hour and are therefore inside the
  first-hour exemption anyway.
- The ones at four hours — the cage samplers — are the exposed case. Watch the
  first one.
- If they are being killed, the documented remedies are the `safe` reservation
  or a larger `batch_size` so more of the work is on the GPU at once. **Access to
  `safe` is not documented; ask NSC.** Do not change `batch_size` to dodge this
  without reading the batch-size procedure — it is a hyperparameter.

Charging is worth knowing here too, since the CPU partitions are not free: one
CPU core costs a sixteenth of an A100 40 GB per hour, so 16 cores and one A100
cost the same. A preprocess job is not a way to avoid spending the allocation.

---

## Running on Hopper instead

Berzelius Hopper is a **separate cluster**, not a partition: its own login host,
its own project allocation, and its own nodes. Everything in Part 1 applies with
five changes, and nothing else in this document branches.

| | Ampere (this document) | Hopper |
|---|---|---|
| login | `berzelius.nsc.liu.se` | `berzelius-hopper.nsc.liu.se` |
| GPUs | 8 × A100, 40 GB (thin) or 80 GB (fat) | 8 × H200, 141 GB |
| cores per GPU | 16 | **14** |
| node constraint | `-C thin` or `-C fat` | **none** — do not set `constraint` |
| CPU partition | `berzelius-cpu` | `berzelius-hopper-cpu` |

So a Hopper `slurm:` block is this document's with `cpus_per_task: 14`,
`constraint: null` and `partition_cpu: berzelius-hopper-cpu`.

Two things that are easy to get wrong. **The image must be built on Hopper**, in
a Hopper interactive job, into its own `$PROJ_SIF` — both clusters are x86_64, so
an image copied across will very likely work, but nothing checks that and the
build is an hour. And **the allocation is separate**: having GPU-hours on Ampere
says nothing about having any here, and `projinfo` on each cluster shows its own.

An H200 costs the same per hour as an A100 40 GB and has three and a half times
the memory, so where you have the allocation it is the better machine. This
document is Ampere-first because that is where the project's allocation is.

---

## What this repository assumes about the node

Recorded here because these are the settings a cluster run depends on and the
laptop never exercises. Everything in this section was reasoned from the code
and the NSC Berzelius documentation; **none of it has been run on the cluster.**

### Thread counts are set from `slurm.cpus_per_task`

`config/slurm.sh.template` exports `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
`OPENBLAS_NUM_THREADS` from `slurm.cpus_per_task`, which defaults to **16** --
what one Ampere GPU request carries with it. Left unset, the OpenMP runtimes
behind torch, numpy and RDKit
size their pools from the node's **128** cores rather than from the cpuset the
job was allocated — oversubscription that is both antisocial on a shared node
and slower than the correct count. PyTorch takes its intra-op thread count from
`OMP_NUM_THREADS`, so no code change is involved.

If you want a different number, change `slurm.cpus_per_task`; do not export the
variables by hand, because then two places disagree. For a job whose bottleneck
is single-threaded graph construction rather than linear algebra, a smaller
number may be faster — measure before changing it.

### A requested accelerator that is absent is now fatal under SLURM

`device: cuda` with no CUDA available falls back to CPU when you run
interactively, so a laptop runs any job directory unchanged. **Inside a SLURM
allocation it raises instead.** This matters because the failure mode is silent:
a CPU-only torch wheel reports `torch.cuda.is_available() == False` with
no error of its own, and the old behavior spent the full walltime on CPU and
wrote metrics that looked right. The check keys off `SLURM_JOB_ID`.

To run on CPU inside an allocation deliberately, set `device: cpu` in the job
config. That is the only way, and it is explicit on purpose.

### `n_workers` must be 0

The HDF5 dataset keeps an open file handle. It cannot be pickled for a spawned
worker, and it is not fork-safe for a forked one — where it corrupts the loaded
graphs rather than failing. macOS uses spawn, so the laptop has only ever seen
the loud half of that; Linux uses fork, which is the silent half. Any
`n_workers` above 0 is now refused with a message. Control loading cost with
`block_size`.

### Do not trust `run.sbatch` from a clone

`submit.py --slurm` renders the template with the absolute repo root of the
machine that rendered it, and with either that machine's interpreter or the
`apptainer exec` line for its `slurm.container`, and writes it to `run.sbatch`
for hand submission. One file: a second copy under `logs/submit.sh` was removed,
because the two could disagree and `--slurm` submitted the stale one. A
`run.sbatch` committed from somewhere else points at that machine's paths and at
an image that is not there. It is gitignored now; if `git status` still shows
one, it is tracked from before and needs `git rm --cached`.

### Two things that are known to be wrong on the cluster and are not fixed

- **`cleanup.py` ignores `data_root`.** It looks in `data/datasets` and
  `experiments` relative to the working directory, so with a `data_root` under
  `/proj` it will find nothing, delete nothing, and report success. Clean
  the project filesystem by hand until this is fixed.
- **`src/oracles/_vina.py` sizes its process pool from `os.cpu_count()`**,
  which reports 256 on these nodes rather than the 72 the job was given, and
  forks a parent that may already hold a CUDA context. Do not use the docking
  oracle on the cluster until that is changed.

### The lock, and the one thing deliberately outside it

`uv.lock` **is** committed, and `uv sync --frozen` on the cluster installs
exactly what it names. This section said no lock was committed until 2026-12-13,
which was false and had the team generating one. What is true is that `--frozen`
does not check the lock against `pyproject.toml`, so a lock that has drifted
installs the old answer silently; `uv lock` after any `pyproject.toml` edit, and
rebuild the image, which carries a copy of both.

**Every dependency is now inside the lock.** One was outside it until
2026-12-15: an aarch64 CUDA torch wheel, installed over the locked version by
both the native route and the image's `%post`, because declaring that index in
the lock would have forced it on the laptop too. It was there for Arrhenius and
went with that cluster. On Berzelius, which is x86_64, the PyPI wheel is already
a CUDA build, so `uv sync --frozen` installs exactly the lock and nothing is
layered over it. `pyproject.toml` still pins `torch>=2.11`, and the
`torch.version.cuda` assertion in `%post` and `%test` is what would catch it if
that ever stopped being true.

---

# ACTIONS THAT ARE MINE, NOT THE AGENT'S

Two things only I can do, listed here because the agent does not run git and cannot reach some hosts.

**1. Untrack the six tutorial sbatch files committed with laptop-absolute paths.**

```bash
git rm --cached experiments/tutorial_*/jobs/*/run.sbatch
```

They are gitignored now, so this removes them from the index without deleting them from disk. Until it is run, a
fresh clone on the cluster gets six sbatch scripts pointing at a MacBook.

**2. Place the two ACS Nano PDFs.** `manuscript/refs/acsnano-6c06255-main.pdf` and `-si.pdf`. Every battery number
in this runbook and in the experiment directories is marked unverified because no agent has been able to read
them.

---

# Part 2: data, surrogates, and the session plan

Part 1 ends with one tutorial job proven on the cluster. Part 2 onward is the real program: ten experiments, 56
jobs. Everything here was written on a MacBook with no cluster access. **Every walltime and memory figure is a
CPU extrapolation, not a measurement**, derived by `scripts/estimate-walltime.py` from the per-unit costs above;
the derivation is in each job's `config.yaml` and is carried into its `run.sbatch`. Twenty-one jobs could not be
sized at all, because their dataset is not built yet and the molecule count the extrapolation needs is unknown;
re-run the script after the datasets exist.

## Session sizing

**The order is in [THE CHECKLIST](#the-checklist) at the top of this file.** This section used to carry a second
ordering as a table of fifteen sessions; it disagreed with the checklist after the experiments were
restructured, and two orderings that disagree are worse than one. It is gone.

What is worth keeping from it is the shape of the week. About eight hours of your attention, spread across
roughly sixteen sittings of forty-five minutes, each ending with jobs running and the laptop closeable. The wall
clock is dominated by the base priors, which are day-scale: `prior_zinc` is the long pole of the whole project
at 4.75 M training subgraphs.

**Every dependency above is prose, and none of it is expressed as a SLURM dependency.** There is no
`--dependency=afterok` in `config/slurm.sh.template`, in `submit.py` or in any rendered `run.sbatch`,
so nothing stops a job being submitted before the job that writes its input has finished. The
failure is not loud: a `generate` job submitted before its training job completes fails on a missing
checkpoint, which is recoverable, but a `preprocess` job submitted twice concurrently writes the
same HDF5 from two processes, which is not. Until the interface changes, the ordering in this table
is the only thing enforcing it, and the session boundaries exist so that each sitting ends with
everything it submitted able to run. `submit.py` takes one positional argument and one optional
flag by specification, so adding `--after` is an interface change rather than a fix, and it is on
the decision list in `CLAUDE.md` § Status.

## Step 2.1: re-render every sbatch with cluster paths

```bash
python scripts/render-sbatch.py --all
```

- **MY TIME:** 15 minutes, mostly reading two of the scripts
- **WALL CLOCK:** seconds
- **DEPENDS ON:** Part 1 step 6, because the account must be set
- **CHECK BEFORE CONTINUING:** `grep -c /proj experiments/protac_goal_directed/jobs/rl_smarca2/run.sbatch`
  returns a non-zero count, and no sbatch file contains `/Users/`. The versions committed to the repository were
  rendered on a MacBook and point at it, which is why this step exists and why it comes before any submission.
- **IF IT FAILED:** `slurm.account is unset` means Part 1 step 6 did not take. No `experiment.yaml` sets an
  account any more -- all 17 did until 2026-12-15, with a real one, which does not belong in a public repo. The
  value comes from `config/defaults.yaml` or from a per-experiment override you add yourself.

## Step 2.2: the downloads

```bash
python scripts/download_data.py --source tpddb --source zinc
```

- **MY TIME:** 30 minutes
- **WALL CLOCK:** a few minutes
- **DEPENDS ON:** 2.1
- **CHECK BEFORE CONTINUING:** `data/raw/tpddb/MANIFEST.json` and `data/raw/zinc/MANIFEST.json` exist and record a
  sha256 per file. The TPD-DB tables should be `PROTAC_main_table.txt` 6.9 MB and `MG_main_table.txt` 1.7 MB.
- **IF IT FAILED:** the script stops rather than substituting a source. TPD-DB publishes no version in its files,
  so the manifest date is the only provenance you will ever have for these numbers. Keep it.

*Not yet wired into this script, and therefore blockers for the experiments that need them: the PROTAC-Splitter
enumerated library, Batt-SLM.smi, Batt-P30K, PubChem-120K, KBS-409 and the F/P-holdout. `download_data.py` covers
TPD-DB and ZINC250k only.*

*PROTAC-DB is unreachable from the development machine over both https and http: both time out at the connection
level with zero bytes received, so this is not the `http://` error a previous pass was suspected of making. Try it
from the cluster, which sits on a different network.*

## Step 2.3: build the degrader datasets

```bash
# The two task corpora.
python scripts/tpddb-create-dataset.py --modality glue   --output data/datasets/tpddb_glue/
python scripts/tpddb-create-dataset.py --modality protac --output data/datasets/tpddb_protac/

# The two CONDITIONAL corpora, which are different datasets and not a flag on
# the ones above: the class columns change the HDF5, so a conditional job
# cannot read a corpus built without them.
# The flag takes TARGET SYMBOLS, resolved through target_symbol_map.tsv, and the
# column is named is_<symbol> in lowercase. `LABEL=A|B` merges two symbols under
# one label. The names and their ORDER have to match conditioning.properties in
# the experiment config, because the condition vector is built positionally from
# these columns -- a permuted list conditions on one class, reports it as
# another, and writes a byte-identical HDF5.
#
# These are the SETTLED panels as of 2026-12-13 and they match what is committed.
# They were AR,BTK,EGFR and IKZF=IKZF1|IKZF3,GSPT1,RBM39 until then; running
# those now rebuilds the corpora onto the superseded panel, and the next
# conditional job fails on the checkpoint guard rather than silently -- but it
# fails after the rebuild has overwritten the committed corpus.
python scripts/tpddb-create-dataset.py --modality protac \
    --conditioning-classes "SMARCA2,AR,KRAS" \
    --output data/datasets/tpddb_protac_cond/
python scripts/tpddb-create-dataset.py --modality glue \
    --conditioning-classes "GSPT1,VAV1,CSNK1A1" \
    --output data/datasets/tpddb_glue_cond/

# The molecular glue base corpus.
python scripts/zinc-create-dataset.py --output data/datasets/zinc250k/
```

- **MY TIME:** 40 minutes
- **WALL CLOCK:** a few minutes each
- **DEPENDS ON:** 2.2
- **CHECK BEFORE CONTINUING:** the measured numbers, which the build should reproduce. PROTAC: 21,429
  RDKit-parsable rows, 21,429 unique by isomeric canonical SMILES, **19,851 unique once flattened**, median 63
  heavy atoms, p99 108. Glue: **5,216 rows** as of the 2026-10-19 build. An earlier pass recorded 5,998 here;
  that number predates a curation change and the build no longer reproduces it, so 5,216 is the one to check
  against. If you see 5,998 again, something reverted.
  The two CONDITIONAL corpora, rebuilt 2026-12-13: PROTAC **8,141 molecules**, header
  `SMILES is_smarca2 is_ar is_kras`, nothing dropped for multi-class; glue **2,158**, header
  `SMILES is_gspt1 is_vav1 is_csnk1a1`, 731 dropped for multi-class. A different header means a
  different panel and every conditional job will refuse the corpus at the checkpoint guard.
- **IF IT FAILED:** a count far from these means the table schema moved.

**Read the flattening numbers before trusting the deduplication.** The build deduplicates on isomeric canonical
SMILES, and on that basis there are zero duplicates in 21,429 rows, which looks implausible for patent-sourced
data and has been questioned as a silently failed deduplication. It has not failed: fed three spellings of
ethanol it returns one molecule. But `use_chirality` is false, so the model trains on flat graphs, and flattening
collapses 1,578 PROTACs and 295 glues. **The real training-set size is 19,851, not 21,429.** Report that number.
Tautomers are not normalized by either path, which is a separate and unaddressed gap.

## Step 2.4: fit the PROTAC surrogates, which is a kill point

**These are not `submit.py` jobs.** A surrogate experiment is a fit script, not
a job directory, so it has no `config.yaml` and `submit.py` will reject it. Run
it directly, on the login node or in an interactive allocation:

```bash
bash experiments/surrogate_protac_optimization/fit.sh
bash experiments/surrogate_protac_evaluation/fit.sh
```

The glue surrogates have their own script and it fits nothing: the largest glue
target carries thirty labeled compounds against a floor of about a hundred.
Run it to reproduce the counts, then read
`experiments/surrogate_mg_optimization/instructions.md` before deciding what
`mg_goal_directed` optimizes:

```bash
bash experiments/surrogate_mg_optimization/fit.sh
```

- **MY TIME:** 45 minutes, most of it reading the held-out scatter
- **WALL CLOCK:** under an hour
- **DEPENDS ON:** 2.3
- **CHECK BEFORE CONTINUING:** the held-out R², Spearman and RMSE against a mean-prediction baseline, printed by
  `scripts/train-surrogate.py` and saved beside the pickle.
- **IF IT FAILED, OR IF R² DOES NOT BEAT THE MEAN BASELINE:** `protac_goal_directed` does not run, and that is
  the finding rather than a setback. Publish the scatter and the baseline either way. SMARCA2 has 241 numeric
  DC50 rows over 186 compounds, which is marginal under a warhead-scaffold split, so expect an R² near zero and
  decide in advance that you will report it.

*`experiments/surrogate_protac_optimization/` exists and carries `protac_pdc50_smarca2`. The fitting script
`scripts/train-surrogate.py` works and has been run on the parsed labels; it has not been run on the cluster.*

---

# Part 3: the PROTAC program

Three experiments plus the selectivity showcase, 21 jobs. Each has its own `instructions.md` carrying the
prerequisites, the submit command, what to check, and the failure mode; this part gives the order and the gates.

Order, as of 2026-12-15: `protac_prior` jobs `preprocess_zinc` → `prior_zinc`, and in parallel
`protac_transfer/jobs/preprocess_combined` → `scratch_control`; then `transfer_arm`, then the two generate
jobs. Then `protac_conditional`. Then, gated, `protac_goal_directed` and the showcase.

**The enumerated library is no longer a blocker, and it is no longer the prior.** `download_data.py --source
protac_splitter` fetches the Zenodo archive and `tpddb-create-dataset.py --enumerated-zip` reads its
`PROTAC SMILES` column straight out of the zip, merging it with the real degraders into one corpus.
`protac_prior` trains on ZINC250k at cap 150; `protac_transfer` makes **one** transfer onto that combined
corpus. See `PROGRAM.md` § "The prior structure".

**max_n_nodes is 150.** Set by the task corpus maximum of 141 plus headroom, not by a percentile: the 99th
percentile is 108 and would make the real 1% tail between 108 and 141 unrepresentable. The corpus is built
with `--max-heavy-atoms 150` so the two agree, which excludes 4 degraders of 23,280 and records the count in
`PROVENANCE.json`.

**The conditioning panel is SMARCA2, AR and KRAS**, the same trio the goal-directed campaigns use, so a
conditional class and a reward target name the same molecules. 8,141 molecules, 7,449 unique once flattened,
AR 4,339 / KRAS 2,266 / SMARCA2 844, and **nothing dropped for carrying more than one class**. It was
AR / BTK / EGFR until 2026-12-13, substituted in because SMARCA2 measured 267 and missed the 300 floor; it
measures 844 now, and the substitution rule no longer applies. Why those two numbers differ is recorded as
unverified in TODO 100 — the likely cause is that 267 predates resolution through `target_symbol_map.tsv`.

## GATE before any goal-directed submission

```bash
grep -n "composite" src/graphinvent/ScoringFunction.py     # L2: must find the composite score logged
grep -n "n_generated_raw" src/metrics/_core.py             # L3: must find the truncation field
ls src/graphinvent/_metrics.py                             # L1: must NOT exist
```

All three must pass. Until then the budget curve integrates one oracle component rather than the composite
reward, and validity can exceed 1.0 on a good model. Unconditional and conditional training are unaffected and
can proceed.

---

# Part 4: the molecular glue program

Three experiments, 17 jobs. The cheapest program: glues are drug-like, median 34 heavy atoms, `max_nodes` 54.
**Run this program first.** It exercises every code path the PROTAC program uses at a fraction of the allocation,
so a pipeline bug costs hours here rather than days there.

Order: `preprocess_zinc` and `preprocess_glue` in parallel, then `prior_zinc`, then `transfer_arm` and
`scratch_control`, then the generate pair, then `mg_conditional`, then, gated, `mg_goal_directed`.

**The conditioning panel is GSPT1, VAV1 and CK1-alpha, and two of the three are thin.** 2,158 molecules, with
731 dropped for carrying more than one class, and unique once flattened GSPT1 1,634 / CK1-alpha 260 / VAV1 196 —
so **two classes sit below the 300-molecule floor** CLAUDE.md states for a conditional class. It was
IKZF1/3 / GSPT1 / RBM39 until 2026-12-13, which cleared the floor comfortably at 1,493 / 2,358 / 526. The trade
was taken deliberately, for program consistency: a panel naming three targets no other part of the program uses
produces a result nothing can be read against. **Whether a 196-molecule class can carry a conditional claim is
undecided** — settle it before training, not after the metrics come back. See TODO 100.

**`mg_goal_directed` optimizes a chemotype-selectivity classifier, not potency**, because the glue activity data
has 100 numeric DC50 rows in total and RBM39 has none. Whether to run it at all is an open question.

---

# Part 5: the battery program

Three experiments, 18 jobs, and the most blocked of the three. In dependency order the blockers are: the oracle
does not exist; PiNet2 is not installed; PubChem-120K is not distributed and
cannot be reconstructed without the supporting information; `battp30k_dipole.smi` has no extraction script, though
`Batt-P30K.h5` itself is on disk at its full 183,771,012 bytes with all 29,519 dipole labels; KBS-409 and the
F/P-holdout are not in the source repository either.

What is available from `github.com/Teoroo-CMC/Batt-SLM`: `Batt-SLM/Batt-SLM.smi` at 1.88 MB,
`Batt-SLM/filter_smiles.py`, the CPI implementation with `SolvFunc-87.csv`, and `Redox-Pot/redox_potential.py`.

So `battery_transfer` can run `preprocess_battslm`, `scratch_control` and `generate_scratch` once the download
is wired, plus `transfer_arm` and `generate_transfer` once `prior_small` has trained, and nothing else in the
program can run yet. **`scratch_control` is the arm that reproduces the published procedure** — the source work
trains directly on Batt-SLM with no transfer stage — so report the funnel from it and the transfer comparison
separately.

## KILL POINT: validate the oracle chain before it scores anything

Run the chain over KBS-409 and confirm the known weakly solvating electrolytes come out with permittivity below
10 and CPI below 0.5 while the conventional dilute electrolytes do not. Weakly solvating: MEK, 2Me-DOL, DIGDBE,
HME, MTBE, OTA. Conventional: DMA, DMF, DEF, MPC, EPC, EB, GBL, MF, EF. **If the separation does not reproduce,
nothing in the battery program runs.**

## KILL POINT: time the oracle before designing around it

The oracle has a conformer step inside it: three lowest-energy ETKDGv3 conformers, MMFF94-optimized, dipole
averaged. Time the full chain on 100 molecules and report seconds per molecule by stage before submitting
anything. 200 steps at batch 256 is 51,200 scorings, so at one second per molecule that is 14 hours of oracle
alone. If it dominates by an order of magnitude, the design changes rather than the walltime.

---

# Part 6: the baselines

Three arms, in three different states. `TEAM.md` § 5 is the same three as a reporting contract; this is how to
run the one that runs.

**Virtual screening is implemented, and it is a gate rather than a courtesy.** It is not a job type: a random
draw plus surrogate calls at milliseconds each needs no allocation.

```bash
python scripts/screen-library.py experiments/<exp>/jobs/<rl_job> --library <name>
```

It draws uniformly at random from the declared library, scores through the same `CachedOracle` the RL job uses,
and writes `results/screening_<name>.json`. Set that job's `screening_baseline_results` to the file and the
metrics layer computes the `vs_*` keys, of which `vs_delta_top10_at_<budget>` is the comparison. Run it for all
four optimization experiments; at minimum the library is a random matched-size sample from the training and
validation splits, and every library an experiment declares is reported. A generative method that does not beat a
random draw at matched budget has not demonstrated anything.

This paragraph said screening was unimplemented until 2026-12-13, which stopped being true when
`scripts/screen-library.py` landed and `_run.py` began reading `screening_baseline_results`. What is still
unimplemented is the second and harder PROTAC screen, surrogate-ranked enumeration over the recombinant library,
which is what a medicinal chemistry team would do and which a reviewer will ask for. **It is now blocked only
once**: nothing implements it. The library itself is on disk as of 2026-12-15, inside
`data/raw/protac_splitter/Datasets.zip`, and `tpddb-create-dataset.py --enumerated-zip` shows how to stream its
`PROTAC SMILES` column without extracting the archive.

**REINVENT4 and Saturn are specified and neither can run.** Two external baselines rather than one, because they
answer different questions: REINVENT4 asks whether a graph-based model matches a SMILES-based one at the same
task, and Saturn asks whether it matches a model built for sample efficiency, which is the sharper question for
any claim indexed on an oracle budget. Missing, in dependency order:

- `evaluate_external_sample` is not implemented anywhere in `src/`. Both baselines' molecules are scored by this
  repository's own metric functions, because a baseline scored by other code is not a comparison.
- No `experiments/reinvent4_*` or `experiments/saturn_*` directory exists, and no `submit_reinvent.py`. Neither
  tool is reachable from `submit.py` or from a `job_type`, by design.
- Saturn additionally needs a patch: `oracles/utils.py::construct_oracle_component` is a hard-coded name chain
  with no generic subprocess component, so our oracle cannot plug in. REINVENT4 needs none, having an
  `ExternalProcess` component already.

Six fairness conditions must all hold before either comparison is evidence: pinned version and commit; its prior
trained on the same task corpus from the same split directory; matched tuning effort, stated for both sides; its
diversity filter disabled or matched on our side, with both configurations reported; matched molecular size
constraints, which matters most for PROTAC mass; and a shared oracle cache so the call counts mean the same
thing. None is met today. A comparison failing any one of them does not go in the paper, and the conditions are
asserted by each `submit_*.py` against the mirrored job's `results/config.resolved.yaml` rather than documented
and trusted.

---

# Part 7: aggregation and the report

Three seeds per reported number, **seeds 1, 2 and 3 rather than 0, 1 and 2**. `main.py` guards seeding on
`seed > 0`, so seed 0 is never applied: two seed-0 generate runs produced different molecules. Until that is
fixed, seed 0 is not a seed.

Each seed is a committed job directory rather than something to copy by hand: `<job>_seed2` and `<job>_seed3`
exist throughout the tree. The aggregator exists too.

```bash
python scripts/aggregate-seeds.py experiments/<name>
```

It groups every `jobs/*/results/metrics.json` under the experiment by job name with the `_seed<N>` suffix
stripped, and writes `results/aggregate.json` and a matching `report.html` carrying each metric's mean, standard
deviation, per-seed values and seed list. A metric that is null in one seed is reported with the seeds that
produced a value and a count of those that did not, because a mean over two of three seeds is a different
quantity from a mean over three. This section said neither the per-seed jobs nor the aggregator existed until
2026-12-13.
