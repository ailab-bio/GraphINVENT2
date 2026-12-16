# RUN.md

**This is the file to follow. The checklist below is the whole sequence; everything after it is reference you
read only when a step needs explaining or something goes wrong.**

Three other documents answer other questions, and none is a runbook: `CLAUDE.md`, the specification, says what a
metric means; `manuscript/experiment-plan.md`, the science, says why an experiment exists; and each
`experiments/<name>/instructions.md` says what that experiment claims and how to read its output. You need none
of them to run a job.

---

# THE CHECKLIST

Work down it. Each line is one thing to do, in order; where two lines are marked **(parallel)** they do not
depend on each other. The **detail** column points at the section further down that explains the step.

## A. Get the cluster working (once, about an hour of your attention)

**Read [Storage](#storage-three-areas-and-what-belongs-in-each) before A1.** Arrhenius has three
storage areas, one of them a 30 GiB home NSC will not grow. A clone in the wrong one fails hours
later on a quota rather than immediately, and an image under `$HOME` is refused outright.

**A1 to A3 are once per PROJECT, not once per person.** If a colleague has already set this up,
your whole setup is A1 — the same `~/.bashrc` block they used, with their shared paths copied
verbatim — and then A4. **Do not rebuild the images**: both are architecture-specific and
user-agnostic, so everyone on the project runs the same two files. Step 3 opens with the check that
tells you whether they exist.

| | Do this | Once per | Done when | Detail |
|---|---|---|---|---|
| A1 | Log in; put the accounts and shared paths in `~/.bashrc` | **person** | `echo "$ARR_GPU $GI2_ROOT"` prints your account and a path under `/nobackup` | [Step 1](#step-1-log-in-and-set-up-your-shell) |
| A2 | Clone, or point at the clone that is already there | **project** | `gi2` prints `cluster-env: ready` and paths under `/nobackup` | [Step 2](#step-2-clone-into-the-project-filesystem) |
| A3 | **Build TWO Apptainer images, each in a job on its own partition** | **project** | `apptainer run --nv "$GI2_SIF_GPU" -c "import torch; print(torch.version.cuda)"` prints a version, not `None`, and `$GI2_SIF_CPU` exists | [Step 3](#step-3-build-the-environment) |
| A4 | Confirm the account and the images reached the rendered scripts | **person** | a GPU job renders `-A <project>-gpu -p gpu` with the aarch64 image, a CPU job `-A <project>-cpu -p cpu` with the x86-64 one | [Step 4](#step-4-check-the-account-and-images-reached-the-config) |
| A5 | Submit the self-test | **person** | it reports CUDA true and project storage writable from inside the image | [Step 5](#step-5-submit-the-self-test) |
| A6 | Run one tutorial job through SLURM | **person** | a `metrics.json` appears | [Step 6](#step-6-run-one-development-job-through-slurm) |
| A7 | **Measure one epoch on the GPU** and update the anchors | **project** | `scripts/estimate-walltime.py` numbers come from your hardware | [Step 7](#step-7-measure-one-epoch-on-the-gpu-before-trusting-any-walltime) |

**A1 is where every path and account in this document comes from.** The variables it writes into
`~/.bashrc` — `ARR_GPU` and `ARR_CPU` (or `NAISS_PROJECT`), plus `GI2_DATA`, `GI2_ROOT`,
`GI2_SIF_GPU` and `GI2_SIF_CPU` — are what the rest of the checklist, the self-test, the data job and
`config/defaults.yaml` read. Nothing below names a literal path, and no file in the repository holds
your project. **The storage project need not be the project your jobs charge**, so `GI2_DATA` is set
directly rather than derived from an account.

**A3 builds two images because Arrhenius is two architectures**: `gpu` is aarch64 (GH200 with Arm
Grace) and `cpu` and `fat` are x86-64 (AMD Turin), so an image built for one will not run on the
other. Two builds, once; `submit.py` picks between them per job thereafter. **Submit them as batch
jobs** — `sbatch ... scripts/build-image.sbatch gpu` and `... cpu`, both of which can queue at once
— rather than holding an interactive session through the queue. Step 3 has the commands, and [which
work asks for which node](#which-work-asks-for-which-node-and-on-which-architecture) has the rules.

**A3 also replaces four setup steps**, which is why the container is the default: the build runs
`tools/install.sh`, which downloads the 1.5 GB `ailab-bio/RetroTAC` ensemble while it still has a
network. A compute node may have none, and before the image this meant warming a cache by hand.

**Do not skip A7.** Every walltime in the repository is a laptop-CPU extrapolation until you do.
`submit.py` refuses to render a job above `slurm.max_time`, so an over-cap job fails locally instead
of being rejected by `sbatch` after its preprocess job has run — but **the Arrhenius documentation
states no maximum wall time**, pointing at `sinfo` instead, so the 72 hours inherited from Berzelius
is a placeholder. Read the real limit off `sinfo` and set `slurm.max_time` to it.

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

**Section B is once per project too**, like A2 and A3: the corpora are built
into the shared clone and everyone trains from the same ones, which is what
makes two people's numbers comparable. Joining an existing setup? Run **B5**
(`python scripts/check-experiments.py`), read the counts in B2's table against
what is on disk, and go to your program.

**Section B is all CPU work; none of it wants a GPU.** Either run it as one job:

```bash
mkdir -p logs && sbatch -A "$ARR_CPU" scripts/fetch-and-build-data.sbatch
```

which is B1, B2, B4 and B5 in order on the `cpu` partition, asking for 4 hours — see [the data
job](#the-data-job-section-b-as-one-cpu-job) for where that number comes from, and for what happens
if the compute node has no outbound network. (B3 is left out: it needs nothing from the data and
runs in seconds on a login node.) Or run the steps by hand, which is worth doing the first time,
since the counts each build prints are what you are checking:

| | Do this | Where | Done when | Detail |
|---|---|---|---|---|
| B1 | `python3 scripts/download_data.py --source tpddb --source autotpd --source zinc --source battslm --source protac_splitter` | **login node** | a `MANIFEST.json` in each `data/raw/*` | [B1 below](#b1-the-downloads) |
| B2 | Build the corpora (commands below) | interactive CPU session | the row counts below match | [B2 below](#b2-the-build-commands) |
| B3 | `python scripts/render-sbatch.py --all` | login node | `run.sbatch` files carry your project path | [Step 2.1](#step-21-re-render-every-sbatch-with-cluster-paths) |
| B4 | `python scripts/check-kekulization.py` | interactive CPU session | 0 failures on each, or you know which molecules to drop | [B4 below](#b4-the-kekulization-pre-flight) |
| B5 | `python scripts/check-experiments.py` | login node | far fewer "RESOLVE FAILED" lines than before B2, and **`0 inputs a job names that do not exist`** | — |

**The interactive CPU session, for B2 and B4:**

```bash
interactive -A "$ARR_CPU" -p cpu -n 1 -c 16 -t 04:00:00
```

**`$ARR_CPU` and `-p cpu` go together**: Arrhenius charges the CPU and fat nodes to
`<project>-cpu` and the GPU nodes to `<project>-gpu`, and the account has to agree with the
partition. (`"${NAISS_PROJECT}-cpu"` is the same string if you keep only the base.) No `--gpus` and
no `-C`: this is parsing and file writing, the `cpu` partition is x86-64, and the documentation
names no node features. **`-n 1 -c 16` rather than `--nodes=1`**, which would book all 128 cores of
a node and bill them — the scheduling page says setting `-N` at all allocates the full node.
Arrhenius defaults a job to **2 hours**, so `-t` is set explicitly. Once inside, `gi2`, and prefix each command with the **x86-64** image if you
are on the container route:

```bash
apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/check-kekulization.py
```

`salloc -A "$ARR_CPU" -p cpu -n 1 -c 16 -t 04:00:00` plus `jobsh <node>` from a second
window is the documented alternative if you want the allocation to outlive the terminal.

**Re-pull AutoTPD+ immediately before B2 and do not reuse a cached copy.** It is a
*living* database, updated monthly by its authors: two pulls hours apart on
2026-12-15 returned different files, different sha256 and different row counts
(MG 856 → 869, PROTAC 6,766 → 6,929). The `MANIFEST.json` is the only record of
which release a corpus was built from, and it **is** committed while the raw
files are not.

### The data job: section B as one CPU job

```bash
gi2                      # cd "$GI2_ROOT" && source scripts/cluster-env.sh
mkdir -p logs            # sbatch resolves -o before the script runs
sbatch -A "$ARR_CPU" scripts/fetch-and-build-data.sbatch
squeue -u "$USER"
```

It runs the downloads, the seven corpus builds, the kekulization pre-flight and
`check-experiments.py`, in that order, stopping at the first failure, and prints
the AutoTPD+ release it used so the log records which snapshot the corpora came
from. Read `logs/data-<jobid>.out` against B2's count table afterwards.

**It asks for `-p cpu`, `-c 16`, no `--gpus` and no `-C`**, and it runs the
**x86-64** image, because the `cpu` partition is x86-64 while `gpu` is aarch64.
[Which work asks for which node](#which-work-asks-for-which-node-and-on-which-architecture) is the whole
table.

**Where 4 hours comes from.** The compute is about half an hour: measured
2026-12-16, the builders' curation path costs 0.24 ms per degrader-sized
molecule, so the 1.33M-molecule combined corpus is about 6 minutes and every
other corpus is smaller, and kekulization costs 0.07 ms per drug-like molecule
and 0.17 ms per degrader-sized one, about 6 minutes over the whole corpus set.
The rest of the request is the downloads — 223.6 MB from Zenodo, 177 MB of
Batt-SLM through git-lfs, and the ZINC and TPDdb tables — over links whose
bandwidth nobody here has measured. A job that finishes early is charged for
what it used.

**Whether an Arrhenius compute node can reach the internet is undocumented**,
and this repository's container design assumes it cannot — which is why the
image build downloads everything while it still has a network. The job
therefore probes: reachable, it downloads; unreachable, it checks that a
previous login-node download left every `MANIFEST.json` in place, and either
carries on or stops naming what is missing. Running B1 on the login node avoids
the question.

### B1: the downloads

```bash
python3 scripts/download_data.py --source tpddb --source autotpd \
    --source zinc --source battslm --source protac_splitter
```

**On the login node, and with `python3` rather than the image.**
`download_data.py` imports nothing outside the standard library and shells out
to `git` and `git-lfs` — `Batt-P30K.h5` is a 183 MB LFS object — and git-lfs is
not in the image. The login node is also the one place outbound network is
documented to work.

- **MY TIME:** 10 minutes
- **WALL CLOCK:** minutes to an hour, dominated by the 223.6 MB Zenodo archive
- **CHECK BEFORE CONTINUING:** a `MANIFEST.json` in each of the five
  `data/raw/*` directories, each recording a sha256 per file. The TPDdb tables
  should be `PROTAC_main_table.txt` at 6.9 MB and `MG_main_table.txt` at 1.7 MB.
- **IF IT FAILED:** the script stops rather than substituting a source, and
  refuses a file whose sha256 differs from the one already recorded. TPDdb
  publishes no version in its files, so the manifest date is the only
  provenance these numbers will ever have. `git-lfs is not installed` is the
  one failure with an easy fix: `module avail git` on the login node.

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
molecule job is what this step prevents.

```bash
python scripts/check-kekulization.py
```

It reads every built corpus — SMILES or SDF, whichever each dataset directory
holds — prints one line each, and exits non-zero if anything failed, so the data
job above stops on it. `--corpus <path>...` checks named files instead.

Measured 2026-12-16: 0.07 ms per drug-like molecule and 0.17 ms per
degrader-sized one, so ZINC250k is about 20 seconds and the 1.33M-molecule
combined corpus about 4 minutes.

**The cage corpus is slower by four orders of magnitude per molecule, and the
cost is RDKit's parse rather than the kekulization.** Its 6,018
stereochemistry-bearing 180-heavy-atom structures had not finished after 35
minutes on this laptop, against four minutes for 1.33M degraders. Preprocessing
parses the same corpus, so this is the warning to read before submitting the
cage preprocess job. The script prints a running count every 5,000 molecules, so
a slow corpus looks different from a hung one, and `--corpus <path>...` checks
the organic corpora in a minute and leaves the cages to their own run.

**Expected: 0 failures everywhere, and two corpora now say so.** Measured
2026-12-16 with this script: ZINC250k **249,455 of 249,455** and `tpddb_glue`
**5,523 of 5,523**, zero failures each — the ZINC figure replaces an earlier
1500-molecule sample. The degrader corpora and the cages are still unmeasured,
and this is the step that measures them. If a corpus reports failures, drop those
molecules from it and rebuild — a molecule RDKit cannot kekulize is almost
always a valence-broken extraction artifact. Setting `use_aromatic_bonds: true`
for one dataset is the other option, and a poor one: it widens
`n_edge_features` to 5 and makes that dataset's checkpoints incompatible with
every other dataset's, which breaks the shared-prior structure entirely.

## C. The kill point (45 minutes, and it can end the program)

| | Do this | Done when | Detail |
|---|---|---|---|
| C1 | `bash experiments/surrogate_protac_optimization/fit.sh` | held-out R² printed for pDC50 and Dmax, three targets | [Step 2.3](#step-23-fit-the-protac-surrogates-which-is-a-kill-point) |
| C2 | `bash experiments/surrogate_protac_evaluation/fit.sh` | same, on all data | same |
| C3 | Read the R² against the mean-prediction baseline | **you have decided whether to continue** | `experiments/surrogate_protac_optimization/instructions.md` |
| C4 | `bash experiments/surrogate_mg_optimization/fit.sh` | `gspt1_selectivity.pickle` exists | [Model artifacts](#model-artifacts-no-pickle-is-in-the-clone-and-how-to-get-each-one) |

**C4 decides nothing, and F4 cannot run without it.** **No pickle is in the clone** — `*.pickle`
is gitignored with no exceptions — so every oracle in this project is either downloaded by
`tools/install.sh` or written by one of these three scripts. C1 and C2 write what
`protac_goal_directed` and `protac_selectivity` load; C4 writes `mg_goal_directed`'s reward, and
**F4 cannot run without it**. [Model
artifacts](#model-artifacts-no-pickle-is-in-the-clone-and-how-to-get-each-one) lists every
artifact, the command that produces it and what loads it.

**C is CPU work too, and the fits are not `submit.py` jobs**: a surrogate experiment is a fit script
with no `config.yaml`, so run all four `fit.sh` on the login node or in the same
`-p cpu` interactive session as B2. A random forest over a few thousand rows is minutes.

**If C3 fails, `protac_goal_directed` and `protac_selectivity` do not run.** Report that result;
do not retry it.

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

**Three preprocess runs of one corpus is correct here.** `max_n_nodes` sets the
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
which was Berzelius' documented maximum and is a placeholder on Arrhenius until
`sinfo` says otherwise. The other two ask for 48 hours. All three are **laptop-CPU extrapolations**
until A7 replaces the anchors — the CPU estimate for this job is about 128 hours,
which is where that number in the walltime table comes from, and a GPU is
expected to come in far under the 72 asked for. Expected is not measured.

So if A7's measurement says 40 epochs at cap 75 will not fit in 72 hours, the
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
`tools/splitter-cache/` is keyed by splitter model and **is not in the clone**
(`tools/.gitignore` excludes it, since it is output rather than an installed
tool), so on the cluster it starts cold whatever the laptop has. Submit it, let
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
| F4 | the optimization campaigns | **`mg_goal_directed/jobs/rl_gspt1`** is the one that runs today, once **C4** has written its reward pickle. `protac_goal_directed/jobs/rl_smarca2` needs E and C3. `protac_selectivity/jobs/rl_selectivity` and `battery_goal_directed/jobs/rl_nonf_lowdc` are blocked on artifacts nothing writes — see below | C3, F2 |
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
  which **C4 writes** -- no pickle is in the clone. Read that directory's `PERFORMANCE.md` before quoting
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

**The cluster is Arrhenius**, the NAISS system this project targets. Everything
here was written on a MacBook with no cluster access and no NVIDIA GPU: the
local commands were run, **nothing involving SLURM, CUDA or Apptainer was**. The
cluster facts come from the NSC documentation and are marked where they were
checked against it. Treat the expected output as a prediction to check.

The whole of Part 1 is about an hour of attention, with the slow parts submitted
and left.

---

## Storage: three areas, and what belongs in each

**Read this before you copy anything anywhere.** Arrhenius has three storage
areas and they are easy to confuse. Putting the clone, an image or a results
tree in the wrong one does not fail immediately — it fails hours later, on a
quota, with the job half done.

| Area | Quota / hard limit | Backed up | What belongs there |
|---|---|---|---|
| `/home/$USER` | **30 GiB / 45 GiB**, and **500,000 / 750,000 files**. NSC does not raise the home allocation | tape backups, planned or in place — the docs disagree, so do not rely on it | `~/.bashrc` and `~/.ssh`. **Nothing else** — no clone, no image, no caches, no output |
| `/nobackup/proj/disk/<project>` | per project, shared by everyone on it. **250 GiB is only the documented floor**; a real allocation is far larger, so read yours off `storagequota` | **no, and there are no snapshots: a deleted file is gone** | The clone, both images, the data, every result |
| `/nobackup/proj/flash/<project>` | the same, on faster media, for projects that have one | no | Anything I/O-bound enough to measure the difference |
| `/scratch/local` | node-local, sized in proportion to the cores allocated | no | Staging inside a job only. **Erased between jobs.** Copy anything you want to keep to `/nobackup` before the job ends |

**Quota is not the wall; the hard limit is.** `storagequota` prints both, for
bytes and for files. Usage may sit above the quota for a grace period — normally
30 days, and 90 for files while the Dardel migration runs — after which it has to
be back under; the hard limit is what a write actually fails against, and it is
inflated during the migration and will be lowered again.

Four consequences, the first being the one to act on:

- **The file count is the column that runs out first.** Check `storagequota` for
  files, not only bytes: on a project that has been running a while the file
  count is typically near its quota while the bytes are nowhere near theirs.
  `storagereport /nobackup/proj/disk/<project>` finds the cold data when it gets
  tight. It is also why the environment is a container: a conda tree is a hundred
  thousand small files, an Apptainer image is one.
- **There is no global scratch file system.** `/scratch/local` exists only
  inside a job and is erased between jobs, so anything staged there must be
  copied back before the job ends.
- **Project storage has no backup and no snapshots.** Raw downloads are
  re-fetchable and derived files rebuildable, which is why neither is committed.
  A trained checkpoint is neither, and the documentation's own advice is to keep
  copies of anything important off the cluster.
- **Apptainer refuses to run an image stored under `$HOME`**, so the images
  belong on project storage regardless of quota.

### Two accounts, and a storage project that need not match either

**The GPU nodes are charged to `<project>-gpu` and the CPU and fat nodes to
`<project>-cpu`.** The account has to agree with the partition the job asks for,
and a submission with no `-A` is rejected outright. Supply them either way:

- **`$ARR_GPU` and `$ARR_CPU`**, the two whole strings. Nothing is derived, so
  what reaches `#SBATCH -A` is what you maintain. This is what `config/defaults.yaml`
  reads into `slurm.account_gpu` and `slurm.account_cpu`, and it wins when set.
- **or `$NAISS_PROJECT`**, the base with no suffix, which `submit.py` suffixes
  per job from the same `gpus` value it picks the partition from.
  `scripts/cluster-env.sh` refuses a base that already carries a suffix, since
  that would send every job to one partition's account.

**Do not derive a storage path from any of them.** An Arrhenius project name is
also a directory name under `/nobackup/proj/disk`, which makes it tempting — but
**the compute allocation and the storage allocation can be different projects**,
and a group often keeps its data in a shared subdirectory rather than under
`$USER`. `$GI2_DATA` is therefore its own value, set directly, and nothing in
the code builds it from an account.

**None of these appears in this repository**, which is public: a project name
identifies a funded allocation. All are read from your shell.

---

## Step 1: log in and set up your shell

```bash
ssh <username>@login.hpc.arrhenius.naiss.se
```

Expect `Password:` and then `Verification code:` — a NAISS allocation uses a
password plus two-factor. A EuroHPC allocation logs in through the EFP SSH CA
instead. `tl.hpc.arrhenius.naiss.se` is the ThinLinc server if you want a
desktop.

### First person on the project, or joining one?

**Joining is the short path.** Everything expensive — the two images and the
corpora — is built once per project and shared, so a second person sets up a
shell and goes straight to Step 4:

| | First person | Joining |
|---|---|---|
| A1, this step | writes the `~/.bashrc` block and **chooses** the shared paths | writes the same block, **copying the shared paths verbatim** |
| A2, the clone | clones the repository | it is already there; nothing to do |
| A3, the images | builds both, about an hour each | **skip entirely** |
| A4 onward | as written | as written |
| section B, the data | builds the corpora | already built; check the counts and move on |

Ask whoever set the project up for three strings — `$GI2_DATA`, `$GI2_SIF_GPU`
and `$GI2_SIF_CPU` — and paste them as they are. Everything else below is yours.

### What only you know

```bash
projinfo          # the projects you can charge, and their directory names
storagequota      # how much room the project has -- in BYTES AND IN FILES
```

Your accounts come from `projinfo`: jobs charge `<project>-gpu` or
`<project>-cpu` depending on the partition. **The storage project need not be
the project your jobs charge**, which is why the paths below are set directly
rather than derived from an account.

### The accounts and paths, into .bashrc

Paste these two blocks. Each only appends to a file, and each has a `grep` guard,
so pasting twice is safe and anything you already have is left alone. The quoted
heredoc marker keeps `$GI2_DATA` **unexpanded** in the file, so the paths built
from it resolve in each new shell rather than being frozen now:

```bash
grep -q 'ARR_GPU=' ~/.bashrc || cat >> ~/.bashrc <<'EOF'

# --- Arrhenius accounts: what each partition charges ------------------------
# The whole strings, one per partition: `sbatch -A` needs the suffix to agree
# with the partition, and submit.py reads these straight through. `projinfo`
# prints the project they are built from.
export ARR_GPU=CHANGEME_project-gpu      # the gpu partition
export ARR_CPU=CHANGEME_project-cpu      # the cpu and fat partitions
EOF

grep -q 'GI2_ROOT' ~/.bashrc || cat >> ~/.bashrc <<'EOF'

# --- GraphINVENT2: SHARED. Identical for everyone on the project ------------
# Set once by whoever goes first; everyone after copies these three verbatim.
# GI2_DATA is a STORAGE project, which need not be the project the jobs charge,
# and a shared group directory is as valid as a per-user one. Shape:
#   /nobackup/proj/disk/<storage project>/<whatever the group uses>
export GI2_DATA=CHANGEME_absolute_path_under_nobackup

# The two images: built once per project, read by everyone. Architecture, not
# identity, is what makes them two -- gpu is aarch64 (GH200 with Arm Grace),
# cpu and fat are x86-64 (AMD Turin) -- so there is nothing per-person in them
# and nobody should build their own. submit.py picks per job from `gpus`.
export GI2_SIF_GPU=$GI2_DATA/graphinvent2-aarch64.sif
export GI2_SIF_CPU=$GI2_DATA/graphinvent2-x86_64.sif

# --- GraphINVENT2: the clone ------------------------------------------------
# One clone per project is the simple arrangement and the one these
# instructions assume: the corpora and the split sets then exist once, which is
# what makes two people's numbers comparable. Point this at the clone that is
# already there, or at where you are about to make it.
export GI2_ROOT=$GI2_DATA/GraphINVENT2

# Jump to the clone and check the session, in one word.
alias gi2='cd "$GI2_ROOT" && source scripts/cluster-env.sh'
EOF
```

Replace the `CHANGEME_*` placeholders with your real values —
`scripts/cluster-env.sh` refuses to proceed while any survives, so a forgotten
one fails at the next step rather than at submission — then **paste this on its
own**, since it replaces the shell and nothing after it in the same block would
run:

```bash
exec bash -l
```

**If you keep only the base project** — `export NAISS_PROJECT=<project>`, with no
suffix — that works too: `submit.py` appends `-gpu` or `-cpu` per job. Set either
the pair or the base; the pair wins when both are set, and
`scripts/cluster-env.sh` checks that one route is complete.

- **MY TIME:** 8 minutes
- **WALL CLOCK:** immediate
- **DEPENDS ON:** nothing
- **CHECK BEFORE CONTINUING:**
  ```bash
  echo "$ARR_GPU | $ARR_CPU | $GI2_ROOT | $GI2_SIF_GPU | $GI2_SIF_CPU"
  ```
  Five non-empty values: two accounts differing only in their `-gpu` / `-cpu`
  suffix, and three paths under `/nobackup`. And `storagequota` reports room in
  **both** columns — budget tens of GB for a drug-like dataset and about 7 GB
  for the combined PROTAC corpus once preprocessed, and remember that the FILE
  count is the quota that usually runs out first.
  [Storage](#storage-and-the-data-root) has the arithmetic.
- **IF IT FAILED:** a placeholder left unedited shows up as `CHANGEME_` in the
  output. Two accounts that differ by more than the suffix are two different
  projects — check which one has the GPU hours. No storage directory at all
  means no allocation to write into, and nothing below works; a GPU allocation,
  a CPU allocation and a storage allocation are three separate grants and this
  project needs all three.

**Why these live in `~/.bashrc` rather than being derived per session.** Three
things outside your terminal read them: `sbatch` copies your environment into the
batch job, `config/defaults.yaml` expands the `${...}` values when a config layer
is read, and `scripts/fetch-and-build-data.sbatch` picks its interpreter from
`$GI2_SIF_CPU`. Variables that existed only in sourced sessions would make all
three depend on remembering to source. The `GI2_*` names are this project's, so
they cannot collide with another project's roots in the same file.

**Nothing per-person is edited into a tracked file.** This repository is public
and a project name identifies a funded allocation, so `config/defaults.yaml`
ships `account_gpu: ${ARR_GPU}`, `account_cpu: ${ARR_CPU}`,
`account: ${NAISS_PROJECT}` and the two `container_*` keys as `${GI2_SIF_GPU}` /
`${GI2_SIF_CPU}`, and reads every one of them from your shell. On a laptop, where
none is set, each resolves to null.

---

## Step 2: clone into the project filesystem

**Joining an existing setup? There is nothing to do here.** Type `gi2`; if it
prints `cluster-env: ready` you are in the clone and can go to Step 4.

The first person makes it:

```bash
mkdir -p "$GI2_DATA"
cd "$GI2_DATA"
git clone <repo-url> GraphINVENT2
cd GraphINVENT2
source scripts/cluster-env.sh
```

`scripts/cluster-env.sh` is the per-session check. It confirms the accounts and
paths are set, points Apptainer's cache away from your 30 GiB home, prints what
the session has, and **refuses to succeed if the working directory is not under
`/nobackup`**. Source it at the start of every session, or type `gi2`, which is
the alias for doing both.

**One clone, shared, is what these instructions assume**, because the corpora and
the split sets then exist once and two people's numbers are comparable. Two
conventions make that safe, and they are worth agreeing before anyone submits:

- **One person per program.** Each program's jobs write into their own
  `experiments/<program>/jobs/*/results/`, so distinct programs never collide.
  Two people running the *same* job would: the second run moves the first's
  results into `_previous_run_*` rather than refusing.
- **One person pulls.** The repository is bind-mounted into the running
  container, so a `git pull` changes the code under every job that starts after
  it. Pull when nothing is queued, and tell the others.

A per-person clone is the alternative, and it costs you the shared datasets:
`data_root` defaults to `data/datasets` inside the clone, so a second clone
either rebuilds every corpus — hours, and its splits are not guaranteed to match
— or overrides `data_root`, which is a tracked key and therefore a decision for
the whole project rather than one person.

- **MY TIME:** 2 minutes, or none if the clone exists
- **WALL CLOCK:** under a minute
- **DEPENDS ON:** 1
- **CHECK BEFORE CONTINUING:** `cluster-env: ready` and the paths it prints, all
  under `/nobackup`. Then `pwd -P` equals `$GI2_ROOT` and contains **no
  spaces**.
- **IF IT FAILED:** the guard prints what it expected and how to move a clone
  that landed in the wrong place. A clone elsewhere under `/nobackup` is
  reported as a mismatch rather than refused, since `submit.py` renders absolute
  paths from wherever it is run. A path containing spaces breaks the editable install,
  which is why the laptop copy runs `python submit.py` from the repo root; on
  the cluster, avoid it.

---

## Step 3: build the environment

**Check whether this is already done — it is once per project, not per person.**

```bash
ls -l "$GI2_SIF_GPU" "$GI2_SIF_CPU"
apptainer exec "$GI2_SIF_CPU" python -c "import torch; print(torch.__version__)"
```

Two readable files and a version number mean **you are finished with Step 3**;
go to Step 4. The second command deliberately names the **x86-64** image, since
that is the one a login node can run; **the aarch64 image gives
`exec format error` anywhere but a `gpu` node**, which is the architecture split
doing its job rather than a broken image. To check that one, run it inside a
`gpu` allocation — the same one that built it will do. The images carry nothing per-person — the only thing that makes
them two is the architecture of the partition each runs on — so a second copy
would be 8–10 GB of identical bytes on storage with no backup, and one more
thing to keep in step when `uv.lock` moves.

**`Permission denied` means the permissions, not the build.** Whoever built them
should make them group-readable, and every directory on the path traversable:

```bash
chmod 0644 "$GI2_SIF_GPU" "$GI2_SIF_CPU"
chmod 0755 "$GI2_DATA"
```

**When `uv.lock`, `pyproject.toml` or `tools/install.sh` changes, ONE person
rebuilds both and tells the others.** Nothing checks the images against the lock,
so a stale image is a silently old environment for everyone sharing it.

---

**The container is how a cluster job runs, and there are two of them**, because
the `gpu` partition is aarch64 and `cpu`/`fat` are x86-64. The Arrhenius
documentation is explicit: "build your container on the right node type ... if
you are going to use it for the GPU partition build it in a job on the GPU
partition." Each build therefore runs on its own partition — as a batch job
below, or interactively if you want to watch. They are independent, and both can
queue at once.

### As a batch job, which is the route to prefer

A build needs a node of the right architecture, not a person watching it, so
there is no reason to hold an interactive session through the queue:

```bash
gi2                      # cd "$GI2_ROOT" && source scripts/cluster-env.sh
mkdir -p logs
sbatch -A "$ARR_GPU" -p gpu --gpus=1   -t 03:00:00 scripts/build-image.sbatch gpu
sbatch -A "$ARR_CPU" -p cpu -n 1 -c 16 -t 03:00:00 scripts/build-image.sbatch cpu
```

Both can queue at once; they write to different files and share nothing.
`logs/build-<jobid>.out` carries the whole `%post` transcript, and the job ends
by printing the new image's architecture and torch version — the check A3 asks
for, run while a node of the right kind is still under it, which matters because
**the aarch64 image cannot be checked from a login node at all**.

`scripts/build-image.sbatch` takes `gpu` or `cpu` and refuses to build the wrong
one: it compares `uname -m` against the architecture that target implies and
stops if they disagree. Submitting the `gpu` build to the `cpu` partition would
otherwise write an x86-64 image to `$GI2_SIF_GPU` and fail every training job
with `exec format error`, hours later.

Three hours is generous for a build whose cost is network — torch, a 1.48 GiB
REINVENT4 clone and the 1.5 GB RetroTAC ensemble — and a job that finishes early
is charged for what it used.

### Or interactively, if you want to watch it

**Paste each `interactive` line on its own** — it replaces your shell, so
nothing after it in the same block would run.

**The aarch64 image, for the `gpu` partition:**

```bash
interactive -A "$ARR_GPU" -p gpu --gpus=1 -t 01:00:00
```

```bash
gi2                                    # cd "$GI2_ROOT" && source scripts/cluster-env.sh
mkdir -p "$APPTAINER_CACHEDIR"
apptainer build --fakeroot "$GI2_SIF_GPU" container/graphinvent.def
exit
```

**The x86-64 image, for the `cpu` partition**, which every `preprocess` job and
the data-build job run on:

```bash
interactive -A "$ARR_CPU" -p cpu -n 1 -c 16 -t 01:00:00
```

```bash
gi2
mkdir -p "$APPTAINER_CACHEDIR"
apptainer build --fakeroot "$GI2_SIF_CPU" container/graphinvent.def
exit
```

One definition, two images: `container/graphinvent.def` resolves its own torch
wheel per architecture and asserts the result, so the difference is in what the
build produces rather than in what you type.

What each line is for:

- **`-A` with the matching suffix**, because the account has to agree with the
  partition: `-gpu` reaches the GPU nodes and `-cpu` the CPU and fat ones.
- **`--gpus=1`, and no `--nodes` or `-N`.** Two separate traps, both of which
  quietly bill you for a whole node. `salloc` with no `--gpus` allocates **every
  GPU on the node** — "A number of GPUs not specified. Allocating 4 per node for
  a total of 4 GPUs", observed 2026-12-16 — and the Arrhenius scheduling page
  says setting `-N` at all "will allocate the full node for you". An hour of
  this build is then 4 GPU-hours instead of 1, and it waits for a whole free
  node rather than a slice. **The build needs no GPU whatsoever**: `%test` only
  asserts `torch.version.cuda`, which is a property of the wheel, so what the
  `gpu` partition is for here is its aarch64 *architecture*. `--gpus=1` is the
  smallest request that partition takes.
- **`-n 1 -c 16` on the CPU side**, for the same reason: cores are billed
  individually on a shared CPU node, and a bare `--nodes=1` books all 128.
- **`--fakeroot`**, the unprivileged build. **Unverified on Arrhenius**: the
  documentation says Apptainer can build but does not say whether `--fakeroot`
  is permitted. If it is refused, try without it, and fall back to the native
  install below.
- **`$APPTAINER_CACHEDIR` under `/scratch/local`**, set by `cluster-env.sh`.
  Apptainer's cache defaults to `~/.apptainer`, and an 8–10 GB image against a
  30 GiB home quota fails partway through — and eats into a 500,000-file quota
  on the way.
- **`$GI2_SIF_GPU` / `$GI2_SIF_CPU`**, which put the images on project storage.
  Arrhenius refuses to run an image stored under `$HOME` at all.
- **`exit`**, which releases the allocation. An interactive session is charged
  for its whole wall time whether or not you are using it.

Both images are gitignored, and copying one between the two partitions defeats
the reason there are two.

Each image holds the project's dependencies resolved from `uv.lock`, plus
PROTAC-Splitter, RetroTAC and REINVENT4 in their own interpreters and the
RetroTAC ensemble weights, so a compute node needs no network at all. What it
does not hold is the repository or the data: both are bind-mounted, so editing
a config or a source file takes effect without a rebuild. **Rebuild when
`uv.lock`, `pyproject.toml` or `tools/install.sh` changes** — nothing checks
that for you, and a stale image is a silently old environment rather than an
error. The header of `container/graphinvent.def` says what is inside and why.

**Why the images are not committed, and why the architecture decides.** Each is
8–10 GB and is built against the machine it runs on. On x86-64 the PyPI torch
wheel is already a CUDA build, so `uv sync --frozen` is the whole story there.
**On aarch64 it historically was not** — the wheel was CPU-only, which is why a
cu130 reinstall lived in the definition until 2026-12-15 — so the assertion is
what decides: `%post` and `%test` both check that `torch.version.cuda` is not
`None`, because a CPU-only build imports fine, runs fine, and produces correct
metrics at CPU speed rather than failing. If the aarch64 build fails that
assertion, the comment above it in `container/graphinvent.def` has the one-line
fix.

- **MY TIME:** 10 minutes, plus waiting for two interactive jobs to start
- **WALL CLOCK:** 30 to 60 minutes each, mostly downloading torch and the
  RetroTAC ensemble. Charged as the partition it runs on, so do not leave either
  session open afterwards.
- **DEPENDS ON:** 2
- **CHECK BEFORE CONTINUING:**
  ```bash
  apptainer run --nv "$GI2_SIF_GPU" -c "import platform, torch; print(platform.machine(), torch.__version__, torch.version.cuda)"
  ```
  on a `gpu` node prints `aarch64`, a version of 2.11 or higher, and a CUDA
  version that is **not** `None`; the same against `$GI2_SIF_CPU` on a `cpu`
  node prints `x86_64`. The build asserts the CUDA half in `%post` and `%test`,
  so if it got this far it has already passed once; this confirms the image you
  have is the image it built, and that you have not swapped the two.
- **IF IT FAILED:**
  - A permission error from `build` means `--fakeroot` was refused. The
    Arrhenius documentation does not say whether it is permitted; try the build
    without the flag, and if that fails too, fall back to the native install
    below and record it in `TODO.md`.
  - **Out of space, or a quota error.** Check that `$APPTAINER_CACHEDIR` is
    under `/scratch/local` and not `~/.apptainer` — `source
    scripts/cluster-env.sh` sets it, and a build started before sourcing it
    writes 8–10 GB into a 30 GiB home.
  - **`exec format error` from a job, not from the build.** The images are
    swapped: an aarch64 image on the `cpu` partition or an x86-64 one on `gpu`.
    Check `$GI2_SIF_GPU` and `$GI2_SIF_CPU` against the architecture each build
    printed.
  - `Building wheel for <package>` means a dependency fell through to a source
    build. The image carries no compiler deliberately, so this fails rather
    than compiling for twenty minutes and then failing; check that package
    against the audit rather than adding a toolchain.
  - `apptainer: command not found` — unexpected: the documentation says
    "Apptainer is available on Arrhenius to run and build containers" and names
    no module. Check `ml avail` before concluding anything.

### The native install, which is the laptop route and the cluster fallback

Apptainer does not run on macOS and a container cannot reach MPS, so **the
laptop always uses this** and the platform guarantees in `CLAUDE.md` depend on
it continuing to work. On a cluster it is the fallback for a refused build.

```bash
ml                                # what is loaded; expect nothing you did not ask for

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
route does not. Whether an Arrhenius compute node can reach the internet is not
documented, so do this on a login node before the first job that needs it:

```bash
export HF_HOME="$PWD/tools/hf-cache"
tools/RetroTAC/.venv/bin/python -c "
from retrotac.models.ensemble import RetroTAC
m = RetroTAC.from_pretrained('ailab-bio/RetroTAC', device='cpu')
print(m.predict(['CCO', 'c1ccccc1']))"
```

Four notes on this route:

- **Do not load an `hdf5` module.** The h5py wheel bundles its own libhdf5, and
  two copies in one process abort with a version mismatch.
- **Do not create a conda environment on project storage.** A conda tree is on
  the order of a hundred thousand small files against a shared file quota; this
  uv venv is a few thousand, and an image is one.
- **It needs doing twice, once per architecture**, if you want it on both
  partitions: a venv built on a Grace node does not run on a Turin one. That is
  the strongest argument for the container route.
- **Arrhenius' own build environments are the alternative to uv**:
  `GPU/buildenv-nvhpc/25.9-cu13.0` and `buildenv-intel/2025b-eb`, loaded with
  `ml`. GPU-prefixed modules load only on the GPU partition. Untried here.

**This route is the fallback, not the plan.** It carries no CUDA assertion, so a
wrong torch wheel here shows up as a job that runs at CPU speed and reports
plausible metrics; and it warms no RetroTAC cache, which is the step above.

*Unverified: that `apptainer build --fakeroot` is permitted on Arrhenius, that
uv's managed CPython 3.13 resolves there on either architecture, whether the
aarch64 torch wheel is a CUDA build, and every other wheel resolution. All
documentation-derived. No image has been built anywhere; see TODO 102.*

---

## Step 4: check the account and images reached the config

**There is nothing to edit here.** This step used to say "put your account in
`config/defaults.yaml`", which was a trap: that file is tracked, this repository
is public, and an account identifies a funded project, so the instruction and
the warning underneath it contradicted each other.

Every value is read from your environment instead. `config/defaults.yaml`
ships:

```yaml
slurm:
  account_gpu: ${ARR_GPU}           # from ~/.bashrc, Step 1. Whole strings,
  account_cpu: ${ARR_CPU}           # one per partition. These win when set.
  account: ${NAISS_PROJECT}         # or the BASE string, which submit.py
                                    # suffixes -gpu / -cpu per job.
  container_gpu: ${GI2_SIF_GPU}     # aarch64, for the gpu partition
  container_cpu: ${GI2_SIF_CPU}     # x86-64, for the cpu partition
```

A `${VAR}` in any config value is expanded when the layer is read. An **unset**
variable resolves the value to null rather than to an empty string, which is
what keeps a laptop behaving as it always did: no `$NAISS_PROJECT` there, so
`slurm.account` is null and `submit.py` raises its named error rather than
rendering `#SBATCH -A ` and letting sbatch reject the job minutes later.

So all this step does is confirm they reached the rendered scripts — **both
shapes, because the interesting part is that a GPU job and a CPU job come out
differently**:

```bash
gi2
python scripts/render-sbatch.py experiments/tutorial_unconditional/jobs/debug \
                               experiments/tutorial_preprocess/jobs/debug
grep -E '^#SBATCH -A|^#SBATCH -p|apptainer exec' \
    experiments/tutorial_unconditional/jobs/debug/run.sbatch \
    experiments/tutorial_preprocess/jobs/debug/run.sbatch
```

The training job should carry `-A <project>-gpu`, `-p gpu` and the **aarch64**
image; the preprocess job `-A <project>-cpu`, `-p cpu` and the **x86-64** one.
All three come from the job's `gpus` value, so they cannot disagree.

If one project should pay for some jobs and another for the rest, override per
experiment — and name a *variable* there too, not a literal:

```yaml
# experiments/<exp>/experiment.yaml
slurm:
  account: ${NAISS_PROJECT_OTHER}
```

An account that already ends in `-gpu` or `-cpu` is used as it stands, so an
override can name a whole string when it has to.

Give the image as an absolute path: `run.sbatch` is submitted from wherever you
are standing. The rendered `srun` line reads
`apptainer exec --nv -B <repo> -B <data_root> <your.sif> python submit.py <job>`.
`data_root` is bound only when absolute, since a relative one sits inside the
repository; `--nv` appears only on a GPU job, because the `cpu` nodes have no
NVIDIA driver to bind.

- **MY TIME:** 2 minutes
- **DEPENDS ON:** 1, 3
- **CHECK BEFORE CONTINUING:** the `grep` above prints an `#SBATCH -A` line
  carrying your account and an `apptainer exec` line carrying your image path.
- **IF IT FAILED:** an empty `#SBATCH -A`, or the "slurm.account is unset"
  error, means `$NAISS_PROJECT` is not set in *this* shell — Step 1 writes it to
  `~/.bashrc`, which a fresh login reads but a shell opened before that edit
  does not. The same goes for a missing `apptainer exec` line, which means the
  matching `$GI2_SIF_*` is unset or names an image that has not been built.
  Neither needs a file edited. An account **rejected at submission** is usually
  the suffix: check `projinfo`, and check that `$NAISS_PROJECT` does not already
  carry `-gpu` or `-cpu`, which would make the rendered account
  `<project>-gpu-cpu`-shaped nonsense. `scripts/cluster-env.sh` refuses that
  case, so sourcing it is the quicker diagnosis.

Nested config blocks merge key by key, so setting `account` alone keeps the
rest of the `slurm:` block.

---

## Step 5: submit the self-test

```bash
GRAPHINVENT_SIF="$GI2_SIF_GPU" sbatch -A "$ARR_GPU" \
    scripts/cluster_selftest.sbatch
squeue -u "$USER"
```

`GRAPHINVENT_SIF` is what makes the self-test exercise the image rather than a
venv, and this job is how you find out whether the environment the real jobs
will use works. Leave it unset only if you took the native route. The script
asks for `--gpus=1`, `-p gpu` and `-c 16`, which is the correct shape for a GPU
job here; the account is passed on the command line rather than written into the
file, for the public-repository reason, and **it needs the `-gpu` suffix** since
the account has to agree with the partition.

This tests the GPU half. The CPU half — the x86-64 image on the `cpu` partition
— is exercised by the data job in [section B](#the-data-job-section-b-as-one-cpu-job),
which prints the interpreter it chose in its first lines.

- **MY TIME:** 2 minutes to submit, 5 to read the output
- **WALL CLOCK:** under 10 minutes once it starts
- **DEPENDS ON:** 3, 4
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

## Step 6: run one development job through SLURM

```bash
python submit.py experiments/tutorial_unconditional/jobs/debug --slurm
```

- **MY TIME:** 2 minutes
- **WALL CLOCK:** a few minutes
- **DEPENDS ON:** 4, 5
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
collapse of diversity over steps is only observable as a trajectory.

*Unverified: all of it. The rendering was tested; the submission was not.*

---

## Step 7: measure one epoch on the GPU, before trusting any walltime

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
you nothing about the schedule below.)

**Paste this block on its own**, since `interactive` replaces your shell. One
GPU, which is what is being measured:

```bash
interactive -A "$ARR_GPU" -p gpu --gpus=1 -t 01:00:00
```

Then, inside it, build a subset, preprocess it, and time a single epoch:

```bash
gi2                                    # cd "$GI2_ROOT" && source scripts/cluster-env.sh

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

## Step 8: find the usable batch size

See [the batch size tuning procedure](#the-batch-size-tuning-procedure).

- **MY TIME:** 20 minutes
- **WALL CLOCK:** 30 minutes of interactive GPU time
- **DEPENDS ON:** 6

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

**The percentile rule below was retired on 2026-12-15 and the three caps are now
fixed at 75, 150 and 440**, one per prior, set by the maximum of each program's
task corpus plus headroom; `CLAUDE.md` § Hyperparameters carries the reasoning
and sparse storage is what removed the reason for a percentile. Nothing in the
checklist asks you to choose a cap. What follows is how to inspect a corpus you
are adding, which is the remaining use for it.

Preprocessing detects a percentile itself when no cap is set; a value in the
config wins, so a run stays reproducible.

```bash
python scripts/scan_features.py --corpus <your>.smi   # or the .sdf
```

That prints both the percentile and the observed maximum. On the drug-like set
here the percentile is 60 against a maximum of 72, so taking the maximum would
have made every row 44% larger for the sake of the last 1% of molecules.
Molecules above `max_nodes` are dropped before splitting and counted as
`split.n_dropped_oversized` in `preprocessing.yaml`. Check that number: if it
is far above 1% of the set, the percentile is not describing your data.

Keep the repository and the data on the project filesystem. This is the layout
the variables of [Step 1](#step-1-log-in-and-set-up-your-shell) describe:

```
/nobackup/proj/disk/$NAISS_PROJECT/$USER/  == $GI2_DATA
    graphinvent2-aarch64.sif               == $GI2_SIF_GPU, for the gpu partition
    graphinvent2-x86_64.sif                == $GI2_SIF_CPU, for cpu and fat
    GraphINVENT2/                          == $GI2_ROOT
        experiments/                       job directories and their output
        data/datasets/                     the corpora and the HDF5 files
```

`data_root` in `config/defaults.yaml` is the base for any relative
`dataset_dir`, and the default is relative, so the datasets sit inside the clone
and are already under `/nobackup`. To put them on a different filesystem, name a
variable rather than a path:

```yaml
data_root: ${GI2_DATA}/datasets
```

A job directory's outputs are written inside the job directory, so
`experiments/` follows the clone. If you need it elsewhere, either pass the job
path directly, since `submit.py` takes any path, or symlink
`experiments -> $GI2_DATA/experiments`. Nothing in the code assumes either
location.

---

## Model artifacts: no pickle is in the clone, and how to get each one

**No `.pickle` or `.pkl` is committed, anywhere**, settled 2026-12-16: both are
gitignored at the root with no exceptions. There were 625 MB of them on the
development laptop, two of those over GitHub's 100 MB blob limit, and a refit
stores the whole file again in history. A fresh clone therefore has none of the
model artifacts, and this section is the one place that says how to produce
each.

**Artifacts arrive one of two ways, and only one is reproducible
bit-for-bit:**

| | How it arrives | How it is pinned |
|---|---|---|
| **Downloaded** | `bash tools/install.sh`, which the image build runs, into `tools/hf-cache/` or `tools/pmo-oracles/` | by **revision or sha256**. Re-running it anywhere gives the same bytes |
| **Fitted here** | one of three `experiments/surrogate_*/fit.sh`, which rebuild their label tables from the committed corpora first | by **procedure**: the script, its seed and the `.log` beside the pickle. A refit after a new AutoTPD+ pull is a *different* fit, which is why the log and `PERFORMANCE.md` are committed and the pickle is not |

### Downloaded, and handled by the container build

| Artifact | Fetched by | Loaded by |
|---|---|---|
| `ailab-bio/RetroTAC`, the 27-member ensemble, 1.5 GB → `tools/hf-cache/` | first use, or the image build; **pinned to revision `d4bed92`** in `src/metrics/_retrotac.py` | `retrotac_*`, the bifunctional triage stack |
| PROTAC-Splitter's XGBoost edge classifier → `tools/hf-cache/` | `tools/install.sh` | every `warhead_*` metric, and `split_type: warhead_scaffold` |
| `tools/pmo-oracles/{drd2,jnk3,gsk3b}.pkl` | `tools/install.sh`, which also asserts each separates its own reference actives from inactives | `benchmark_sample_efficiency`'s three classifier tasks |

The no-pickles rule changes nothing here: these weights were never committed,
`tools/.gitignore` already excludes the cache, and `HF_HOME` points inside
`tools/` so nothing lands in a 30 GiB home. The image build downloads them while
it still has a network, which is why a compute node needs none.

### Fitted here — three commands

```bash
bash experiments/surrogate_protac_optimization/fit.sh   # the PROTAC reward
bash experiments/surrogate_protac_evaluation/fit.sh     # the evaluation oracle
bash experiments/surrogate_mg_optimization/fit.sh       # the MG reward
```

Each re-downloads TPDdb, rebuilds its `data/surrogates/*.tsv` label tables and
writes its pickles beside a `.log`. Minutes on a login node or in the
`cpu`-partition session of [B2](#b2-the-build-commands); nothing here needs a
GPU. What they write, and what loads it:

| Pickle | Written by | Loaded by |
|---|---|---|
| `surrogate_protac_optimization/pooled/{pdc50,dmax}.pickle` | the first script | **`protac_goal_directed`'s reward** |
| `surrogate_protac_optimization/pooled/{pdc50,dmax}_poi_grouped.pickle` | the first script | nothing: the unseen-target error estimate, read from its log |
| `surrogate_protac_optimization/<target>/{pdc50,dmax}.pickle` for SMARCA2, AR, KRAS, BCL2L1, PARP1 | the first script | nothing: per-target diagnostics, read from their logs and `PERFORMANCE.md` |
| `surrogate_protac_evaluation/<target>_pdc50.pickle` | the second script | `protac_goal_directed` and `protac_selectivity` as `evaluation_oracle` |
| `surrogate_mg_optimization/gspt1_selectivity.pickle` | the third script | **`mg_goal_directed`'s reward, all three `rl_gspt1*` jobs** |
| `surrogate_mg_optimization/gspt1_selectivity_{scaffold_grouped,descriptors_only}.pickle` | the third script | nothing: the ablation and the grouped check, read from their logs |
| `surrogate_mg_optimization/{pooled/,}<target>_{pdc50,dmax}.pickle` | the third script | nothing: every arm of the glue potency fit fails, deliberately kept as a diagnostic |

**The third command gates F4.** `mg_goal_directed` is the campaign F4 calls the
one that runs today, and its reward pickle is not in the clone, so
`surrogate_mg_optimization/fit.sh` has to run first — even though that program
needs no PROTAC surrogate. The script rebuilds its label table from the
committed corpora, so a clone can do it.

### Artifacts no script writes

- **`data/surrogates/surfactant_pcmc.pickle`** is supplied by the collaborator
  rather than fitted here, which makes it the only program oracle this
  repository neither trains nor vendors. It has not arrived; until it does,
  `surfactant_goal_directed` refuses to start, which is the specified behavior.
- **`data/surrogates/protac_delta_pdc50_oracle.pickle`**, named by
  `protac_selectivity`'s three `rl_selectivity` jobs, is **specified nowhere and
  written by nothing**. That experiment does not run; see the checklist's "What
  is NOT in this checklist".
- **`surrogate_protac_optimization/smarca2/{evaluation,optimization}.pickle`**
  are superseded names from before the artifact paths were unified. No script
  writes them, no config loads them — both experiments were repointed at
  `pooled/pdc50.pickle` and `surrogate_protac_evaluation/smarca2_pdc50.pickle` —
  and `data/surrogates/QSAR_model_example.pickle` is a zero-byte placeholder
  nothing references. All three are dead weight on the laptop that has them and
  should be deleted rather than carried.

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
| `generate` | **starts over** | Nothing, by design: a generate job is minutes, and `molecules.smi`, `molecules.likelihood` and `molecules.valid` have to line up by line number, so a half-written sample is worse than no sample |

Give `generate` a generous walltime for that reason: over-requesting costs
nothing, under-requesting costs the whole sample.

Previous outputs are not overwritten in place. A rerun moves the old
`results/` aside into a timestamped `_previous_run_*` directory first, so a
kill followed by a restart cannot leave one run's molecules beside another
run's metrics.

**That mechanism is what the one-person-per-program convention protects**, in a
shared clone: two people submitting the same job write into the same `results/`,
and the second displaces the first's into `_previous_run_*` rather than
refusing. Nothing detects it. [Step 2](#step-2-clone-into-the-project-filesystem)
has the two conventions and the per-person-clone alternative.

## The walltime estimation procedure

`-t` must be set explicitly on every job: Arrhenius defaults a job to 2 hours,
which kills a real run part-way through. There is no way to extend a running
job, so guess high -- but there is a ceiling, `submit.py` refuses to render a
script above `slurm.max_time` rather than letting `sbatch` reject it after the
preprocess job has run, and **the Arrhenius documentation does not state what
the ceiling is**: it says to read the limit off `sinfo`. Do that, and put the
answer in `slurm.max_time`; the 72 hours there now came from Berzelius.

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
measured. Re-run it after the datasets are built, then again on Arrhenius with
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
   `interactive -A "$ARR_GPU" -p gpu --gpus=1 -t 01:00:00`
   An interactive session is the right place for a sweep that leaves the GPU
   idle between runs -- and on Arrhenius nothing terminates it for that, unlike
   on Berzelius.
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

## Which work asks for which node, and on which architecture

Every allocation here is one of four shapes. **For the first two, `submit.py`
derives the partition, the account suffix and the image from the job's `gpus`
value**, so they cannot disagree and there is nothing to type:

| What | Request | Image | Who emits it |
|---|---|---|---|
| `unconditional`, `conditional`, `goal_directed`, `generate` | `-A <project>-gpu -p gpu --gpus=1 -c 16` | aarch64 | `submit.py`, from `slurm.gpus` |
| `preprocess`, battery's `funnel` — the 17 jobs with `gpus: 0` | `-A <project>-cpu -p cpu -c 16`, no `--gpus` | x86-64 | `submit.py`, from `slurm.partition_cpu` |
| the downloads, the corpus builds, the kekulization pre-flight, the surrogate fits | `-A <project>-cpu -p cpu -c 16` | x86-64 | `scripts/fetch-and-build-data.sbatch`, or your `interactive` line |
| the two image builds, the epoch measurement, the batch-size sweep | one of each, per partition | the one being built | your `interactive` line |

Three rules behind that table, each of which fails quietly:

- **The account must agree with the partition.** `<project>-gpu` reaches the GPU
  nodes, `<project>-cpu` the CPU and fat ones, and a mismatch is rejected at
  submission. `submit.py` appends the suffix, so the only way to get it wrong is
  to put a suffix in `$NAISS_PROJECT`, which `scripts/cluster-env.sh` refuses.
- **The partition decides the architecture.** `gpu` is aarch64, `cpu` and `fat`
  are x86-64, and the wrong image is an `exec format error` inside a job that has
  already queued and waited.
- **`cpu` is the default partition.** A GPU job naming no partition does not
  fail; it lands on CPU nodes with no GPU, where `device: cuda` raises inside an
  allocation. `submit.py` always emits `-p`.

`constraint` is null here, since Arrhenius documents no node features
(`sinfo -o %f` lists any). Where a cluster has them they describe GPU nodes, so
`submit.py` emits `-C` only on a GPU job: a CPU job carrying one asks for a node
that cannot exist, and SLURM leaves it pending indefinitely instead of rejecting
it.

## What the allocation is spent on

GPU-hours, CPU core-hours and storage are three separate allocations, granted
and reported separately by `projinfo`, and this project needs all three. Two
consequences:

- **They are per month and do not roll over.** What to run is therefore partly a
  question of when; the long training jobs in section D are what absorbs a
  month's GPU-hours.
- **A `gpus: 0` job spends the CPU allocation**, where cores are billed
  individually and whichever of cores and memory is larger dictates the bill.
  The 17 preprocess jobs are the bulk of it, which is why `cpus_per_task` is 16
  and not the 72 the Arrhenius GPU example shows: over the 16 committed CPU jobs
  — 68 wall hours — 72 cores would bill 4,896 core-hours against 1,088, and
  nothing here can use 72, since preprocessing is single-process RDKit except
  for `warhead_scaffold`, which pools at most 8 interpreters. On the GPU side 16
  is just under one GPU's share of a 4-GPU, 72-core Grace node, so `--gpus=1`
  does not book the whole node's CPU and block the other three.

**Two ways to be billed for a whole node without asking for one.** `salloc` and
`interactive` allocate **every GPU on the node** when no `--gpus` is given — it
says so when it happens: "A number of GPUs not specified. Allocating 4 per node
for a total of 4 GPUs" — and setting `--nodes`/`-N` at all allocates the full
node, per the scheduling page. Every `interactive` line in this document
therefore names `--gpus=1` or `-n 1 -c 16`, and none names `-N`. A batch job is
safe either way, since `submit.py` always emits `--gpus` for a GPU job and never
emits `-N`.

**Arrhenius documents no idle-GPU policy**, unlike Berzelius, where a job under
90 W of moving-average power, or holding no GPU on a GPU node, is terminated and
the owner emailed. That removes the standing risk to the `generate` jobs, whose
sequential decode leaves the GPU mostly idle. An idle GPU is still charged for
its whole wall time, which is why every `interactive` block here ends in
`exit`.

---

## Running on Berzelius instead

**Berzelius is a different cluster in every respect that matters here**, and
this project has an allocation on it too. Everything in Part 1 applies with the
changes in this table, and nothing else in this document branches.

| | Arrhenius (this document) | Berzelius Ampere |
|---|---|---|
| login | `login.hpc.arrhenius.naiss.se` | `berzelius.nsc.liu.se` |
| GPU nodes | 4 × GH200, **aarch64** Grace, 72 cores | 8 × A100 40 GB (thin) or 80 GB (fat), **x86_64**, 16 cores per GPU |
| CPU nodes | `cpu` and `fat`, x86-64 AMD Turin, 128 cores | `berzelius-cpu` |
| architectures | **two** — one image per partition | one: x86_64 everywhere, one image |
| account | `<project>-gpu` / `<project>-cpu`, suffix per partition | one account for both partitions, no suffix |
| storage | `/nobackup/proj/disk/<project>`, home 30 GiB | `/proj/<dir>/users/$USER`, home 20 GB, **and the account and the directory are different strings** |
| GPU partition named? | **yes, `-p gpu`** — `cpu` is the default | no: the default partition is the GPU one |
| node constraint | none documented | `-C thin` or `-C fat`, and `fat` costs double |
| wall-time cap | not documented; read `sinfo` | 72 hours |
| idle-GPU policy | none documented | **jobs under 90 W moving-average power, or holding no GPU on a DGX, are terminated** and the owner emailed. Exempt: the first hour, `interactive` under eight hours, any reservation, the CPU partition, whitelisted projects. `jobgraph <jobid>` shows a job's duty cycle |

So a Berzelius `slurm:` block is this document's with `partition_gpu: null`,
`partition_cpu: berzelius-cpu`, `constraint: thin`, `cpus_per_task: 16`,
`max_time: "72:00:00"`, and **one** container rather than two — set `container`
to the image and leave `container_gpu` and `container_cpu` null, since
`container` wins over both. The account there is the whole string: set
`$NAISS_PROJECT` to the Berzelius account including any suffix it already has,
and `submit.py` appends nothing, because it only appends to a string that does
not already end in `-gpu` or `-cpu`.

Three things to get right there. **Build the image on Berzelius**, in a
Berzelius interactive job: it is x86_64, so the Arrhenius CPU image is the
closer of the two, but nothing checks that and a build is an hour. **The
allocations are separate** — GPU-hours on one say nothing about the other, and
`projinfo` on each cluster reports its own. And **`berzelius-cpu` is mandatory
there**, where `-p cpu` here is merely explicit: a `gpus: 0` job left on
Berzelius' default partition is terminated by the policy in the last row.

**Berzelius Hopper is a third cluster**, not a partition of Berzelius Ampere:
its own login host (`berzelius-hopper.nsc.liu.se`), its own allocation, 8 × H200
at 141 GB, 14 cores per GPU, no node constraint, and `berzelius-hopper-cpu` as
its CPU partition. Everything in the Berzelius column applies with those five
substitutions.

---

## What this repository assumes about the node

Recorded here because these are the settings a cluster run depends on and the
laptop never exercises. Everything in this section was reasoned from the code
and the NAISS Arrhenius documentation; **none of it has been run on the
cluster.**

### Thread counts are set from `slurm.cpus_per_task`

`config/slurm.sh.template` exports `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
`OPENBLAS_NUM_THREADS` from `slurm.cpus_per_task`, which defaults to **16** --
just under one GPU's share of a 4-GPU, 72-core Grace node, and a sane number on
a 128-core Turin one. Left unset, the OpenMP runtimes behind torch, numpy and
RDKit size their pools from the node's full core count -- 72 on a Grace node,
**128** on a Turin one -- rather than from the cpuset the job was allocated — oversubscription that is both antisocial on a shared node
and slower than the correct count. PyTorch takes its intra-op thread count from
`OMP_NUM_THREADS`, so no code change is involved.

If you want a different number, change `slurm.cpus_per_task`; do not export the
variables by hand, because then two places disagree. For a job whose bottleneck
is single-threaded graph construction rather than linear algebra, a smaller
number may be faster — measure before changing it.

### A requested accelerator that is absent is now fatal under SLURM

`device: cuda` with no CUDA available falls back to CPU when you run
interactively, so a laptop runs any job directory unchanged. **Inside a SLURM
allocation it raises instead** -- which on Arrhenius is also what catches a
training job that landed on the default `cpu` partition because its `-p gpu` was
lost somewhere. This matters because the failure mode is silent:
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
  `/nobackup` it will find nothing, delete nothing, and report success. Clean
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
went with that cluster -- and Arrhenius is back as of 2026-12-16, so the
question is live again. On x86_64 the PyPI wheel is already a CUDA build, so
`uv sync --frozen` installs exactly the lock and nothing is layered over it; on
the aarch64 GPU partition the image's own assertion decides, and the fix if it
fires is in `container/graphinvent.def` rather than in the lock. `pyproject.toml` still pins `torch>=2.11`, and the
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
- **DEPENDS ON:** Part 1 step 4, because the account must be set
- **CHECK BEFORE CONTINUING:** `grep -c /nobackup experiments/protac_goal_directed/jobs/rl_smarca2/run.sbatch`
  returns a non-zero count, and no sbatch file contains `/Users/`. The versions committed to the repository were
  rendered on a MacBook and point at it, which is why this step exists and why it comes before any submission.
- **IF IT FAILED:** `slurm.account is unset` means Part 1 step 1 did not take. No `experiment.yaml` sets an
  account any more -- all 17 did until 2026-12-15, with a real one, which does not belong in a public repo. The
  value comes from `config/defaults.yaml` or from a per-experiment override you add yourself.

## Step 2.2: the downloads and the corpora

**The commands are in the checklist and only there**, as [B1](#b1-the-downloads)
and [B2](#b2-the-build-commands), or as the one job in
[the data job](#the-data-job-section-b-as-one-cpu-job). This section used to
carry a second copy of both, which drifted: it named two sources where
`download_data.py` now has five, omitted `--max-heavy-atoms` from every build,
and quoted counts from before the 2026-12-15 restructure. Two sets of build
commands that disagree are worse than one.

What does not appear there, and is worth reading once:

**The deduplication is real, and the flattening is what makes it look wrong.**
The build deduplicates on isomeric canonical SMILES, and on that basis the real
degrader table has zero duplicates, which looks implausible for patent-sourced
data and has been questioned as a silently failed deduplication. It has not
failed: fed three spellings of ethanol it returns one molecule. But
`use_chirality` is false, so the model trains on flat graphs, and flattening
collapses 1,578 PROTACs and 295 glues — the training-set size is the flattened
one. Tautomers are normalized by neither path, which is a separate and
unaddressed gap.

**Still not wired into `download_data.py`**, and therefore blockers for the
experiments that need them: PubChem-120K, KBS-409 and the F/P-holdout. The
PROTAC-Splitter enumerated library, Batt-SLM and Batt-P30K were on this list
until 2026-12-15 and are now fetched by `--source protac_splitter` and
`--source battslm`.

**PROTAC-DB is unreachable from the development machine** over both https and
http: both time out at the connection level with zero bytes received, so this is
not the `http://` error a previous pass was suspected of making. Try it from the
cluster, which sits on a different network.

## Step 2.3: fit the PROTAC surrogates, which is a kill point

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
- **DEPENDS ON:** B2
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

**Virtual screening is implemented, and every optimization experiment is gated on it.** It is not a job type: a random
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
