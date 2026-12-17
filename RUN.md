# RUN.md

**The runbook, for everyone on the project.** Sections A to E below are the shared sequence, run once; after
that each program has its own section under [Programs: who runs what](#programs-who-runs-what), with an owner.
Everything past the checklist is reference — read it when a step needs explaining or something breaks.

**Joining a project that is already set up?** Your setup is [Step 1](#step-1-log-in-and-set-up-your-shell) and
nothing else: the images and the corpora are built once and shared. Then go to your program.

Three other documents answer other questions, and none is a runbook: `CLAUDE.md`, the specification, says what a
metric means; `manuscript/experiment-plan.md`, the science, says why an experiment exists; and each
`experiments/<name>/instructions.md` says what that experiment claims and how to read its output.

---

# THE CHECKLIST

Each line is one thing to do, in order; **(parallel)** marks lines that do not depend on each other. The
**detail** column points at the section that explains the step, and the **once per** column at whether it is
yours to do or the project's.

## A. Get the cluster working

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
| A7 | Run the PROTAC smoke chain end to end | **project** | four jobs, a `metrics.json` from each | [Step 9](#step-9-the-smoke-chain-preprocess-to-rl-on-committed-data) |
| A8 | **Measure one epoch on the GPU** and update the anchors — **after B2** | **project** | `scripts/estimate-walltime.py` numbers come from your hardware | [Step 7](#step-7-measure-one-epoch-on-the-gpu-before-trusting-any-walltime) |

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

**Do not skip A8.** Every walltime in the repository is a laptop-CPU extrapolation until you do.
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

**On the cluster, `python` means inside the image, on a login node as much as in a job.** Unless you
took [the native install](#the-native-install-which-is-the-laptop-route-and-the-cluster-fallback),
nothing is installed natively on Arrhenius: the environment is the x86-64 image on a login node and on
`cpu`, the aarch64 one on `gpu`. A bare `python scripts/<anything>.py` on a login node therefore stops at
`ModuleNotFoundError: No module named 'numpy'`, which is the first third-party import
`parameters.config` reaches rather than a problem with numpy. Prefix it with the x86-64 image, and note
that this makes every such step depend on A3:

```bash
apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/render-sbatch.py --all
```

`scripts/download_data.py` is the one exception, and is written to the standard library alone so it can
be: it runs as plain `python3` because the login node is where the outbound network is.

## B. Build the data

**Section B is once per project too**, like A2 and A3: the corpora are built
into the shared clone and everyone trains from the same ones, which is what
makes two people's numbers comparable. Joining an existing setup? Run **B5**,
read the counts in B2's table against what is on disk, and go to your program.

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
| B3 | `apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/render-sbatch.py --all` | login node | `run.sbatch` files carry your project path | [Step 2.1](#step-21-re-render-every-sbatch-with-cluster-paths) |
| B4 | `apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/check-kekulization.py` | interactive CPU session | 0 failures on each, or you know which molecules to drop | [B4 below](#b4-the-kekulization-pre-flight) |
| B5 | `apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/check-experiments.py` | login node | far fewer "RESOLVE FAILED" lines than before B2, and **`0 inputs a job names that do not exist`** | — |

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

- **TIME:** 10 minutes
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
# Every one of these needs the environment, which on Arrhenius means the
# x86-64 image: `gi2` first, then prefix each command with it.
SIF="apptainer exec -B $GI2_ROOT -B $GI2_DATA $GI2_SIF_CPU"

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
$SIF python scripts/zinc-create-dataset.py --output data/datasets/zinc250k
# Expect: 249455 usable, 0 unparseable, 0 multi-fragment, 0 over the size cap.

# The PROTAC task corpus: real degraders AND the enumerated recombinant library,
# merged into ONE corpus and deduplicated on canonical SMILES. This is what the
# single transfer stage trains on.
$SIF python scripts/tpddb-create-dataset.py --modality protac \
    --max-heavy-atoms 150 \
    --enumerated-zip data/raw/protac_splitter/Datasets.zip \
    --output data/datasets/tpddb_protac_combined/

# The real degraders alone. Still needed: the conditional, goal-directed and
# selectivity experiments all read it.
$SIF python scripts/tpddb-create-dataset.py --modality protac \
    --max-heavy-atoms 150 --output data/datasets/tpddb_protac/

# The glue task corpus.
$SIF python scripts/tpddb-create-dataset.py --modality glue \
    --max-heavy-atoms 75 --output data/datasets/tpddb_glue/

# The two CONDITIONAL corpora, which are different datasets and not a flag on
# the ones above: the class columns change the HDF5.
$SIF python scripts/tpddb-create-dataset.py --modality protac --max-heavy-atoms 150 \
    --conditioning-classes SMARCA2,AR,KRAS \
    --output data/datasets/tpddb_protac_cond/
$SIF python scripts/tpddb-create-dataset.py --modality glue --max-heavy-atoms 75 \
    --conditioning-classes GSPT1,VAV1,CSNK1A1 \
    --output data/datasets/tpddb_glue_cond/

# Battery and cages.
$SIF python scripts/battslm-create-dataset.py
$SIF python scripts/battp30k-create-dataset.py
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
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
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

## C. Fit the surrogates — the kill point

| | Do this | Done when | Detail |
|---|---|---|---|
| C1 | `bash experiments/surrogate_protac_optimization/fit.sh` | held-out R² printed for pDC50 and Dmax, three targets | [Step 2.3](#step-23-fit-the-protac-surrogates-which-is-a-kill-point) |
| C2 | `bash experiments/surrogate_protac_evaluation/fit.sh` | same, on all data | same |
| C3 | Read the R² against the mean-prediction baseline | **you have decided whether to continue** | `experiments/surrogate_protac_optimization/instructions.md` |
| C4 | `bash experiments/surrogate_mg_optimization/fit.sh` | `gspt1_selectivity.pickle` exists | [Model artifacts](#model-artifacts-no-pickle-is-in-the-clone-and-how-to-get-each-one) |

**C4 decides nothing, and `mg_goal_directed` cannot run without it.** **No pickle is in the clone** — `*.pickle`
is gitignored with no exceptions — so every oracle in this project is either downloaded by
`tools/install.sh` or written by one of these three scripts. C1 and C2 write what
`protac_goal_directed` and `protac_selectivity` load; C4 writes `mg_goal_directed`'s reward, and
**that campaign cannot run without it**. [Model
artifacts](#model-artifacts-no-pickle-is-in-the-clone-and-how-to-get-each-one) lists every
artifact, the command that produces it and what loads it.

**C is CPU work too, and the fits are not `submit.py` jobs**: a surrogate experiment is a fit script
with no `config.yaml`, so run all four `fit.sh` on the login node or in the same
`-p cpu` interactive session as B2, each inside the x86-64 image like every other `python` here —
`apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" bash experiments/<name>/fit.sh`. A
random forest over a few thousand rows is minutes.

**If C3 fails, `protac_goal_directed` and `protac_selectivity` do not run.** Report that result;
do not retry it.

C is independent of D and E. It gates the optimization campaigns only, so start
it whenever and do not let it hold up the priors.

## D. Train the three priors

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

## E. Hand over to the programs

Sections A to D are shared. From here each program is its own section under
[Programs: who runs what](#programs-who-runs-what), with an owner, a submit
order and its own gate.

| | Submit | Waits on |
|---|---|---|
| E1 | `protac_transfer/jobs/preprocess_combined` — **start this before anything in D** | B2, B4 |
| E2 | the remaining `*/jobs/preprocess_*` | B2 |
| E3 | each program's `transfer_arm` and `scratch_control` **(parallel)** | D for the arm, E2 for the control |
| E4 | the conditional models **(parallel)** | E2 |
| E5 | the optimization campaigns, plus `screen-library.py` for each | C, E3, and each program's own gate |
| E6 | every remaining `*/jobs/generate_*`, then `aggregate-seeds.py` per experiment | E3, E4, E5 |

**E1 first, before D, because it is the long pole of the whole run.**
`split_type: warhead_scaffold` decomposes all ~1.32M molecules with
PROTAC-Splitter to group them by warhead scaffold, at 0.143 s each across 8
interpreters, and the cache starts cold. Days, not hours. `protac_conditional`
uses `split_type: scaffold` and is unaffected, as are the three non-bifunctional
programs.

**`scratch_control` waits on no prior**, so submitting it alongside the
preprocess jobs saves a day. For battery and surfactant it **is** the published
procedure, so the funnel is reported from it and the transfer comparison
separately.

**What "it worked" looks like** for a transfer pair: `transfer_arm` reaches a
lower validation loss in fewer epochs than `scratch_control`, and its sample's
heavy-atom distribution overlaps the task corpus rather than ZINC's. **Both arms
converging to the same loss is a result, not a bug** — and a live possibility for
PROTAC, whose base:task ratio is inverted at 0.19 : 1.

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

Part 1 is about an hour of attention; the slow parts are submitted and left.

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

Three consequences:

- **The file count runs out before the bytes do.** Check `storagequota` for
  files, and `storagereport <dir>` for cold data when it gets tight. It is also
  why the environment is an image — one file — rather than a conda tree.
- **Project storage has no backup and no snapshots.** Raw downloads are
  re-fetchable and derived files rebuildable, which is why neither is committed;
  **a trained checkpoint is neither**.
- **Apptainer refuses to run an image stored under `$HOME`.**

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

- **TIME:** 8 minutes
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

- **TIME:** 2 minutes, or none if the clone exists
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

Four things in those lines are not obvious:

- **`--gpus=1`, and never `--nodes`/`-N`.** Without `--gpus`, `salloc` allocates
  every GPU on the node — "Allocating 4 per node for a total of 4 GPUs" — and
  `-N` allocates the full node outright. The build needs **no** GPU: `%test`
  only asserts `torch.version.cuda`, a property of the wheel, so the `gpu`
  partition is here for its aarch64 architecture alone.
- **`$APPTAINER_CACHEDIR` on `/scratch/local`**, set by `cluster-env.sh`. The
  default is `~/.apptainer`, and 8–10 GB does not fit a 30 GiB home.
- **The images go on project storage.** Apptainer here refuses to run one from
  `$HOME` at all.
- **`--fakeroot` is unverified on Arrhenius.** The docs say Apptainer can build
  and not whether this is permitted; if it is refused, try without it, then the
  native install below.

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

- **TIME:** 10 minutes, plus waiting for two interactive jobs to start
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

**The aarch64 image was built on Arrhenius and runs, 2026-12-17.** The self-test
in Step 5 reports Python 3.13.18 on aarch64 from `/opt/.venv/bin/python`,
`torch 2.14.1+cu130` with CUDA 13.0 on a GH200, rdkit 2026.09.1, h5py 3.16.0 and
xgboost 3.4.1 — so the build is permitted, uv's CPython resolves, **the aarch64
wheel is a CUDA build**, and the `%post` assertion that would have caught the
alternative never fired.

*Still unverified: the x86-64 image, and whether PROTAC-Splitter and RetroTAC
import inside either. See TODO 102.*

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
apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/render-sbatch.py \
    experiments/tutorial_unconditional/jobs/debug \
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

- **TIME:** 2 minutes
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

### Submitting on Arrhenius: render inside the image, `sbatch` outside it

**`python submit.py <job> --slurm` is the laptop command and does not work on a
login node here**, which is why every submission below is two steps rather than
one. It does two things in one process: it renders `run.sbatch`, which needs the
dependencies, and then shells out to `sbatch`, which needs a SLURM client.
Arrhenius gives each of those to a different place. The dependencies are only in
the image; the image sets its own `PATH` and nothing binds a `sbatch` into it. So
the two halves are run separately:

```bash
apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/render-sbatch.py \
    experiments/<exp>/jobs/<job>            # inside the image: writes run.sbatch
sbatch experiments/<exp>/jobs/<job>/run.sbatch   # outside it: the host's sbatch
```

**In practice only the second line is the submission**, because B3 renders every
job in the tree at once. The first line is there for the one case that matters:
**a config you edited is not in `run.sbatch` until you re-render it.** `--slurm`
could not be stale because it rendered and submitted in one breath; this can be,
so re-run B3 after editing any `config.yaml` or `experiment.yaml`, and after
`estimate-walltime.py --write`, which edits every walltime in the tree.

B3 renders the whole tree in seconds, so when in doubt re-render rather than read
the file to decide.

*Unverified, and worth one command to settle: whether NSC binds a SLURM client
into containers. `apptainer exec "$GI2_SIF_GPU" which sbatch` answers it — the
aarch64 image exists as of 2026-12-17, the x86-64 one may not yet. If it prints a
path, `submit.py --slurm` works from inside the image and you may prefer the
one-step form; if it prints nothing, the two steps above are the only route.*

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

- **TIME:** 2 minutes to submit, 5 to read the output
- **WALL CLOCK:** under 10 minutes once it starts
- **DEPENDS ON:** 3, 4
- **CHECK BEFORE CONTINUING:** `selftest-<jobid>.out` ends with
  `PASS: all 7 checks passed.`
- **IF IT FAILED:** the script stops at the first failure and names it. The
  seven checks are, in order: the interpreter and its architecture; torch and
  CUDA; an RDKit SMILES round trip; an h5py write and read on the data root,
  which also proves the filesystem is writable from a compute node; an xgboost
  fit; a GGNN forward and backward on the GPU with finite gradients; and the
  development preprocess and training jobs, in that order, end to end. Each
  failure message says what to do.
  - Check 2 failing with "built against CUDA" but no visible device usually
    means the driver is older than the toolkit the wheel needs. `nvidia-smi` on
    the compute node tells you the driver version.
  - Check 4 failing is a filesystem problem, not a Python one: the data root is
    somewhere the compute nodes cannot write.
  - Check 7 **failed on a missing `dev_zinc/split_scaffold/train.h5` until
    2026-12-17**, on every clone, because it ran the training job alone and
    `*.h5` is gitignored — so the dataset existed on the laptop that had
    preprocessed it and nowhere else. It runs the preprocess job first now. A
    `FileNotFoundError` on a `.h5` from any other job means the same thing and
    has the same remedy: run that job's `preprocess` first.

The same checks run without SLURM, which is how the logic was tested:

```bash
python scripts/cluster_selftest.py          # add --require-cuda on a GPU node
```

On the laptop all seven pass in about 10 seconds.

**Run on Arrhenius 2026-12-17, on a GH200 node, and checks 1 to 6 passed**: the
aarch64 image, `torch 2.14.1+cu130` reporting CUDA 13.0 against driver 580.196.11,
the GH200 at capability 9.0, RDKit, an h5py write to project storage from the
compute node, xgboost 3.4.1 in its subprocess, and a GGNN forward and backward on
the device. Check 7 failed on the missing dataset above and is fixed. **That log
is what settles the aarch64 CUDA question** the rest of this document hedged
about: the wheel inside the image is a CUDA build.

---

## Step 6: run one development job through SLURM

```bash
sbatch experiments/tutorial_unconditional/jobs/debug/run.sbatch
```

- **TIME:** 2 minutes
- **WALL CLOCK:** a few minutes
- **DEPENDS ON:** 4, 5
- **CHECK BEFORE CONTINUING:** four things, in this order:
  1. `experiments/tutorial_unconditional/jobs/debug/run.sbatch` exists and the
     `#SBATCH` lines say what you expect. It is the file you just submitted and
     the only one: Step 4 rendered it, and nothing else writes it.
  2. `squeue -u $USER` shows the job, then stops showing it.
  3. `.../logs/slurm-<jobid>.out` ends without a traceback.
  4. `.../checkpoints/` holds a `model_restart_*.pth`, and
     `.../results/config.resolved.yaml` records what actually ran.
- **IF IT FAILED:**
  - Rejected at submission: read `run.sbatch`. The account, the partition and
    the `-t` are the usual culprits.
  - The job starts and dies immediately: the module line or the image path. The
    script does `cd` to the repository root and runs `submit.py` inside the
    image, so compare its `apptainer exec` line against the one you rendered.
  - Nothing in `logs/`: the `#SBATCH -o` path is absolute and is resolved
    before the script runs. If the job directory is not writable from the
    compute node, SLURM has nowhere to put the output and fails silently.

**Every job in this document is submitted exactly that way** — one `sbatch` of a
rendered `run.sbatch` — and [the submission
rule](#submitting-on-arrhenius-render-inside-the-image-sbatch-outside-it) says
why it is two commands here rather than `submit.py --slurm`.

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

**This needs the ZINC corpus, so it runs after B2, not inside section A.** It is
listed as A8 because it belongs to the setup rather than to any program, but the
subset it times is cut from `data/datasets/zinc250k/zinc250k.smi`.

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

# You are on a GPU node, so the image is the aarch64 one, and /scratch/local has
# to be bound explicitly -- Apptainer binds $HOME, /tmp and the working
# directory, and nothing else.
SIF="apptainer exec --nv -B $GI2_ROOT -B $GI2_DATA -B /scratch/local $GI2_SIF_GPU"

python3 - <<'PY'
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

$SIF python submit.py $M/jobs/pre       # ~1 minute
$SIF python submit.py $M/jobs/train     # the number you want
```

No `--slurm` and no `sbatch`: you are already inside the allocation, so these run
the job in this process, which is the whole point of measuring here.

Read the `time elapsed` line from the training job and divide by the training
subgraph count, which the preprocess job prints and `train.h5` carries:

```bash
$SIF python -c "import h5py; print(h5py.File('$M/data/zinc_subset/train.h5')['nodes'].shape[0])"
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

- **TIME:** 20 minutes
- **WALL CLOCK:** 30 minutes of interactive GPU time
- **DEPENDS ON:** 6

---

## Step 9: the smoke chain, preprocess to RL on committed data

**Four jobs that prove the whole pipeline before any corpus is downloaded.** They
read the committed `dev_protac` and `dev_protac_classes` fixtures, run on the
`cpu` partition, and finish in minutes. Run them after the images and before
section B: a pipeline fault found here costs minutes, and the same fault found
after section D costs days.

```bash
gi2
sbatch experiments/protac_transfer/jobs/smoke_preprocess/run.sbatch
# wait for it; the three below read its HDF5
sbatch experiments/protac_transfer/jobs/smoke_train/run.sbatch      # transfer path
sbatch experiments/protac_conditional/jobs/smoke_train/run.sbatch   # conditional path
sbatch experiments/protac_goal_directed/jobs/smoke_rl/run.sbatch    # RL path, one target
```

What each one is for, and what it does **not** show:

| job | proves | 
|---|---|
| `smoke_preprocess` | SMILES → splits → HDF5, and the feature vocabulary the other three load |
| `smoke_train` (2 epochs) | the `unconditional` loop, which is also the transfer loop: transfer learning is this with `resume_from` set |
| `smoke_train`, conditional (2 epochs) | the condition vector reaches the model and the per-class metric path runs |
| `smoke_rl` (2 steps) | the `goal_directed` loop, the oracle call path and the budget accounting |

None of them is a result. Two epochs on a 1,000-molecule fixture says the code
path executes; it says nothing about chemistry. The equivalents for the other
programs exist too — `ls -d experiments/*/jobs/smoke_*` — and `mg_*` is the
cheapest set if you want a second opinion.

- **TIME:** 15 minutes
- **WALL CLOCK:** minutes per job, on the `cpu` queue
- **DEPENDS ON:** 5 — and nothing from section B
- **CHECK BEFORE CONTINUING:** a `results/metrics.json` under each of the four
  job directories, and no traceback in `logs/`.
- **IF IT FAILED:** this is the cheapest failure in the document, so read the
  traceback rather than working around it. A `KeyError` on a feature name means
  the preprocess job and the training job disagree about the vocabulary, which
  is the one failure the chain exists to catch.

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
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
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
gi2
sif="apptainer exec -B $GI2_ROOT -B $GI2_DATA $GI2_SIF_CPU"
$sif bash experiments/surrogate_protac_optimization/fit.sh   # the PROTAC reward
$sif bash experiments/surrogate_protac_evaluation/fit.sh     # the evaluation oracle
$sif bash experiments/surrogate_mg_optimization/fit.sh       # the MG reward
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

**The third command gates `mg_goal_directed`**, the one campaign that runs
today. Its reward pickle is not in the clone, so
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
SIF="apptainer exec -B $GI2_ROOT -B $GI2_DATA $GI2_SIF_CPU"
$SIF python scripts/estimate-walltime.py            # print the table
$SIF python scripts/estimate-walltime.py --write    # write it into each config
```

**`--write` edits configs, so re-render afterwards** — B3 again — or the walltime
in `run.sbatch` is the one it replaced.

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
| `preprocess`, battery's `funnel`, every `smoke_*` and tutorial job — the 46 with `gpus: 0` | `-A <project>-cpu -p cpu -c 16`, no `--gpus` | x86-64 | `submit.py`, from `slurm.partition_cpu` |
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

GPU-hours, CPU core-hours and storage are three separate allocations and this
project needs all three. The long training jobs in section D are what absorbs a
month's GPU-hours.

**`cpus_per_task` is 16, not the 72 the Arrhenius GPU example shows.** Over the
46 jobs that run on `cpu`, 72 cores would bill 4,896 core-hours against 1,088,
and nothing here can use 72: preprocessing is single-process RDKit except for
`warhead_scaffold`, which pools at most 8 interpreters. On the GPU side 16 is
just under one GPU's share of a 4-GPU, 72-core Grace node, so `--gpus=1` does
not book the whole node's CPU.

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

Rendering writes the absolute repo root of the machine that rendered it, and
either that machine's interpreter or the `apptainer exec` line for its
`slurm.container`, into `run.sbatch` for hand submission. One file: a second copy
under `logs/submit.sh` was removed, because the two could disagree and `--slurm`
submitted the stale one. A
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

# Maintainer actions

Two things no agent in this repository does: it runs no `git` command and cannot reach some hosts.

**Untrack the tutorial sbatch files committed with laptop-absolute paths.**

```bash
git rm --cached experiments/tutorial_*/jobs/*/run.sbatch
```

They are gitignored now, so this removes them from the index without deleting them from disk. Until it is run, a
fresh clone on the cluster gets six sbatch scripts pointing at a MacBook.

**Place the two ACS Nano PDFs.** `manuscript/refs/acsnano-6c06255-main.pdf` and `-si.pdf`. Every battery number
in this runbook and in the experiment directories is marked unverified because no agent has been able to read
them.

---

# Part 2: data and surrogates, in detail

**Every walltime and memory figure in the repository is a CPU extrapolation**,
derived by `scripts/estimate-walltime.py`; the derivation is in each job's
`config.yaml` and carried into its `run.sbatch`. Twenty-one jobs could not be
sized at all, their dataset not being built yet — re-run the script once it is.

**No ordering is expressed as a SLURM dependency.** There is no
`--dependency=afterok` anywhere, so nothing stops a job being submitted before
the job that writes its input finishes. One failure mode is recoverable — a
`generate` job without its checkpoint — and one is not: **two concurrent
`preprocess` jobs write the same HDF5 from two processes**. The checklist order
is what prevents that. Adding `--after` to `submit.py` is an interface change
rather than a fix, and is on the decision list in `CLAUDE.md` § Status.

## Step 2.1: re-render every sbatch with cluster paths

```bash
apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/render-sbatch.py --all
```

- **TIME:** 15 minutes, mostly reading two of the scripts
- **WALL CLOCK:** seconds
- **DEPENDS ON:** Part 1 step 4, because the account must be set, and A3, because
  the x86-64 image is the only Python on a login node that has numpy in it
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
it directly, on the login node or in an interactive allocation — and through the
image, since the script's own `python` lines need the environment:

```bash
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
    bash experiments/surrogate_protac_optimization/fit.sh
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
    bash experiments/surrogate_protac_evaluation/fit.sh
```

The glue surrogates have their own script and it fits nothing: the largest glue
target carries thirty labeled compounds against a floor of about a hundred.
Run it to reproduce the counts, then read
`experiments/surrogate_mg_optimization/instructions.md` before deciding what
`mg_goal_directed` optimizes:

```bash
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
    bash experiments/surrogate_mg_optimization/fit.sh
```

- **TIME:** 45 minutes, most of it reading the held-out scatter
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

# Programs: who runs what

Six sections, one per owner. Each gives the submit order, the gate that stops
it, and where its reported number comes from. The claim, the failure modes and
the per-job detail are in each experiment's `instructions.md`; `PROGRAM.md` is
the index across all of them.

**Everything here depends on sections A to D of the checklist**, which are
shared: the images, the corpora, the surrogates and the three priors are built
once for the project. Start from `gi2` and a clean `check-experiments.py`.

**Each section submits a rendered `run.sbatch` and nothing else**, so B3 has to
have run; [the submission
rule](#submitting-on-arrhenius-render-inside-the-image-sbatch-outside-it) says
why it is `sbatch` here rather than `submit.py --slurm`, and what to re-render
after editing a config. Nothing orders the jobs for you: there is no
`--dependency` anywhere, so each line below waits for the one above it to land.

**Three conventions hold across every program.** One person submits a given
experiment, since a second run of the same job displaces the first's results.
Every reported number comes from a `generate` job over three seeds, never from a
training job. And every optimization campaign reports the virtual screening
baseline beside it — `scripts/screen-library.py <rl_job> --library <name>`, run
through the image like every other script here and needing no allocation —
because a generative method that does not beat a random draw at matched budget
has demonstrated nothing.

---

## Benchmarks: GraphINVENT2 vs REINVENT4 vs Saturn — Télio, Kevin

**`benchmark_sample_efficiency`**, thirty jobs: five PMO tasks at three seeds,
each with an `rl_*` campaign and a `generate_best_agent_*` sampler. It resumes
from `prior_small/jobs/prior_zinc`, not from a prior of its own.

```bash
sbatch experiments/benchmark_sample_efficiency/jobs/rl_<task>_seed<n>/run.sbatch
```

**Blocked on three things, in order.** The three classifier pickles are
downloaded but **not verified** — `install.sh` defers that inside a container,
and nothing in this experiment may be reported until it passes, because a
2019 pickle that unpickles wrong returns plausible probabilities.
`oracles.guacamol_bridge` does not exist, so `sitagliptin_mpo` and `deco_hop`
fail at construction. And the ExCAPE-DB subsets are absent, so
`top100_outside_domain_rate` is a categorized null for all five tasks.

**The external arms are quoted, not run, where a published number exists.**
REINVENT4 has no PMO entry, so `reinvent4_benchmark` has to be run;
Saturn's published figures are at a **1,000**-call budget, so quote them
against `auc_top10_at_1k` and never against `auc_top10`. Neither
`experiments/reinvent4_benchmark` nor `experiments/saturn_benchmark` exists yet,
and both need `evaluate_external_sample`, which is unimplemented. Six fairness
conditions must hold before either comparison is evidence; each `submit_*.py`
asserts them against the mirrored job's `results/config.resolved.yaml` rather
than leaving them to be remembered.

Reported from: `auc_top10` and `auc_top10_at_1k` per task, aggregated over three
seeds.

---

## Surfactant design — Richard

**`surfactant_transfer` and `surfactant_goal_directed`.** Built as
configuration; **both are blocked on two inputs that have not arrived**: the
in-house corpus (`data/datasets/surfactant/surfactant.smi`) and the pCMC model
(`data/surrogates/surfactant_pcmc.pickle`).

```bash
sbatch experiments/surfactant_transfer/jobs/preprocess_surfactant/run.sbatch
sbatch experiments/surfactant_transfer/jobs/scratch_control/run.sbatch
sbatch experiments/surfactant_transfer/jobs/transfer_arm/run.sbatch   # needs prior_small
```

**The absent corpus blocks two other programs, which is the sharper problem.**
`prior_small`'s `extra_dataset` must scan it, because it is the only corpus here
whose `formal_charge` vocabulary carries −1 and +1; a prior built without it
yields a checkpoint `surfactant_transfer` cannot load. So the small prior cannot
be built in its final form until this corpus exists — see D1.

**When the model arrives, check three things before using it as a reward**: its
`type`, its fingerprint parameters (nothing in a pickle records them, so a
mismatch is uniformly poor predictions rather than an error), and whether it
beats a mean-prediction baseline on held-out data. The campaign refuses to start
until `transform` bounds are set, which is specified behaviour and not a gap:
pCMC is unbounded and its bounds come from the model's own label range.

Reported from: `generate_*` over three seeds, with the `surfactant` triage stack
— whose `amphiphilicity` stage raises `MissingStage` until someone declares what
it means.

---

## Molecular glue design — Yaochen, Lukáš

**`mg_transfer`, `mg_conditional`, `mg_goal_directed`.** The cheapest program —
drug-like molecules at `max_n_nodes` 75 — and the one with the cleanest measured
domain shift, which makes it the best demonstration of the transfer claim.

```bash
sbatch experiments/mg_transfer/jobs/preprocess_glue/run.sbatch
sbatch experiments/mg_transfer/jobs/scratch_control/run.sbatch
sbatch experiments/mg_transfer/jobs/transfer_arm/run.sbatch    # needs prior_small
sbatch experiments/mg_transfer/jobs/generate_transfer/run.sbatch
sbatch experiments/mg_conditional/jobs/train/run.sbatch
sbatch experiments/mg_goal_directed/jobs/rl_gspt1/run.sbatch   # and _seed2, _seed3
```

**`rl_gspt1` needs its reward refit first** — `gspt1_selectivity.pickle` is not
in the clone. That is checklist step C4.

**Read `experiments/surrogate_mg_optimization/PERFORMANCE.md` before quoting
`success_rate`.** The label is an annotation, not a measurement: 1 when GSPT1 is
the only protein TPDdb reports for a molecule. The operating point is per
**publication**, not per molecule — 499 molecules called at threshold 0.70 are 17
observations, and one patent is 48% of them — and `success_threshold: 0.7` is a
stated choice, since no threshold reaches 90% per-group precision.

**The predictable reward hack is drift to big polar molecules**, because the
nine descriptors alone reach ROC-AUC 0.909: the GSPT1-selective molecules are
systematically larger and more polar. `property_window` is set on the positive
class's own range so that it is measured rather than discovered.

**VAV1 is the conditional panel's positive control, not a conditional result.**
204 molecules, below the 300 floor, kept deliberately: it shares none of its 102
Murcko scaffolds with the other two classes. Its per-class numbers are read
against that denominator. GSPT1 against CK1-alpha is the hard contrast.

Reported from: `mg_transfer/jobs/generate_transfer` and
`generate_scratch` for the transfer claim; `mg_goal_directed`'s
`generate_best_agent_*` for the campaign.

---

## PROTAC design — Stefano

**`protac_prior`, `protac_transfer`, `protac_conditional`,
`protac_goal_directed`, `protac_selectivity`.** The largest program, and the one
whose restructure is newest.

```bash
sbatch experiments/protac_transfer/jobs/preprocess_combined/run.sbatch   # the long pole
sbatch experiments/protac_transfer/jobs/scratch_control/run.sbatch       # needs no prior
sbatch experiments/protac_transfer/jobs/transfer_arm/run.sbatch          # needs protac_prior
sbatch experiments/protac_transfer/jobs/generate_transfer/run.sbatch
sbatch experiments/protac_conditional/jobs/train/run.sbatch
sbatch experiments/protac_goal_directed/jobs/rl_smarca2/run.sbatch       # and the other targets
```

**`preprocess_combined` is measured in days and should be submitted first.**
`split_type: warhead_scaffold` decomposes all ~1.32M molecules with
PROTAC-Splitter to group them by warhead scaffold — decomposition is not only a
metric — and the on-disk cache at `tools/splitter-cache/` is not in the clone,
so it starts cold.

**Gate before any goal-directed submission:**

```bash
grep -n "composite" src/graphinvent/ScoringFunction.py     # must find the composite score logged
grep -n "n_generated_raw" src/metrics/_core.py             # must find the truncation field
ls src/graphinvent/_metrics.py                             # must NOT exist
```

All three must pass, or the budget curve integrates one component rather than
the composite reward and validity can exceed 1.0. Training and conditional jobs
are unaffected.

**Read the within-target R², not the pooled one.** The pooled
warhead-scaffold-grouped R² of +0.454 is mostly between-target variance and is
worth nothing when the POI is fixed, which it is in every campaign: SMARCA2 is
+0.390, KRAS +0.160, AR +0.031 over its 187 compounds. PARP1's twelve compounds
are an exploratory arm, not an estimate.

**`protac_selectivity` does not run.** Its three `rl_selectivity` jobs name
`data/surrogates/protac_delta_pdc50_oracle.pickle`, which no script writes and
which is specified nowhere.

**Two things to say when reporting components.** The splitter switch to
`xgboost` cost about 4% of decomposition coverage, so report both models as a
band and restrict headline claims to the agreeing subset; and
`QUALITY_RETROTAC_MIN = 0.30` is uncalibrated against the published ensemble, so
no bifunctional `quality_filtered_top10_mean` or triage rate is reportable until
it is re-measured.

Reported from: `generate_transfer` and `generate_scratch` for the transfer
claim; `generate_*` per campaign for the optimization results.

---

## Electrolyte design — Rocío

**`battery_transfer`, `battery_conditional`, `battery_goal_directed`.** The
corpora are built: Batt-SLM at 115,714 molecules and `battp30k_dipole.smi` at
29,519 with its dipole labels.

```bash
sbatch experiments/battery_transfer/jobs/preprocess_battslm/run.sbatch
sbatch experiments/battery_transfer/jobs/scratch_control/run.sbatch
sbatch experiments/battery_transfer/jobs/transfer_arm/run.sbatch   # needs prior_small
sbatch experiments/battery_conditional/jobs/preprocess_conditional/run.sbatch
sbatch experiments/battery_conditional/jobs/train/run.sbatch
```

**`scratch_control` IS the published procedure** — the source work trains
directly on Batt-SLM with no transfer stage — so the funnel is reported from
that arm and the transfer comparison separately.

**`battery_goal_directed` does not run**: `score_components: ["battery_s7"]`
with no `oracles:` block, and the six S7 terms are unimplemented. It raises at
startup by design.

**Two kill points, both before the oracle scores anything.** Validate the chain
over KBS-409 — the weakly solvating electrolytes (MEK, 2Me-DOL, DIGDBE, HME,
MTBE, OTA) must come out below permittivity 10 and CPI 0.5 while the
conventional ones (DMA, DMF, DEF, MPC, EPC, EB, GBL, MF, EF) do not; if that
separation does not reproduce, nothing in the program runs. Then time it: three
ETKDGv3 conformers per molecule, MMFF94-optimized, means 200 steps at batch 256
is 51,200 scorings, so a second per molecule is 14 hours of oracle alone.

**Two of the four triage stages are not computable here**:
`dielectric_constant` needs LF-MLR-DC-200's coefficients, published only as a
raster figure, and `chelation_propensity` needs four conformer-averaged
features. Both raise `MissingStage`, so every battery `_filtered` metric is a
categorized null rather than another stack's number.

Reported from: `battery_goal_directed/jobs/funnel*` at **60,000 molecules per
seed**, not 10,000 — the published attrition is near 0.02%, so the uniform sample
size would yield about two molecules.

---

## Coordination cage design — Rocío

**`cage_prior` and `cage_transfer`.** The widest boundary in the project: a
prior that maxes at 38 heavy atoms onto cages whose median is 180, a 7.8× step.

```bash
sbatch experiments/cage_prior/jobs/preprocess_zinc/run.sbatch
sbatch experiments/cage_prior/jobs/prior_zinc/run.sbatch
sbatch experiments/cage_transfer/jobs/preprocess_cages/run.sbatch
```

**`cage_prior/jobs/preprocess_zinc`'s `extra_dataset` is load-bearing**: it
scans `cage_organic` for the metal atom types and dative bonds ZINC250k does not
have. Without that scan the prior has no metals in its vocabulary and its
checkpoint cannot load into the cage model at all.

**The second stage is unreachable.** `cage_moc`, the metal-organic corpus, does
not exist, and `scripts/cod-fetch-cages.py` plus `cage-create-dataset.py
--source moc` have **never been validated end to end against a known
structure** — `cage_transfer/instructions.md` makes that a gate on the whole
metal-organic half. `cage_goal_directed` has no directory and no objective.

**Expect the from-scratch control to fail outright**, and report that: it is the
result, not a defect. The honest expectation of the prior is an atom vocabulary,
valence rules and general construction — nothing about cage size.

**Two things that bite only here.** The cage corpus parses orders of magnitude
more slowly than any other, so the kekulization pre-flight and the preprocess
job both take far longer than their drug-like equivalents. And a `molecules.smi`
from a cage run is readable by this repository and RDKit and nothing else, since
`MolToSmiles` writes dative bonds in RDKit's `->` dialect.

Reported from: `cage_prior/jobs/generate_prior` for the prior's heavy-atom
distribution against the cage corpus's — the number to read first, and not in
the core table — and `cage_transfer`'s generate jobs for the transfer claim.

---

# Aggregation and the report

Three seeds per reported number, **seeds 1, 2 and 3 rather than 0, 1 and 2**. `main.py` guards seeding on
`seed > 0`, so seed 0 is never applied: two seed-0 generate runs produced different molecules. Until that is
fixed, seed 0 is not a seed.

Each seed is a committed job directory rather than something to copy by hand: `<job>_seed2` and `<job>_seed3`
exist throughout the tree. The aggregator exists too.

```bash
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
    python scripts/aggregate-seeds.py experiments/<name>
```

It groups every `jobs/*/results/metrics.json` under the experiment by job name with the `_seed<N>` suffix
stripped, and writes `results/aggregate.json` and a matching `report.html` carrying each metric's mean, standard
deviation, per-seed values and seed list. A metric that is null in one seed is reported with the seeds that
produced a value and a count of those that did not, because a mean over two of three seeds is a different
quantity from a mean over three. This section said neither the per-seed jobs nor the aggregator existed until
2026-12-13.
