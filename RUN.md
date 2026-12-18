# RUN.md

The runbook, for everyone on the project. Sections A to E are the shared sequence, run once; after that each
program has its own section under [Programs](#programs), with an owner. Everything past the checklist is
reference — read it when a step needs explaining or something breaks.

Joining a project that is already set up? Your setup is [Step 1](#step-1-log-in-and-set-up-your-shell) and
nothing else, since the images and the corpora are shared. Then go to your program.

Three other documents answer other questions: `CLAUDE.md` says what a metric means,
`manuscript/experiment-plan.md` says why an experiment exists, and each `experiments/<name>/instructions.md`
says what that experiment claims and how to read its output.

**Two rules that apply everywhere below.**

1. **`python` means inside the image.** Nothing is installed natively on Arrhenius unless you took
   [the native install](#the-native-install), so a bare `python scripts/anything.py` on a login node stops at
   `ModuleNotFoundError: No module named 'numpy'` — the first third-party import `parameters.config` reaches,
   and not a problem with numpy. Prefix it with the image for the partition you are on: `$GI2_SIF_CPU` on a
   login node and on `cpu`, `$GI2_SIF_GPU` on `gpu`.

   ```bash
   apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/render-sbatch.py --all
   ```

   `scripts/download_data.py` is the exception and runs as plain `python3`: it is written to the standard
   library alone, and to the old parts of it, so that it runs under whatever `python3` a node carries and
   before any image exists.

2. **A job is submitted in two steps**, not with `submit.py --slurm`. Render inside the image, `sbatch`
   outside it. [Submitting a job](#submitting-a-job) says why, and B3 renders the whole tree at once so that
   in practice only the `sbatch` line is left.

---

# Checklist

Each line is one thing to do, in order. The **detail** column points at the section that explains it, and
**once per** says whether it is yours to do or the project's.

`CHECKLIST.md` is the same sequence stripped to the command and the check, with each step marked done or
not. Work from that and come here for the why.

## A. Cluster setup

Read [Storage](#storage) before A1. Arrhenius has three storage areas, one of them a 30 GiB home NSC will not
grow. A clone in the wrong one fails hours later on a quota, and an image under `$HOME` is refused outright.

**A1 to A3 are once per project.** If a colleague has set this up, your whole setup is A1 — the same
`~/.bashrc` block, with their shared paths copied verbatim — and then A4. Do not rebuild the images: both are
architecture-specific and carry nothing per-person, so everyone on the project runs the same two files.

| | Do this | Once per | Done when | Detail |
|---|---|---|---|---|
| A1 | Log in; put the accounts and shared paths in `~/.bashrc` | **person** | `echo "$ARR_GPU $GI2_ROOT"` prints your account and a path under `/nobackup` | [Step 1](#step-1-log-in-and-set-up-your-shell) |
| A2 | Clone, or point at the clone that is already there | **project** | `gi2` prints `cluster-env: ready` | [Step 2](#step-2-clone-into-project-storage) |
| A3 | Build two Apptainer images, one per partition | **project** | `apptainer run --nv "$GI2_SIF_GPU" -c "import torch; print(torch.version.cuda)"` prints a version, not `None`, and `$GI2_SIF_CPU` exists | [Step 3](#step-3-build-the-images) |
| A4 | Confirm the account and images reached the rendered scripts | **person** | a GPU job renders `-A <project>-gpu -p gpu` with the aarch64 image, a CPU job `-A <project>-cpu -p cpu` with the x86-64 one | [Step 4](#step-4-check-the-rendered-scripts) |
| A5 | Submit the self-test | **person** | CUDA true and project storage writable from inside the image | [Step 5](#step-5-submit-the-self-test) |
| A6 | Run one tutorial job through SLURM | **person** | a `metrics.json` appears | [Step 6](#step-6-run-one-tutorial-job-through-slurm) |
| A7 | Run the PROTAC smoke chain | **project** | four jobs, a `metrics.json` from each | [Step 9](#step-9-the-smoke-chain) |
| A8 | Measure one epoch on the GPU and update the anchors — **after B2** | **project** | `scripts/estimate-walltime.py` numbers come from your hardware | [Step 7](#step-7-measure-one-epoch-on-the-gpu) |

**While A5 sits in the queue, start the data.** The downloads need neither the queue nor an image, the x86-64
image build is the gate on everything in section B, and SLURM will chain the rest for you:

```bash
TMPDIR="$GI2_DATA/tmp" python3 scripts/download_data.py                   # login node, now
sbatch -A "$ARR_CPU" -p cpu -n 1 -c 16 -t 03:00:00 \
    scripts/build-image.sbatch cpu                                        # queue it; note the job id
sbatch -A "$ARR_CPU" --dependency=afterok:<that job id> \
    scripts/build-corpora.sbatch                                          # runs when the image lands
```

`--dependency` is a command-line argument and nothing in this repository renders one, so a chain like that is
yours to build and yours to remember. [Section B](#b-build-the-data) has the detail.

**A1 is where every path and account in this document comes from.** The checklist, the self-test, the data
jobs and `config/defaults.yaml` all read the variables it writes into `~/.bashrc`. Nothing below names a literal
path and no file in the repository holds your project.

**A3 builds two images because Arrhenius is two architectures:** `gpu` is aarch64 (GH200 with Arm Grace), `cpu`
and `fat` are x86-64 (AMD Turin), and an image built for one will not run on the other. `submit.py` picks
between them per job. Both are batch jobs and both can queue at once. A3 also does the downloading: its
`tools/install.sh` fetches the 1.5 GB RetroTAC ensemble while it still has a network, which a compute node may
not have.

**Do not skip A8.** Every walltime in the repository is a laptop-CPU extrapolation until you run it.
`submit.py` refuses to render a job above `slurm.max_time`, so an over-cap job fails locally instead of being
rejected by `sbatch` after its preprocess job has run. That ceiling is **72 hours**, measured on 2026-12-17:
`sinfo -o "%P %l"` reports `3-00:00:00` on `cpu`, `fat` and `gpu` alike, so `slurm.max_time` is already right
and needs no edit.

**`QUALITY_RETROTAC_MIN` is not calibrated.** Its 0.30 was set so that
`retrotac >= 0.30` passed 94.0% of `manuscript/evidence/splitter_sample_500.smi` under the single-GNN model the
published ensemble replaced on 2026-11-14. Your clone does not have that file, since `manuscript/` is
gitignored in full, so ask for it or redraw it from the committed degrader corpus and record the redraw. Then
re-measure the pass rate on the ensemble and either confirm 0.30 or move it, recording which in
`src/metrics/_budget.py`. Until that is done, no bifunctional `quality_filtered_top10_mean` or triage rate
should be reported. It has to happen on the cluster, since xgboost will not initialize its OpenMP runtime on
the dev machine and the splitter and the ensemble are both untested there.

## B. Build the data

Section B is once per project: the corpora are built into the shared clone and everyone trains from the same
ones, which is what makes two people's numbers comparable. Joining an existing setup? Run B5, check the counts
in [B2](#b2-the-corpus-builds) against what is on disk, and go to your program.

All of it is CPU work. Two jobs cover B1 and B2, and they are separate because the downloads need no image, so
they can run before one exists, and rebuilding one corpus should not re-fetch 400 MB.

```bash
gi2                      # cd "$GI2_ROOT" && source scripts/cluster-env.sh
mkdir -p logs            # sbatch resolves -o before the script runs
sbatch -A "$ARR_CPU" scripts/download-data.sbatch                 # note the job id
sbatch -A "$ARR_CPU" --dependency=afterok:<that job id> scripts/build-corpora.sbatch
```

The dependency is not optional if you submit both at once: `build-corpora.sbatch` checks for the manifests and
stops if the downloads have not landed. Running B1 on the login node instead leaves nothing to chain.

| | Do this | Where | Done when | Detail |
|---|---|---|---|---|
| B1 | Fetch every raw source | `download-data.sbatch`, or `python3 scripts/download_data.py` with `TMPDIR` set | a `MANIFEST.json` in each `data/raw/*` | [B1 below](#b1-the-downloads) |
| B2 | Build the corpora | `build-corpora.sbatch`, or by hand in a CPU session | the row counts below match | [B2 below](#b2-the-corpus-builds) |
| B3 | `apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/render-sbatch.py --all` | login node | `run.sbatch` files carry your project path | [Step 2.1](#step-21-re-render-every-sbatch) |
| B4 | `check-kekulization.py` | in `build-corpora.sbatch` | 0 failures on each, or you know which molecules to drop | [B4 below](#b4-the-kekulization-pre-flight) |
| B5 | `check-experiments.py` | in `build-corpora.sbatch` | far fewer `RESOLVE FAILED` lines than before B2, and **`0 inputs a job names that do not exist`** | — |

B3 is not in either job: it needs nothing from the data and runs in seconds on a login node.

**Preprocessing is not part of section B.** Building a corpus writes the shared `.smi` everyone trains from.
Preprocessing turns one corpus into one split set and one HDF5 at one `max_n_nodes`, which belongs to whoever
runs that experiment: ZINC250k alone is preprocessed three times, once per prior. Those jobs are submitted in
sections D and E.

**Re-pull AutoTPD+ immediately before B2 and do not reuse a cached copy.** It is a living database, updated
monthly: two pulls hours apart on 2026-12-15 returned different files, different sha256 and different row
counts (MG 856 → 869, PROTAC 6,766 → 6,929). The `MANIFEST.json` is the only record of which release a corpus
was built from, and it is committed while the raw files are not.

**To run B2 and B4 by hand instead**, which is worth doing the first time since the counts each build prints
are what you are checking:

```bash
interactive -A "$ARR_CPU" -p cpu -n 1 -c 16 -t 04:00:00
```

The account and the partition go together: Arrhenius charges the CPU and fat nodes to `<project>-cpu` and the
GPU nodes to `<project>-gpu`, and a mismatch is rejected. No `--gpus` and no `-C`; this is parsing and file
writing, and the documentation names no node features. Use `-n 1 -c 16`, not `--nodes=1`, which books all 128
cores of a node and bills them. Arrhenius defaults a job to 2 hours, so `-t` is explicit. Once inside, `gi2`,
then prefix each command with the x86-64 image. `salloc` plus `jobsh <node>` from a second window is the
documented alternative if you want the allocation to outlive the terminal.

### B1: the downloads

```bash
sbatch -A "$ARR_CPU" scripts/download-data.sbatch                 # as a job
TMPDIR="$GI2_DATA/tmp" python3 scripts/download_data.py           # or on a login node
```

Both fetch all five sources; `--source <name>` takes one. With `python3` and not the image:
`download_data.py` imports nothing outside the standard library and shells out to `git` and `git-lfs`, which is
not in the image; `Batt-P30K.h5` is a 183.8 MB LFS object.

**Set `TMPDIR` on a login node.** The Batt-SLM clone and its LFS pull go to a temporary directory and come to
about 400 MB, and the Arrhenius storage page says not to put large amounts of data in `/tmp`, `/var/tmp` or
`/dev/shm` there. The job needs no such care: it points `TMPDIR` at `/scratch/local`, which is node-local and
erased between jobs.

**There is no data-transfer node on Arrhenius.** `login.hpc.arrhenius.naiss.se` is the only hostname the
documentation gives and it is a login node, and outbound network is documented on compute nodes as well —
"Network connections from Arrhenius HPC compute and login nodes to the outside world are allowed". So the
choice between the two routes is queue wait against holding a terminal, not bandwidth. The job probes Zenodo
first, so a node without a route fails in seconds rather than part way through.

Minutes to an hour of wall clock, dominated by the 223.6 MB Zenodo archive and the `git-lfs` pull.

**Check:** a `MANIFEST.json` in each of the five `data/raw/*` directories, each recording a sha256 per file.
`PROTAC_main_table.txt` should be 6.9 MB and `MG_main_table.txt` 1.7 MB.

**If it fails:** the script stops rather than substituting a source. `git-lfs is not installed` has an easy
fix: `module avail git`.

**`HAS MOVED since the recorded snapshot` is not a failure.** The `MANIFEST.json` files are committed while the
data is not, so a clone carries the maintainer's recorded hashes and downloads whatever upstream serves today.
TPDdb and AutoTPD+ are both updated in place and publish no version, which makes the manifest date the only
provenance these numbers will ever have — so a changed hash on a freshly downloaded file is recorded, printed
and continued past. Rebuild any corpus built from that source and commit the updated manifest. A file **already
on disk** that stops matching its recorded hash is the other case and does stop the script: it was edited or
truncated after the fact, and the fix is to delete it and re-run.

### B2: the corpus builds

`scripts/build-corpora.sbatch` runs exactly these, in this order, and then B4 and B5. To do it by hand:

```bash
# `gi2` first, then the x86-64 image, which is where the environment is.
SIF="apptainer exec -B $GI2_ROOT -B $GI2_DATA $GI2_SIF_CPU"

# ZINC250k first. All three priors name data/datasets/zinc250k/zinc250k.smi as
# their smiles_file, so without it every job in section D fails on a missing
# input -- three preprocess jobs and three multi-day training runs. The output
# filename is derived from the directory name, so the directory has to be
# `zinc250k` exactly.
#
# The raw release is a CSV whose SMILES field is double-quoted and contains a
# newline inside the quotes, so each record spans two physical lines. A
# preprocess job pointed at the CSV reads a leading `"` as part of the first
# molecule and fails on line 1. This script is the one place it is parsed.
$SIF python scripts/zinc-create-dataset.py --output data/datasets/zinc250k
# Expect: 249455 usable, 0 unparseable, 0 multi-fragment, 0 over the size cap.

# The PROTAC task corpus: real degraders and the enumerated recombinant library,
# merged into one corpus and deduplicated on canonical SMILES. The single
# transfer stage trains on this.
$SIF python scripts/tpddb-create-dataset.py --modality protac \
    --max-heavy-atoms 150 \
    --enumerated-zip data/raw/protac_splitter/Datasets.zip \
    --output data/datasets/tpddb_protac_combined/

# The real degraders alone, still needed by the conditional, goal-directed and
# selectivity experiments.
$SIF python scripts/tpddb-create-dataset.py --modality protac \
    --max-heavy-atoms 150 --output data/datasets/tpddb_protac/

# The glue task corpus.
$SIF python scripts/tpddb-create-dataset.py --modality glue \
    --max-heavy-atoms 75 --output data/datasets/tpddb_glue/

# The two conditional corpora are separate datasets, not a flag on the ones
# above: the class columns change the HDF5.
$SIF python scripts/tpddb-create-dataset.py --modality protac --max-heavy-atoms 150 \
    --conditioning-classes SMARCA2,AR,KRAS \
    --output data/datasets/tpddb_protac_cond/
$SIF python scripts/tpddb-create-dataset.py --modality glue --max-heavy-atoms 75 \
    --conditioning-classes GSPT1,VAV1,CSNK1A1 \
    --output data/datasets/tpddb_glue_cond/

# Battery.
$SIF python scripts/battslm-create-dataset.py
$SIF python scripts/battp30k-create-dataset.py
```

`--max-heavy-atoms` is set to the program's `max_n_nodes` so that the corpus and the model's cap agree: an
oversized molecule is then excluded by the builder, with the count in `PROVENANCE.json`, instead of silently
inside a preprocess run.

**Built on Arrhenius 2026-12-17, against the TPDdb snapshot pulled that day.** The 2026-12-15 column is the
maintainer's earlier pull, kept so a difference is visible rather than mysterious: TPDdb is updated in place,
so a rebuild moves these numbers and the `MANIFEST.json` is what says which release a corpus came from.

**That run built these six and then FAILED at `battslm`, exit code 1, after 25 minutes**, and because
`scripts/build-corpora.sbatch` runs under `set -e` the two pre-flights below — B4 and B5, the last two steps
and the ones every preprocess job depends on — never ran at all. Six good corpora are therefore not a pass:
run B4 and B5 by hand before submitting any preprocess job built on them.

**Why it failed, and why the answer is not a flag.** The job called `scripts/battslm-create-dataset.py` with
no arguments, and that builder requires either `--subtract` or `--no-subtract` rather than defaulting. It is
right to: Batt-P30K is a **subset** of Batt-SLM, 29,513 of 29,519 molecules, so the conditional experiment's
test molecules have to come out of this corpus or every conditional number is measured against its own
training set, and 403 of KBS-409's 409 known solvents are in it too, which is the rediscovery half of the
same problem. Those test molecules do not exist until `battery_conditional/jobs/preprocess_conditional` has
run, and that job reads `battp30k_dipole.smi`, which the same corpus-build job writes. **So the order spans
two SLURM jobs and no corpus-build script can hold it:**

```
battp30k  ->  battery_conditional/jobs/preprocess_conditional  ->  battslm
```

The call was therefore removed from `build-corpora.sbatch` on 2026-12-18, which now builds seven corpora and
reaches both pre-flights. Build `battslm` after the conditional split set exists:

```bash
python scripts/battslm-create-dataset.py \
    --subtract data/datasets/battp30k/split_scaffold/test.smi <rediscovery set>
```

**One of those two files does not exist and nothing writes it.** The conditional test split is produced by
the preprocess job above; the non-fluorinated low-permittivity rediscovery set has to be extracted from
`data/raw/battslm/KBS-409.csv`, and no script in this repository does that. Until it does, `battslm` can be
built subtracting the test split alone — which closes the conditional contamination and leaves the
rediscovery one open — and `PROVENANCE.json` records which files were subtracted, so a later rebuild is
visible. `--no-subtract` builds the corpus with neither holdout and says so in `PROVENANCE.json`; it is for
deliberately accepting a contaminated corpus, not for getting the job to finish.

**That failure blocks less than it looks like it does, and `prior_small` is not affected.**
`data/datasets/battslm/battslm.smi` is a **committed** corpus of 115,714 molecules, built 2026-10-25, so it
came with the clone and what failed was a *rebuild*; `battp30k_dipole.smi` is committed likewise. Both
kekulize with zero failures. `prior_small/jobs/preprocess_zinc` names `battslm.smi` in `extra_dataset` only
to scan its feature vocabulary, which the committed file supplies, so **D1's one missing input is the
surfactant corpus and nothing else.**

What the failure does block is the battery program, and as a contamination question rather than a missing
file: the committed corpus predates the `--subtract` requirement and its `PROVENANCE.json` records no holdout,
so `battery_transfer/jobs/transfer_arm` must not train on it as it stands. Its `regenerate_with` field names
a flagless command the builder now refuses, which is the stale record of that gap; the rebuild above is what
closes it.

| corpus | molecules, 12-17 | was, 12-15 | unparseable | over the cap | outside the element vocabulary |
|---|---|---|---|---|---|
| `zinc250k` | **249,455** | 249,455 | 0 | 0 | — |
| `tpddb_protac_combined` | **1,326,499** | 1,326,504 | 2 | 8 | 10 |
| `tpddb_protac` (real only) | **23,280** | 23,276 | 1 | **4** | 10 |
| `tpddb_glue` | **5,495** | 5,523 | 0 | 0 | 6 |
| `tpddb_protac_cond` | **8,358** | — | 1 | 4 | 10 |
| `tpddb_glue_cond` | **2,262** | — | 0 | 0 | 6 |

ZINC250k reproduces exactly, which is the control: its source is a fixed file and a different number there
would mean the builder, not the data, had changed. The four corpora built from TPDdb all moved.

**The two `_cond` rows carried 23,280 and 5,495 until 2026-12-18 and those are the wrong numbers**: they are
the curation counts, which the conditional builders share with the corpora above them, and not what either
builder wrote. A panel keeps only the molecules annotated against **exactly one** of its three classes, so
there is a second funnel after curation — 23,280 curated to 8,358 written, with none dropped for multi-class
annotation, and 5,495 to 2,262 with 731 dropped for it. The three rejection columns belong to the first
funnel and are reproduced here because that step is identical. Class sizes are under B5.

The **4** PROTACs over the cap are real published degraders at 151–193 heavy atoms, and the same four across
both protac corpora. Excluding them is a stated cost of the cap, not an extraction artifact.

**The element-vocabulary exclusions are the new number here** — 10 degraders and 6 glues — and nothing had
measured them before, because the earlier table did not have the column. They are molecules carrying an
element the node vocabulary does not encode, dropped by the builder with the count rather than failing a
preprocess run hours later. **The builder names the elements, so the figure no longer needs interpreting, and
the two corpora differ in kind.** The 6 glues are genuinely organometallic — `Fe 1, Ni 2, Si 3` — and whether
a silicon- or iron-bearing glue is worth encoding is a real question about the vocabulary. The 10 degraders
are `H 10`: explicit hydrogens that survived into the SMILES, which is an extraction artifact rather than
chemistry the vocabulary is missing, and the same 10 molecules are rejected from all three protac corpora. So
one of these counts is a possible gap and the other is a curation nuisance, and they should not be quoted as
one number.

### B3b: what the corpus build now reports

Every builder prints a duplicate count, and the arithmetic closes: records in, minus each named rejection
reason, equals molecules out. Read it. A corpus whose duplicate count is a large fraction of its input is
telling you something about the source — `tpddb_glue` at 360 of 5,890 is TPDdb and AutoTPD+ overlapping, and
the combined PROTAC corpus's 19,684 is the real and synthetic halves overlapping, which is a result rather
than bookkeeping and is the measurement of how much of the enumerated library was already a real degrader.

Each `PROVENANCE.json` now records `rdkit_version`. Compare it before treating a rebuild that differs as a
real change: the canonical SMILES these corpora are keyed on is RDKit's, and its choice between `/` and `\`
for a double-bond geometry moves between releases.

### B4: the kekulization pre-flight

Run this before submitting any preprocess job. The edge vocabulary is SINGLE / DOUBLE / TRIPLE / DATIVE — four
features, no aromatic channel — so preprocessing kekulizes every molecule, and one RDKit cannot kekulize raises
and stops the run. Finding that out 40 hours into a 1.3M-molecule job is what this prevents.

**Run it as a job, not on a login node.** It parses every molecule of every corpus, which at 1.33M degraders
is minutes of solid CPU, and the Arrhenius pages reserve the login nodes for editing, submitting and small
work. `scripts/preflight.sbatch` runs this and B5 together and is the normal way to do both:

```bash
mkdir -p logs
sbatch -A "$ARR_CPU" scripts/preflight.sbatch
# or, if a GPU allocation is what you can get:
sbatch -A "$ARR_GPU" -p gpu --gpus=1 scripts/preflight.sbatch
```

It picks the image from `uname -m` rather than from a flag, which is what lets one command serve both
partitions — `cpu` and `fat` are x86-64, `gpu` is aarch64, and the wrong image gives `exec format error`
inside an allocation you have already waited for. Results land in `logs/preflight-<jobid>.out`. For one named
corpus, or inside an interactive session you already hold, the script underneath is:

```bash
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
    python scripts/check-kekulization.py
```

It reads every built corpus, SMILES or SDF, prints one line each and exits non-zero if anything failed.
`--corpus <path>...` checks named files instead. Measured 2026-12-16 at 0.07 ms per drug-like molecule and
0.17 ms per degrader-sized one, so ZINC250k is about 20 seconds and the combined corpus about 4 minutes.

**The cage corpus is four orders of magnitude slower per molecule**, and the cost is RDKit's parse, not the
kekulization: its 6,018 stereochemistry-bearing 180-heavy-atom structures had not finished after 35 minutes on
a laptop. Preprocessing parses the same corpus, so read that before submitting the cage preprocess job. The
script prints a running count every 5,000 molecules, so a slow corpus looks different from a hung one, and
`--corpus <path>...` checks the organic corpora in a minute and leaves the cages to their own run.

**Measured on Arrhenius 2026-12-18: every organic corpus kekulizes, zero failures, over 1,760,582 molecules
in eight corpora** — ZINC250k 249,455/249,455, `tpddb_protac_combined` 1,326,499/1,326,499, `tpddb_protac`
23,280/23,280, `tpddb_glue` 5,495/5,495, the two conditional panels at 8,358 and 2,262, `battslm`
115,714/115,714 and `battp30k` 29,519/29,519. That retires the residual risk the four-feature edge vocabulary
carried: the guard requiring `use_aromatic_bonds` whenever `use_dative_bonds` was set was deleted on the
strength of hand-tested motifs with the degrader corpora unmeasured, and they are measured now. **Only the two
cage corpora remain unmeasured**, and that run was killed by its wall inside `cage_organic`. If a corpus reports
failures, drop those molecules and rebuild — a molecule RDKit cannot kekulize is almost always a valence-broken
extraction artifact. Setting `use_aromatic_bonds: true` for one dataset is the other option and a poor one: it
widens `n_edge_features` to 5 and makes that dataset's checkpoints incompatible with every other's, which
breaks the shared-prior structure.

### B5: the stereochemistry report

**The corpora keep stereochemistry and the model cannot represent it.** Every builder canonicalizes with
`Chem.MolToSmiles`, which writes isomeric SMILES, so stereocenters and double-bond geometry survive into the
`.smi`. `use_chirality` is **false** by default, so `n_chirality` is 0, the node feature vector has no
chirality block, and `MolecularGraph` discards all of it at graph construction. **Nothing warned about this
until 2026-12-18.**

```bash
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
    python scripts/check-stereochemistry.py
```

Measured, and the numbers are the point:

| corpus | molecules | carry stereochemistry | centers | distinct graphs | rows that collapse |
|---|---|---|---|---|---|
| `zinc250k` | 249,455 | **157,336 (63.1%)** | 222,217 | 247,804 | 1,651 (0.66%) |
| `tpddb_protac` | 23,276 | 15,074 (64.8%) | 40,458 | 21,638 | **1,638 (7.04%)** |
| `tpddb_glue` | 5,523 | 1,761 (31.9%) | 3,279 | 5,220 | 303 (5.49%) |
| `battslm` | 115,714 | 0 (0.0%) | 0 | 115,714 | 0 |

**Two consequences, and they are different problems.** The model is stereo-blind, so a generated molecule is
flat and is not the same compound as either enantiomer — a modeling decision, and `use_chirality` is a
`SHAPE_KEY`, so turning it on widens every stored tensor and invalidates every checkpoint. And **stereoisomers
are duplicate training examples**: deduplication is on the isomeric canonical SMILES, which is correct because
two enantiomers are two compounds and neither should be deleted, but they decode to one graph, so the model
sees that example two or more times and weights the scaffold accordingly. Turning `use_chirality` on removes
both at once. Leaving it off is a defensible choice; leaving it off without knowing the 63% is not.

**What is NOT a problem, measured so it is not re-litigated.** The splits are safe. `DataProcessor` computes
Bemis-Murcko scaffolds with `includeChirality=False`, so every stereoisomer of a molecule lands in one scaffold
group and therefore one split — checked over all 1,223 collapsing groups of `tpddb_protac`, none of which
straddles. **An identical graph cannot appear in both train and test.** Novelty is safe for the same kind of
reason: `_core.py` re-canonicalizes the training reference through the running RDKit rather than string-matching
the corpus file, so both sides of the comparison are always in one dialect.

### B6: what standardization each builder applies, and where it differs

Standardization lives in the **builders**, not in `preprocess`, and that is deliberate: it is recorded once per
corpus in that corpus's `PROVENANCE.json`, so a reader can see what was removed without re-running anything.
The cost is that the builders can drift apart, and they had. Audited 2026-12-18:

| builder | unparseable | multi-fragment | element vocab | radical | size cap | duplicate | isotope |
|---|---|---|---|---|---|---|---|
| `zinc` | yes | yes | — | **yes, added 12-18** | yes | **counted 12-18** | — |
| `tpddb` | yes | yes | yes | yes | yes | **counted 12-18** | — |
| `battslm` | yes | yes | — | yes | — | **counted 12-18** | yes |
| `battp30k` | yes | yes | — | — | yes | **counted 12-18** | — |
| `surfactant` | — | yes | — | — | — | yes | yes |
| `cage` | — | yes | — | — | — | **no** | yes |

Three things that audit changed. **Deduplication was happening everywhere and counted nowhere**: `kept` is a
dict keyed on canonical SMILES, so a duplicate vanished with nothing in the log, and "no duplicates" and
"duplicates silently removed" looked identical. On the 12-17 build that hid **19,684** collapses in the
combined PROTAC corpus — 1,346,203 records in, 1,326,499 out, 20 drops accounted for — and 360 in
`tpddb_glue`. Every builder now prints the count and the arithmetic closes. **ZINC250k had no radical check**,
which `tpddb` applies for a reason that holds identically: an open shell is not a molecule, `graph_to_mol`
refuses to emit one, so training on one asks the model for a distribution it may not sample. Measured, ZINC250k
carries zero radicals and zero isotope labels, so the check changes nothing today and catches a future re-pull.
And **every builder now records `rdkit_version` in its provenance**, because the corpora are chemically
reproducible and not byte-reproducible: rebuilding ZINC250k under RDKit 2026.03.6 returned all 249,455
molecules with 80 of them spelled with the opposite `/`–`\` stereo-bond direction, identical by InChI. Without
that field a version difference cannot be told from a real change.

**`cage` still has no molecule-level duplicate check**, so two depositions of one cage would be two training
examples. Left as a known gap rather than fixed blind: that corpus is a connection table from crystal
structures, deduplication there is a structural question rather than a string comparison, and the cage program
has no job directories at all.

## C. Fit the surrogates

| | Do this | Done when | Detail |
|---|---|---|---|
| C1 | `bash experiments/surrogate_protac_optimization/fit.sh` | held-out R² printed for pDC50 and Dmax, three targets | [Step 2.3](#step-23-fit-the-protac-surrogates) |
| C2 | `bash experiments/surrogate_protac_evaluation/fit.sh` | the same, on all data | same |
| C3 | Read the R² against the mean-prediction baseline | **you have decided whether to continue** | `experiments/surrogate_protac_optimization/instructions.md` |
| C4 | `bash experiments/surrogate_mg_optimization/fit.sh` | `gspt1_selectivity.pickle` exists | [Model artifacts](#model-artifacts) |

**C3 is a kill point. If the R² does not beat the mean baseline, `protac_goal_directed` and
`protac_selectivity` do not run.** Report that result; do not retry it.

C4 decides nothing but gates `mg_goal_directed`, which cannot run without it. No pickle is in a clone —
`*.pickle` is gitignored with no exceptions — so every oracle here is either downloaded by `tools/install.sh`
or written by one of these three scripts. [Model artifacts](#model-artifacts) lists each one, the command that
produces it and what loads it.

These are not `submit.py` jobs: a surrogate experiment is a fit script with no `config.yaml`. Submit all
three as one job rather than running them on a login node:

```bash
mkdir -p logs
sbatch -A "$ARR_CPU" scripts/fit-surrogates.sbatch
```

A single random forest over a few thousand rows is seconds to a minute, but the three scripts hold about
**forty** of them between them — per target and endpoint, the pooled warhead-scaffold-grouped and POI-grouped
ensembles that are the actual reward, and the MG chemotype-selectivity classifier with its two ablations — so
the request is two hours and the login node is the wrong place for it. The job picks its image from
`uname -m`, so `-p gpu --gpus=1` works as well if that allocation comes first, and **the three fits run
independently**: a failure in one does not stop the others, the job exits non-zero and names which failed.
To run one on its own, inside an allocation you already hold, the script underneath is
`apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" bash experiments/<name>/fit.sh`.

**Each `fit.sh` re-pulls the TPDdb tables before building its labels**, which needs outbound network and gets
it on a compute node. TPDdb is updated in place, so `!! tpddb HAS MOVED` there means the labels are newer
than the corpora; rebuild the corpora before reading a fit against them as final.

C is independent of D and E; it gates the optimization campaigns only. Start it whenever and do not let it hold
up the priors.

**The labels are built from TPDdb AND AutoTPD+ merged, since 2026-12-18.** Until then this script read
TPDdb alone while the corpus builders merged both, so the surrogates were fitted on roughly half the
available labels. **The merge happens first and curation second**, which is the rule: standardize,
deduplicate and reconcile over the union, so one compound cannot survive twice under two spellings and a
replicate disagreement *across* the two databases is reconciled rather than invisible.

AutoTPD+ is the better-structured source — `Degradation_Target_Gene` is already a canonical symbol,
`Cell_Line_STD` a standardized cell line, `Recruiter_Gene` the E3 ligase, where TPDdb gives free text for
all three — so its target column bypasses `target_symbol_map.tsv` rather than being normalized by it. A
curated map row still wins where one exists, so an alias family or a non-human tag applies to both
databases identically and they group together; otherwise a symbol stands for itself when it looks like an
HGNC one. That guard is load-bearing: `Cd274` is mouse capitalization for the ortholog of human CD274, and
upper-casing it would merge a mouse measurement into a human target.

What it adds, per panel target — rows written, TPDdb alone → merged:

| target | pDC50 | Dmax |
|---|---|---|
| SMARCA2 | 243 → **388** | 208 → **316** |
| AR | 414 → **604** | 528 → **639** |
| KRAS | 154 → **233** | 89 → **124** |
| BCL2L1 | 53 → **76** | 26 → **32** |
| PARP1 | 12 → **33** | **0 → 12** |

**PARP1's Dmax exists only in AutoTPD+**, which is why it read as absent before. The ragged-grid guard in
each `fit.sh` stays, because BTK's two endpoint sets are disjoint and EGFR has two Dmax compounds.

**Censored measurements are kept at the bound.** Settled 2026-12-18; they were dropped until then. A censored
row reports an inequality rather than a value — `DC50 > 10000 nM` means the assay reached 10 µM without
reaching 50% degradation. About 7.8% of TPDdb PROTAC DC50 rows carry an operator, and 685 of AutoTPD+'s 4,093
(16.7%): 415 `>`, 169 `<`, 77 `~`, 24 `<=`.

Dropping them was not the neutral choice it looks like: the `>` rows are the **measured inactives**, which a
reward fitted only on compounds that worked has never seen, and the `<` rows are the **most potent compounds in
the set**, whose removal truncates the very tail the optimization is shaped to reach. Keeping them costs
something in the other direction and it is worth being blunt about: **for `>` the retained number is not what
the experiment measured.** Recording pDC50 5.00 for a compound that never reached 50% degradation asserts a
potency it was shown not to have, and places it mid-range rather than past the weak end. `<` and `<=` err the
benign way, understating a real compound.

**Replicates that disagree sharply are reconciled, not averaged.** Settled 2026-12-18, applied over the
merged set. A group of replicates of one (compound, cell line, ligase, POI) whose spread exceeds **1.0
pDC50 log unit** or **0.30 Dmax** is not averaged: the largest internally agreeing subset is kept when it is
a strict majority and the only subset of its size, and the rest are discarded. Those thresholds come from
this project's own measurement rather than a convention — the within-group replicate SD is 0.405 for
SMARCA2 pDC50 and 0.095 for its Dmax, so each is about 2.5 to 3 replicate SDs.

The rule generalizes rather than special-casing: **two** replicates that disagree both go, because nothing
distinguishes the good reading from the bad one; a lone outlier among **three** goes alone; an evenly spread
triplet such as 5.0 / 6.0 / 7.0 and a **two-two** split are refused entirely, because those have no outlier,
they have no consensus. Measured on AR Dmax: 29 groups refused, all pairs, including 0.79 against 0.24 and
0.70 against 0.20 — readings that would have averaged to a number neither replicate supports. Each row
carries `replicate_spread`, `replicates_dropped` and `replicate_status`, and every refused group is listed
in `_PROVENANCE.json` with its values, so the decision is auditable without re-deriving which they were.

So **every such row is flagged**. The label table carries a `censored` column holding the operators behind that
row's replicates — `.` when all were exact, and both when a group mixes an exact reading with a bounded one —
and `_PROVENANCE.json` records the per-operator counts. `train-surrogate.py` reads columns by name and ignores
the rest, so the flag costs the fit nothing and a sensitivity analysis that excludes `>` rows needs no
re-derivation. **Run that sensitivity check before quoting any pDC50 figure**, and see
`manuscript/experiment-plan.md` § "Surrogate specification" for the limitation as it must appear in the paper.

## D. Train the three priors

Three priors, all trained on ZINC250k. They differ only in `max_n_nodes`, and a program becomes itself at the
transfer step; `PROGRAM.md` § "The prior structure" has the reasoning and the four costs it incurs.

| | Submit | `dataset_dir` | cap | Serves |
|---|---|---|---|---|
| D1 | `prior_small/jobs/preprocess_zinc`, then `prior_small/jobs/prior_zinc` | `zinc250k_n75` | 75 | glue, battery, surfactant, the benchmark |
| D2 | `protac_prior/jobs/preprocess_zinc`, then `protac_prior/jobs/prior_zinc` | `zinc250k_n150` | 150 | PROTAC |
| D3 | `cage_prior/jobs/preprocess_zinc`, then `cage_prior/jobs/prior_zinc` | `zinc250k_n440` | 440 | coordination cage |

The three rows are independent and can run at once. Within a row the preprocess job must finish before the
training job starts.

Three preprocess runs of one corpus is correct here. `max_n_nodes` sets the width of every stored tensor, so
one split set cannot serve two caps; the three write to three `dataset_dir`s and share one `smiles_file`.
Pointing two of them at one directory raises, because `max_n_nodes` is in `Workflow.SPLIT_IDENTITY_KEYS`.

**D1 has a blocker to decide about before you submit it.** `prior_small/jobs/preprocess_zinc` names three
corpora in `extra_dataset`: the glue corpus, Batt-SLM, and the surfactant corpus, which has not arrived. That
list is what gives the prior and its three task models one feature vocabulary, and the surfactant corpus is the
only one in the project whose `formal_charge` vocabulary carries −1 and +1. So either wait for it, or drop the
entry and accept a rebuild — the glue and battery programs then work immediately and the prior run has to be
repeated once the corpus lands. There is no third option; the vocabulary is baked into the checkpoint.

**D1 also has no walltime headroom.** `prior_small/jobs/prior_zinc` asks for 72:00:00, which is exactly the
cluster's ceiling — `sinfo` reports `3-00:00:00` — so there is nothing above it to ask for. The other two ask
for 48 hours. All
three come from the laptop anchors until A8 replaces them: the CPU estimate for this job is about 128 hours, and
a GPU is expected to come in far under the 72 asked for. Expected is not measured.

If A8 says 40 epochs at cap 75 will not fit, the remedy is not a longer job but one of:

- **Let it be killed and resubmit.** A training job writes `model_restart_<epoch>.pth` every epoch, so a kill
  at the wall costs at most one epoch. Set `restart: true` in the job's config and resubmit; it finds its own
  state, including the optimizer and the learning-rate schedule. [Restarting a killed
  job](#restarting-a-killed-job) is the table of what each job type recovers. `restart: true` resumes *this*
  job; `resume_from` is a different key, naming *another* experiment's checkpoint for transfer learning.
- **A larger batch size**, if [the tuning procedure](#batch-size-tuning) shows headroom.

Nothing orders the resubmission for you, here or in the preprocess-then-train pair in every row above.

## E. Hand over to the programs

From here each program is its own section under [Programs](#programs), with an owner, a submit order and its
own gate.

| | Submit | Waits on |
|---|---|---|
| E1 | `protac_transfer/jobs/preprocess_combined` — **start this before anything in D** | B2, B4 |
| E2 | the remaining `*/jobs/preprocess_*` | B2 |
| E3 | each program's `transfer_arm` and `scratch_control` | D for the arm, E2 for the control |
| E4 | the conditional models | E2 |
| E5 | the optimization campaigns, plus `screen-library.py` for each | C, E3, and each program's own gate |
| E6 | every remaining `*/jobs/generate_*`, then `aggregate-seeds.py` per experiment | E3, E4, E5 |

**E1 first, before D: it is the long pole of the run.** `split_type: warhead_scaffold` decomposes
all ~1.32M molecules with PROTAC-Splitter to group them by warhead scaffold, at 0.143 s each across 8
interpreters, and the cache starts cold. Days, not hours. `protac_conditional` uses `split_type: scaffold` and
is unaffected, as are the three non-bifunctional programs.

**Its walltime was 34 h and is 72 h since 2026-12-18 — the cluster ceiling, with no headroom.** The 34 h
derived the preprocessing alone, 1,326,499 molecules × 60 ms × 1.5, and never added the decomposition that
the same comment calls the larger cost. The two run in sequence, so the job is 34.6 h if the interpreter pool
reaches its measured 4.2× and 74.8 h if it reaches none of it; 34 h could not finish at either end, and the
fast end is the worse failure — dying with the preprocessing nearly done and the HDF5 not yet moved into
place. **A kill at the wall is survivable and that is why this is not blocked on measuring the pool.**
`tools/splitter-cache/` is written as decomposition proceeds and keyed by splitter model, so a resubmission
keeps every molecule already decomposed and pays the preprocessing alone. The 4.2× is the figure for the
`adaptive` splitter at 2.045 s per molecule, where a ~21 s interpreter startup is a hundredth of one
inference; at the primary xgboost model's 0.143 s that startup is a far larger share, so 4.2× bounds the
speedup rather than estimating it.

`scratch_control` waits on no prior, so submitting it alongside the preprocess jobs saves a day. For battery
and surfactant it *is* the published procedure, so the funnel is reported from it and the transfer comparison
separately.

For a transfer pair, what success looks like: `transfer_arm` reaches a lower validation loss in fewer epochs
than `scratch_control`, and its sample's heavy-atom distribution overlaps the task corpus rather than ZINC's.
Both arms converging to the same loss is a result, and a live possibility for PROTAC, whose base:task ratio is
inverted at 0.19 : 1.

## Not in this checklist

*Re-checked against the tree on 2026-12-15.*

| | Why it is absent |
|---|---|
| the REINVENT4 and Saturn baselines | they are not jobs and `submit.py` cannot run them. They live in `experiments/reinvent4_benchmark` and `experiments/saturn_benchmark`, neither of which exists yet, are launched by their own `submit_*.py`, and their molecules would be scored by `evaluate_external_sample`, which is unimplemented. Saturn's published PMO numbers are at a **1,000**-call budget, so quote them against `auc_top10_at_1k` and never against `auc_top10` |
| `protac_selectivity`, all three `rl_selectivity` jobs | they name `data/surrogates/protac_delta_pdc50_oracle.pickle`, which is not on disk and which no `fit.sh` writes. The delta-pDC50 model is specified nowhere |
| `battery_goal_directed`, all three `rl_nonf_lowdc` jobs | `score_components: ["battery_s7"]` with no `oracles:` block, and the six S7 terms are unimplemented. It raises at startup by design |
| the whole surfactant program | the in-house corpus and the pCMC model have not arrived. This also blocks `prior_small` from being built in its final form; see D1 |
| `cage_goal_directed` | no directory, no objective specified. `cage_transfer` runs; the optimization stage does not exist |
| the `cage_moc` second transfer stage | the metal-organic corpus does not exist. `scripts/cod-fetch-cages.py` and `cage-create-dataset.py --source moc` are written, and the CIF reader has never been validated end to end against a known structure — `cage_transfer/instructions.md` makes that a gate on the whole metal-organic half |

---

# Reference

Everything below explains a line of the checklist. Read it when you need it.
---

# Part 1: from nothing to a working GPU job

The cluster is Arrhenius, the NAISS system this project targets. Everything here was written on a MacBook with
no cluster access: the local commands were run, and nothing involving SLURM, CUDA or Apptainer was. The cluster
facts come from the NSC documentation. Treat the expected output as a prediction to check.

About an hour of attention; the slow parts are submitted and left.

---

## Storage

Read this before you copy anything anywhere. Arrhenius has three storage areas and they are easy to confuse.
Putting the clone, an image or a results tree in the wrong one fails hours later, on a quota, with the job half
done.

| Area | Quota / hard limit | Backed up | What belongs there |
|---|---|---|---|
| `/home/$USER` | **30 GiB / 45 GiB**, and **500,000 / 750,000 files**. NSC does not raise the home allocation | tape backups, planned or in place — the docs disagree, so do not rely on it | `~/.bashrc` and `~/.ssh`. Nothing else: no clone, no image, no caches, no output |
| `/nobackup/proj/disk/<project>` | per project, shared by everyone on it. 250 GiB is the documented floor, not an allocation — read yours off `storagequota` | **no, and there are no snapshots: a deleted file is gone** | the clone, both images, the data, every result |
| `/nobackup/proj/flash/<project>` | the same, on faster media, for projects that have one | no | anything I/O-bound enough to measure the difference |
| `/scratch/local` | node-local, sized in proportion to the cores allocated | no | staging inside a job only. **Erased between jobs**; copy anything you want to keep to `/nobackup` before the job ends |

**Quota is not the wall; the hard limit is.** `storagequota` prints both, for bytes and for files. Usage may sit
above the quota for a grace period — normally 30 days, and 90 for files while the Dardel migration runs — after
which it has to be back under. The hard limit is what a write actually fails against, and it is inflated during
the migration and will be lowered again.

Three consequences:

- **The file count runs out before the bytes do.** Check `storagequota` for files, and `storagereport <dir>` for
  cold data when it gets tight. It is also why the environment is an image, one file, and not a conda tree.
- **Project storage has no backup and no snapshots.** Raw downloads are re-fetchable and derived files
  rebuildable, which is why neither is committed. A trained checkpoint is neither.
- **Apptainer refuses to run an image stored under `$HOME`.**

### When the file quota is the problem

The project shares one file-count quota, and an environment of small files is what exhausts it. Nothing on
Arrhenius reports file counts per member, so this is a ladder, cheapest first:

1. **`storagequota -a`**, the documented per-member view. NSC describes it as data, not files, and says the
   per-user figures are not updated in real time, but it costs nothing and may answer the question.
2. **`lfs quota -u <user> /nobackup/proj/disk/<project>`**: per-user inode counts from Lustre's own quota
   accounting, with no directory scan at all. This is the right tool for the question and it is *unverified
   here*. NSC documents the filesystem as Lustre but mentions this command nowhere, so it either answers
   instantly or reports that user accounting is off. Get the member list from SUPR, or `getent group <project>`.
3. **Scoped counts, only if the first two come up empty.** `lfs find <dir> -type f | wc -l` queries the metadata
   servers directly; `du --inodes -d 1` is the GNU alternative. Both walk metadata for every file, so run them
   one subtree at a time and not on the project root. If it looks expensive, ask NAISS Support: the
   documentation offers exactly that for PIs and proxies.

**Ask first whether anyone has run `uv sync` or `bash tools/install.sh` directly on project storage.** That
needs no command and is usually the answer. Measured in a working copy, a native install of this project costs
about 53,700 files against two for the container route:

| | files |
|---|---|
| `.venv` | 27,536 |
| `tools/PROTAC-Splitter/.venv` | 20,059 |
| `tools/REINVENT4`, clone plus environment | 3,298 |
| `tools/RetroTAC`, `hf-cache`, `splitter-cache` | ~340 |
| the clone itself, plus `data/` | ~2,230 |
| **native route, total** | **~53,700** |
| **container route** | **2 `.sif` files**, with every environment inside them |

The datasets are the opposite problem: HDF5 and `.smi` files are byte-heavy and file-light. The other usual
suspects are conda environments (a hundred thousand small files each), pip caches moved off `$HOME`, unpacked
archives left beside their tarballs, and `_previous_run_*` directories from repeated reruns.

### Accounts and storage projects

The GPU nodes are charged to `<project>-gpu` and the CPU and fat nodes to `<project>-cpu`. The account has to
agree with the partition the job asks for, and a submission with no `-A` is rejected outright.
[Step 1](#the-accounts-and-paths-into-bashrc) sets both, either as the two whole strings or as one base string
`submit.py` suffixes per job.

**Do not derive a storage path from either.** An Arrhenius project name is also a directory name under
`/nobackup/proj/disk`, which makes it tempting, but the compute allocation and the storage allocation can be
different projects, and a group often keeps its data in a shared subdirectory instead of under `$USER`.
`$GI2_DATA` is its own value, set directly, and nothing in the code builds it from an account.

None of these appears in this repository, which is public: a project name identifies a funded allocation.

---

## Step 1: log in and set up your shell

```bash
ssh <username>@login.hpc.arrhenius.naiss.se
```

Expect `Password:` and then `Verification code:` — a NAISS allocation uses a password plus two-factor. A
EuroHPC allocation logs in through the EFP SSH CA instead. `tl.hpc.arrhenius.naiss.se` is the ThinLinc server if
you want a desktop.

### First person on the project, or joining one?

Joining is the short path. The two images and the corpora are built once per project and shared, so a second
person sets up a shell and goes straight to Step 4:

| | First person | Joining |
|---|---|---|
| A1, this step | writes the `~/.bashrc` block and chooses the shared paths | writes the same block, copying the shared paths verbatim |
| A2, the clone | clones the repository | it is already there |
| A3, the images | builds both, about an hour each | skip entirely |
| A4 onward | as written | as written |
| section B, the data | builds the corpora | already built; check the counts and move on |

Ask whoever set the project up for three strings — `$GI2_DATA`, `$GI2_SIF_GPU` and `$GI2_SIF_CPU` — and paste
them as they are. Everything else below is yours.

### What only you know

```bash
projinfo          # the projects you can charge, and their directory names
storagequota      # how much room the project has, in BYTES AND IN FILES
```

Your accounts come from `projinfo`. The storage project need not be the project your jobs charge, which is why
the paths below are set directly and not derived from an account.

### The accounts and paths, into .bashrc

Paste these two blocks. Each only appends, and each has a `grep` guard, so pasting twice is safe and anything
you already have is left alone. The quoted heredoc marker keeps `$GI2_DATA` unexpanded in the file, so the
paths built from it resolve in each new shell instead of being frozen now:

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

# --- GraphINVENT2: shared. Identical for everyone on the project ------------
# Set once by whoever goes first; everyone after copies these three verbatim.
# GI2_DATA is a STORAGE project, which need not be the project the jobs charge,
# and a shared group directory is as valid as a per-user one. Shape:
#   /nobackup/proj/disk/<storage project>/<whatever the group uses>
export GI2_DATA=CHANGEME_absolute_path_under_nobackup

# The two images: built once per project, read by everyone. They differ only by
# architecture -- gpu is aarch64 (GH200 with Arm Grace), cpu and fat are x86-64
# (AMD Turin) -- so there is nothing per-person in them and nobody should build
# their own. submit.py picks per job from `gpus`.
export GI2_SIF_GPU=$GI2_DATA/graphinvent2-aarch64.sif
export GI2_SIF_CPU=$GI2_DATA/graphinvent2-x86_64.sif

# --- GraphINVENT2: the clone ------------------------------------------------
# One clone per project is what these instructions assume: the corpora and the
# split sets then exist once, which is what makes two people's numbers
# comparable. Point this at the clone that is already there, or at where you are
# about to make it.
export GI2_ROOT=$GI2_DATA/GraphINVENT2

# Jump to the clone and check the session, in one word.
alias gi2='cd "$GI2_ROOT" && source scripts/cluster-env.sh'
EOF
```

Replace the `CHANGEME_*` placeholders with your real values. `scripts/cluster-env.sh` refuses to proceed while
any survives, so a forgotten one fails at the next step and not at submission. Then paste this on its own, since
it replaces the shell and nothing after it in the same block would run:

```bash
exec bash -l
```

If you keep only the base project — `export NAISS_PROJECT=<project>`, no suffix — that works too: `submit.py`
appends `-gpu` or `-cpu` per job. Set either the pair or the base; the pair wins when both are set, and
`cluster-env.sh` checks that one route is complete.

**Check:**

```bash
echo "$ARR_GPU | $ARR_CPU | $GI2_ROOT | $GI2_SIF_GPU | $GI2_SIF_CPU"
```

Five non-empty values: two accounts differing only in their `-gpu` / `-cpu` suffix, and three paths under
`/nobackup`. And `storagequota` reports room in both columns — budget tens of GB for a drug-like dataset and
about 7 GB for the combined PROTAC corpus once preprocessed, and remember that the file count is the quota that
usually runs out first. [Storage and the data root](#storage-and-the-data-root) has the arithmetic.

**If it fails:** a placeholder left unedited shows up as `CHANGEME_` in the output. Two accounts that differ by
more than the suffix are two different projects; check which one has the GPU hours. No storage directory at all
means no allocation to write into, and nothing below works — a GPU allocation, a CPU allocation and a storage
allocation are three separate grants and this project needs all three.

**Why these live in `~/.bashrc` and not in a sourced script.** Three things outside your terminal read them:
`sbatch` copies your environment into the batch job, `config/defaults.yaml` expands the `${...}` values when a
config layer is read, and the data jobs pick their interpreter from `$GI2_SIF_CPU`. Variables that existed only
in sourced sessions would make all three depend on remembering to source. The `GI2_*` names are this project's,
so they cannot collide with another project's roots in the same file.

Nothing per-person is edited into a tracked file. `config/defaults.yaml` ships `account_gpu: ${ARR_GPU}`,
`account_cpu: ${ARR_CPU}`, `account: ${NAISS_PROJECT}` and the two `container_*` keys as `${GI2_SIF_GPU}` /
`${GI2_SIF_CPU}`, and reads every one from your shell. On a laptop, where none is set, each resolves to null.

---

## Step 2: clone into project storage

Joining an existing setup? There is nothing to do here. Type `gi2`; if it prints `cluster-env: ready` you are in
the clone and can go to Step 4.

The first person makes it:

```bash
mkdir -p "$GI2_DATA"
cd "$GI2_DATA"
git clone <repo-url> GraphINVENT2
cd GraphINVENT2
source scripts/cluster-env.sh
```

`cluster-env.sh` is the per-session check. It confirms the accounts and paths are set, points Apptainer's cache
away from your 30 GiB home, prints what the session has, and refuses to succeed if the working directory is not
under `/nobackup`. Source it at the start of every session, or type `gi2`.

One shared clone is what these instructions assume, so that the corpora and the split sets exist once and two
people's numbers are comparable. Two conventions make that safe, and both are worth agreeing before anyone
submits:

- **One person per program.** Each program's jobs write into their own `experiments/<program>/jobs/*/results/`,
  so distinct programs never collide. Two people running the *same* job would: the second run moves the first's
  results into `_previous_run_*` rather than refusing.
- **One person pulls.** The repository is bind-mounted into the running container, so a `git pull` changes the
  code under every job that starts after it. Pull when nothing is queued, and tell the others.

A per-person clone is the alternative, and it costs you the shared datasets: `data_root` defaults to
`data/datasets` inside the clone, so a second clone either rebuilds every corpus (hours, and its splits are not
guaranteed to match) or overrides `data_root`, which is a tracked key and so a decision for the whole project.

**Check:** `cluster-env: ready`, and the paths it prints all under `/nobackup`. Then `pwd -P` equals `$GI2_ROOT`
and contains no spaces.

**If it fails:** the guard prints what it expected and how to move a clone that landed in the wrong place. A
clone elsewhere under `/nobackup` is reported as a mismatch and not refused, since `submit.py` renders absolute
paths from wherever it is run. A path containing spaces breaks the editable install, which is why the laptop
copy runs `python submit.py` from the repo root; on the cluster, avoid it.

---

## Step 3: build the images

Check whether this is already done — it is once per project.

```bash
ls -l "$GI2_SIF_GPU" "$GI2_SIF_CPU"
apptainer exec "$GI2_SIF_CPU" python -c "import torch; print(torch.__version__)"
```

Two readable files and a version number mean you are finished with Step 3. The second command names the x86-64
image because that is the one a login node can run. The aarch64 image gives `exec format error` anywhere but a
`gpu` node, which is the architecture split working and not a broken image; to check that one, run it inside a
`gpu` allocation.

`Permission denied` means the permissions, not the build. Whoever built them should make them group-readable,
and every directory on the path traversable:

```bash
chmod 0644 "$GI2_SIF_GPU" "$GI2_SIF_CPU"
chmod 0755 "$GI2_DATA"
```

When `uv.lock`, `pyproject.toml` or `tools/install.sh` changes, one person rebuilds both and tells the others.
Nothing checks an image against the lock, so a stale one is a silently old environment for everyone sharing it.

There are two images because the `gpu` partition is aarch64 and `cpu`/`fat` are x86-64. The Arrhenius
documentation is explicit: "build your container on the right node type ... if you are going to use it for the
GPU partition build it in a job on the GPU partition." Each build runs on its own partition, and the two are
independent.

### As a batch job

A build needs a node of the right architecture, not a person watching it:

```bash
gi2
mkdir -p logs
sbatch -A "$ARR_GPU" -p gpu --gpus=1   -t 03:00:00 scripts/build-image.sbatch gpu
sbatch -A "$ARR_CPU" -p cpu -n 1 -c 16 -t 03:00:00 scripts/build-image.sbatch cpu
```

`logs/build-<jobid>.out` carries the whole `%post` transcript, and the job ends by printing the new image's
architecture and torch version. That is the check A3 asks for, run while a node of the right kind is still under
it, which matters because the aarch64 image cannot be checked from a login node at all.

`build-image.sbatch` takes `gpu` or `cpu` and refuses to build the wrong one: it compares `uname -m` against the
architecture that target implies and stops if they disagree. Submitting the `gpu` build to the `cpu` partition
would otherwise write an x86-64 image to `$GI2_SIF_GPU` and fail every training job with `exec format error`,
hours later.

Three hours is generous for a build whose cost is network: torch, a 1.48 GiB REINVENT4 clone and the 1.5 GB
RetroTAC ensemble. A job that finishes early is charged for what it used.

### Or interactively

Paste each `interactive` line on its own; it replaces your shell.

The aarch64 image, for the `gpu` partition:

```bash
interactive -A "$ARR_GPU" -p gpu --gpus=1 -t 01:00:00
```

```bash
gi2
mkdir -p "$APPTAINER_CACHEDIR"
apptainer build --fakeroot "$GI2_SIF_GPU" container/graphinvent.def
exit
```

The x86-64 image, for the `cpu` partition, which every `preprocess` job and both data jobs run on:

```bash
interactive -A "$ARR_CPU" -p cpu -n 1 -c 16 -t 01:00:00
```

```bash
gi2
mkdir -p "$APPTAINER_CACHEDIR"
apptainer build --fakeroot "$GI2_SIF_CPU" container/graphinvent.def
exit
```

One definition, two images: `container/graphinvent.def` resolves its own torch wheel per architecture and
asserts the result, so the difference is in what the build produces, not in what you type.

Four things in those lines are not obvious:

- **`--gpus=1`, and never `--nodes`/`-N`.** Without `--gpus`, `salloc` allocates every GPU on the node — it says
  so: "Allocating 4 per node for a total of 4 GPUs" — and `-N` allocates the full node outright. The build needs
  no GPU at all: `%test` only asserts `torch.version.cuda`, a property of the wheel, so the `gpu` partition is
  here for its architecture alone.
- **`$APPTAINER_CACHEDIR` on `/scratch/local`**, set by `cluster-env.sh`. The default is `~/.apptainer`, and
  about 19 GiB does not fit a 30 GiB home.
- **The images go on project storage.** Apptainer here refuses to run one from `$HOME`.
- **`--fakeroot` works on Arrhenius**, which both builds settled. The documentation still does not say whether
  it is permitted, so if a future build is refused, try without it and then the native install below.

Each image holds the project's dependencies resolved from `uv.lock`, plus PROTAC-Splitter, RetroTAC and
REINVENT4 in their own interpreters and the RetroTAC ensemble weights, so a compute node needs no network. It
does not hold the repository or the data: both are bind-mounted, so editing a config or a source file takes
effect without a rebuild. The header of `container/graphinvent.def` says what is inside and why. Both are
gitignored and neither is committed, each being about 19 GiB and built against the machine it runs on; copying
one between partitions defeats the reason there are two.

`%post` and `%test` both assert that `torch.version.cuda` is not `None`, because a CPU-only wheel imports fine,
runs fine, and produces correct metrics at CPU speed instead of failing. If an aarch64 build ever stops there,
the comment above the assertion in `container/graphinvent.def` has the one-line fix.

**Check:**

```bash
apptainer run --nv "$GI2_SIF_GPU" -c "import platform, torch; print(platform.machine(), torch.__version__, torch.version.cuda)"
```

On a `gpu` node this prints `aarch64`, a version of 2.11 or higher, and a CUDA version that is not `None`; the
same against `$GI2_SIF_CPU` on a `cpu` node prints `x86_64`. The build asserts the CUDA half in `%post` and
`%test`, so this confirms that the image you have is the image it built and that you have not swapped the two.

30 to 60 minutes of wall clock each, mostly downloading torch and the RetroTAC ensemble. Charged as the
partition it runs on, so do not leave an interactive session open afterwards.

**If it fails:**

- A permission error from `build` means `--fakeroot` was refused, which has not happened here — both images
  built with it. Try without the flag, and if that fails too, fall back to the native install and record it in
  `TODO.md`.
- Out of space, or a quota error: check that `$APPTAINER_CACHEDIR` is under `/scratch/local` and not
  `~/.apptainer`. `source scripts/cluster-env.sh` sets it, and a build started before sourcing it writes about
  19 GiB into a 30 GiB home.
- `exec format error` from a job rather than from the build means the images are swapped. Check `$GI2_SIF_GPU`
  and `$GI2_SIF_CPU` against the architecture each build printed.
- `Building wheel for <package>` means a dependency fell through to a source build. The image carries no
  compiler, so this fails immediately instead of compiling for twenty minutes and then failing. Check that
  package; do not add a toolchain.
- `apptainer: command not found` would be unexpected: the documentation says "Apptainer is available on
  Arrhenius to run and build containers" and names no module. Check `ml avail` before concluding anything.

**The aarch64 image was built on Arrhenius and runs, 2026-12-17.** The Step 5 self-test reports Python 3.13.18
on aarch64 from `/opt/.venv/bin/python`, `torch 2.14.1+cu130` with CUDA 13.0 on a GH200, rdkit 2026.09.1, h5py
3.16.0 and xgboost 3.4.1. So the build is permitted, uv's CPython resolves, the aarch64 wheel is a CUDA build,
and the `%post` assertion never fired. **All seven checks passed on 2026-12-18**, the seventh — `dev_zinc`
preprocessed and trained end to end — in 146 s.

**The x86-64 image was built on 2026-12-16 and verified from a login node on 2026-12-17**, which is possible
for that half and not for the other, since the login nodes are x86-64. It reports `x86_64`, a CUDA-enabled
torch, rdkit, h5py and numpy, and **PROTAC-Splitter and RetroTAC both import inside it**. Still unverified:
whether those two import under **aarch64**, which only a GPU node can answer — the self-test does not cover it,
because its xgboost check fits this project's own xgboost rather than the splitter's interpreter. Nothing
before the first `generate` job depends on the answer. See TODO 102.

### The native install

Apptainer does not run on macOS and a container cannot reach MPS, so the laptop always uses this route and the
platform guarantees in `CLAUDE.md` depend on it continuing to work. On a cluster it is the fallback for a
refused build.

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

Without the `metrics` extra, `fcd` records null in every run and the headline unconditional number does not
exist. It is a pure-Python wheel over torch/numpy/scipy with the ChemNet weights inside it, so there is nothing
to download at run time.

Then warm the RetroTAC ensemble, which the image build does for you and this route does not. Do it before the
first job that needs it, so a download is not what a queued job is waiting on:

```bash
export HF_HOME="$PWD/tools/hf-cache"
tools/RetroTAC/.venv/bin/python -c "
from retrotac.models.ensemble import RetroTAC
m = RetroTAC.from_pretrained('ailab-bio/RetroTAC', device='cpu')
print(m.predict(['CCO', 'c1ccccc1']))"
```

Four notes on this route:

- **Do not load an `hdf5` module.** The h5py wheel bundles its own libhdf5, and two copies in one process abort
  with a version mismatch.
- **Do not create a conda environment on project storage.** A conda tree is on the order of a hundred thousand
  small files against a shared file quota; this uv venv is a few thousand, and an image is one.
- **It needs doing twice, once per architecture**, if you want it on both partitions: a venv built on a Grace
  node does not run on a Turin one. That is the strongest argument for the container route.
- **Arrhenius' own build environments are the alternative to uv**: `GPU/buildenv-nvhpc/25.9-cu13.0` and
  `buildenv-intel/2025b-eb`, loaded with `ml`. GPU-prefixed modules load only on the GPU partition. Untried here.

This route carries no CUDA assertion, so a wrong torch wheel shows up as a job that runs at CPU speed and
reports plausible metrics, and it warms no RetroTAC cache.

---

## Step 4: check the rendered scripts

There is nothing to edit here. Every value is read from your environment; `config/defaults.yaml` ships:

```yaml
slurm:
  account_gpu: ${ARR_GPU}           # from ~/.bashrc, Step 1. Whole strings,
  account_cpu: ${ARR_CPU}           # one per partition. These win when set.
  account: ${NAISS_PROJECT}         # or the BASE string, which submit.py
                                    # suffixes -gpu / -cpu per job.
  container_gpu: ${GI2_SIF_GPU}     # aarch64, for the gpu partition
  container_cpu: ${GI2_SIF_CPU}     # x86-64, for the cpu partition
```

A `${VAR}` in any config value is expanded when the layer is read. An unset variable resolves the value to
null, not to an empty string, which is what keeps a laptop behaving as it always did: no `$NAISS_PROJECT` there,
so `slurm.account` is null and `submit.py` raises its named error instead of rendering `#SBATCH -A ` and letting
sbatch reject the job minutes later.

This step only confirms they reached the rendered scripts, in both shapes, since a GPU job and a CPU job come
out differently:

```bash
gi2
apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/render-sbatch.py \
    experiments/tutorial_unconditional/jobs/debug \
    experiments/tutorial_preprocess/jobs/debug
grep -E '^#SBATCH -A|^#SBATCH -p|apptainer exec' \
    experiments/tutorial_unconditional/jobs/debug/run.sbatch \
    experiments/tutorial_preprocess/jobs/debug/run.sbatch
```

The training job should carry `-A <project>-gpu`, `-p gpu` and the aarch64 image; the preprocess job
`-A <project>-cpu`, `-p cpu` and the x86-64 one. All three come from the job's `gpus` value, so they cannot
disagree.

If one project should pay for some jobs and another for the rest, override per experiment, naming a variable
there too and not a literal:

```yaml
# experiments/<exp>/experiment.yaml
slurm:
  account: ${NAISS_PROJECT_OTHER}
```

An account that already ends in `-gpu` or `-cpu` is used as it stands, so an override can name a whole string
when it has to, and nested blocks merge key by key, so setting `account` alone keeps the rest of `slurm:`.

Give the image as an absolute path, since `run.sbatch` is submitted from wherever you are standing. The rendered
`srun` line reads `apptainer exec --nv -B <repo> -B <data_root> <your.sif> python submit.py <job>`. `data_root`
is bound only when absolute, a relative one being inside the repository, and `--nv` appears only on a GPU job,
the `cpu` nodes having no NVIDIA driver to bind.

**Check:** the `grep` above prints an `#SBATCH -A` line carrying your account and an `apptainer exec` line
carrying your image path.

**If it fails:** an empty `#SBATCH -A`, or the `slurm.account is unset` error, means `$NAISS_PROJECT` is not set
in *this* shell — Step 1 writes it to `~/.bashrc`, which a fresh login reads but a shell opened before that edit
does not. The same goes for a missing `apptainer exec` line, which means the matching `$GI2_SIF_*` is unset or
names an image that has not been built. Neither needs a file edited. An account rejected at submission is
usually the suffix: check `projinfo`, and check that `$NAISS_PROJECT` does not already carry `-gpu` or `-cpu`,
which would render `<project>-gpu-cpu`. `cluster-env.sh` refuses that case, so sourcing it is the quicker
diagnosis.

### Submitting a job

`python submit.py <job> --slurm` is the laptop command and does not work on a login node here, which is why
every submission below is two steps. It does two things in one process: it renders `run.sbatch`, which needs the
dependencies, and then shells out to `sbatch`, which needs a SLURM client. Arrhenius gives each of those to a
different place — the dependencies are only in the image, and the image sets its own `PATH` with no `sbatch` in
it. So the halves run separately:

```bash
apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/render-sbatch.py \
    experiments/<exp>/jobs/<job>            # inside the image: writes run.sbatch
sbatch experiments/<exp>/jobs/<job>/run.sbatch   # outside it: the host's sbatch
```

Usually only the second line is the submission, because B3 renders every job in the tree at once. The first
line is there for the case that matters: **a config you edited is not in `run.sbatch` until you re-render it.**
`--slurm` could not submit a stale script, since it rendered and submitted in one breath. This can, so re-run B3
after editing any `config.yaml` or `experiment.yaml`, and after `estimate-walltime.py --write`, which edits
every walltime in the tree. B3 takes seconds; re-render rather than reading the file to decide.

**The two steps are the only route**, settled 2026-12-17: `apptainer exec "$GI2_SIF_CPU" which sbatch` prints
nothing, so NSC binds no SLURM client into containers and `submit.py --slurm` cannot submit from inside one.
That is why this document never uses the one-step form.
---

## Step 5: submit the self-test

```bash
mkdir -p logs            # sbatch resolves -o before the script runs
GRAPHINVENT_SIF="$GI2_SIF_GPU" sbatch -A "$ARR_GPU" \
    scripts/cluster_selftest.sbatch
squeue -u "$USER"
```

`GRAPHINVENT_SIF` points the self-test at the image instead of a venv, so that this job tests the environment
the real jobs will use. Leave it unset only if you took the native route. The script asks for `--gpus=1`,
`-p gpu` and `-c 16`; the account is passed on the command line, and it needs the `-gpu` suffix to match the
partition.

This tests the GPU half. The CPU half — the x86-64 image on the `cpu` partition — is exercised by
`scripts/build-corpora.sbatch`, which prints the interpreter it chose in its first lines.

Under 10 minutes of wall clock once it starts. While it queues, start the downloads and the x86-64 image build;
[section A](#a-cluster-setup) has the three commands.

**Check:** `logs/selftest-<jobid>.out` ends with `PASS: all 7 checks passed.`

**If it fails:** the script stops at the first failure and names it. The seven checks are, in order: the
interpreter and its architecture; torch and CUDA; an RDKit SMILES round trip; an h5py write and read on the data
root, which also proves the filesystem is writable from a compute node; an xgboost fit; a GGNN forward and
backward on the GPU with finite gradients; and the development preprocess and training jobs end to end. Each
message says what to do.

- Check 2 failing with "built against CUDA" but no visible device usually means the driver is older than the
  toolkit the wheel needs. `nvidia-smi` on the compute node gives the driver version.
- Check 4 failing is a filesystem problem, not a Python one: the data root is somewhere the compute nodes
  cannot write.
- Check 7 failed on a missing `dev_zinc/split_scaffold/train.h5` on every clone until 2026-12-17, because it ran
  the training job alone while `*.h5` is gitignored. It runs the preprocess job first now. A `FileNotFoundError`
  on a `.h5` from any other job means the same thing and has the same remedy: run that job's `preprocess` first.

The same checks run without SLURM, which is how the logic was tested:

```bash
python scripts/cluster_selftest.py          # add --require-cuda on a GPU node
```

Run on a GH200 node on 2026-12-17, checks 1 to 6 passed: the aarch64 image, `torch 2.14.1+cu130` reporting CUDA
13.0 against driver 580.196.11, the GH200 at capability 9.0, RDKit, an h5py write to project storage from the
compute node, xgboost 3.4.1 in its subprocess, and a GGNN forward and backward on the device. That log is what
settles the aarch64 CUDA question the rest of this document hedges about.

---

## Step 6: run one tutorial job through SLURM

```bash
sbatch experiments/tutorial_unconditional/jobs/debug/run.sbatch
```

Every job in this document is submitted exactly that way, one `sbatch` of a rendered `run.sbatch`;
[Submitting a job](#submitting-a-job) says why it is two commands here rather than `submit.py --slurm`.

**Check:** four things, in this order.

1. `experiments/tutorial_unconditional/jobs/debug/run.sbatch` exists and its `#SBATCH` lines say what you
   expect. It is the file you just submitted and the only one: Step 4 rendered it, and nothing else writes it.
2. `squeue -u $USER` shows the job, then stops showing it.
3. `.../logs/slurm-<jobid>.out` ends without a traceback.
4. `.../checkpoints/` holds a `model_restart_*.pth`, and `.../results/config.resolved.yaml` records what ran.

**If it fails:**

- Rejected at submission: read `run.sbatch`. The account, the partition and the `-t` are the usual culprits.
- Starts and dies immediately: the module line or the image path. The script does `cd` to the repository root
  and runs `submit.py` inside the image, so compare its `apptainer exec` line against the one you rendered.
- Nothing in `logs/`: the `#SBATCH -o` path is absolute and is resolved before the script runs. If the job
  directory is not writable from the compute node, SLURM has nowhere to put the output and fails silently.

To watch a run, point TensorBoard at the job's log directory:

```bash
tensorboard --logdir experiments/<exp>/jobs/<job>/logs/tensorboard/
```

This needs `use_tensorboard: true`, and without it an optimization run keeps no per-step record at all. Any run
you intend to report should set it, since the collapse of diversity over steps is only visible as a trajectory.

*Unverified: the rendering was tested, the submission was not.*

---

## Step 7: measure one epoch on the GPU

This needs the ZINC corpus, so it runs after B2 even though it is listed as A8: it belongs to the setup rather
than to any program, but the subset it times is cut from `data/datasets/zinc250k/zinc250k.smi`.

The anchors in `scripts/estimate-walltime.py` were measured on a laptop, and three jobs come out above a
typical partition limit because of it. There is no correction factor to apply, because the CPU-to-GPU ratio is
not uniform across job types: training is dense linear algebra and should gain the most, generation is a
sequential loop with a Python-level decode and will gain least. So measure the one number that decides the
schedule.

`prior_small/jobs/prior_zinc` is the long pole of the training work, so measure that one. The single longest job
is `protac_transfer/jobs/preprocess_combined`, but that is splitter decomposition on CPU, not GPU epochs, and
says nothing about the schedule.

Paste this on its own, since `interactive` replaces your shell. One GPU, which is what is being measured:

```bash
interactive -A "$ARR_GPU" -p gpu --gpus=1 -t 01:00:00
```

Then, inside it, build a subset, preprocess it, and time a single epoch:

```bash
gi2

# A seeded 3,000-molecule subset of the corpus you already built. /scratch/local
# is node-local and erased between jobs, which is right for a throwaway subset --
# but it means this runs INSIDE the interactive job, not on the login node.
M=/scratch/local/$USER/zinc_epoch
mkdir -p $M/data/zinc_subset $M/jobs/pre $M/jobs/train

# You are on a GPU node, so the image is the aarch64 one, and /scratch/local has
# to be bound explicitly: Apptainer binds $HOME, /tmp and the working directory,
# and nothing else.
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

No `--slurm` and no `sbatch`: you are already inside the allocation, so these run the job in this process.

Read the `time elapsed` line from the training job and divide by the training subgraph count, which the
preprocess job prints and `train.h5` carries:

```bash
$SIF python -c "import h5py; print(h5py.File('$M/data/zinc_subset/train.h5')['nodes'].shape[0])"
```

Measured here for comparison, same subset and settings, 57,033 training subgraphs from 2,400 molecules:

| device | one epoch | per subgraph | 40 epochs on the full corpus | request after ×1.5 |
|---|---|---|---|---|
| laptop CPU | 91.9 s | 1.612 ms | 85 h | 128 h |
| laptop MPS | 54.9 s | 0.962 ms | 51 h | 76 h |
| GH200 | **measure it** | | | |

The MPS row is the laptop's own GPU and is not a prediction of a GH200; it is there to show that the CPU row is
an upper bound. Put your measured per-subgraph number into `ANCHORS` in `scripts/estimate-walltime.py`, keyed by
`max_nodes`, re-run with `--write`, and every job in the project is re-sized from hardware it will run on.

If the measured number still puts `prior_zinc` above the cluster maximum, split it across submissions. Training
resumes from its last checkpoint with the optimizer and the learning-rate schedule intact, so three 40-hour
submissions and one 120-hour submission reach the same model.

## Step 8: find the usable batch size

See [batch size tuning](#batch-size-tuning). About 30 minutes of interactive GPU time, after Step 6.

---

## Step 9: the smoke chain

Four jobs that exercise the whole pipeline before any corpus is downloaded. They read the committed `dev_protac`
and `dev_protac_classes` fixtures, run on the `cpu` partition, and finish in minutes. Run them after the images
and before section B: a pipeline fault found here costs minutes, and the same fault found after section D costs
days.

```bash
gi2
sbatch experiments/protac_transfer/jobs/smoke_preprocess/run.sbatch
# wait for it; the three below read its HDF5
sbatch experiments/protac_transfer/jobs/smoke_train/run.sbatch      # transfer path
sbatch experiments/protac_conditional/jobs/smoke_train/run.sbatch   # conditional path
sbatch experiments/protac_goal_directed/jobs/smoke_rl/run.sbatch    # RL path, one target
```

| job | what it exercises |
|---|---|
| `smoke_preprocess` | SMILES → splits → HDF5, and the feature vocabulary the other three load |
| `smoke_train`, 2 epochs | the `unconditional` loop, which is also the transfer loop: transfer learning is this with `resume_from` set |
| `smoke_train`, conditional | the condition vector reaching the model, and the per-class metric path |
| `smoke_rl`, 2 steps | the `goal_directed` loop, the oracle call path and the budget accounting |

None of them is a result. Two epochs on a 1,000-molecule fixture says the code path executes and nothing about
chemistry. The equivalents for the other programs exist too (`ls -d experiments/*/jobs/smoke_*`), and `mg_*` is
the cheapest set for a second opinion.

**Check:** a `results/metrics.json` under each of the four job directories, and no traceback in `logs/`.

**If it fails:** this is the cheapest failure in the document, so read the traceback instead of working around
it. A `KeyError` on a feature name means the preprocess job and the training job disagree about the vocabulary,
which is the failure the chain exists to catch.

---

## Storage and the data root

Cluster home directories are small and the HDF5 files are not. Measured on a 400-molecule subset of a drug-like
set, so you can scale it:

| `max_nodes` | Uncompressed bytes per subgraph | Uncompressed for 400 molecules |
|---|---|---|
| 70 | 68,182 | 679 MB |
| 85 | 87,892 | 876 MB |
| 100 | 109,402 | 1,090 MB |
| 120 | 140,882 | 1,404 MB |

Roughly one subgraph per heavy atom plus two, so a dataset of *M* molecules averaging *A* heavy atoms with
`max_nodes = N` needs about `M × (A + 2) × bytes_per_subgraph(N)` before compression. At `max_nodes = 100` that
is about 11 MB per molecule uncompressed.

The HDF5 is written gzip-compressed, which changes these numbers by a lot: `action_probs` and `edges` are
one-hot and over 99% zeros. On the same 400-molecule subset at `max_nodes = 120`, 1,561 MB of array data became
2.57 MB on disk, a factor of 607, and the arrays read back byte-identical to an uncompressed run. The cost is
CPU: preprocessing went from 20.9 s to 34.3 s and two training epochs from 62.8 s to 66.7 s.

So plan disk from the uncompressed column divided by a few hundred, and plan walltime and RAM from the
uncompressed column itself, because that is what is decompressed into memory. The ratio depends on the
vocabulary and the sparsity, so measure it on your own subset rather than trusting 607, and measure on a small
subset before committing to a full preprocessing run.

### Choosing `max_nodes`

The three caps are fixed at 75, 150 and 440, one per prior, set by the maximum of each program's task corpus
plus headroom; `CLAUDE.md` § Hyperparameters carries the reasoning. Nothing in the checklist asks you to choose
a cap. What follows is how to inspect a corpus you are adding.

Preprocessing detects a percentile itself when no cap is set; a value in the config wins, so a run stays
reproducible.

```bash
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
    python scripts/scan_features.py --corpus <your>.smi   # or the .sdf
```

That prints both the percentile and the observed maximum. On the drug-like set here the percentile is 60 against
a maximum of 72, so taking the maximum would have made every row 44% larger for the last 1% of molecules.
Molecules above `max_nodes` are dropped before splitting and counted as `split.n_dropped_oversized` in
`preprocessing.yaml`. Check that number: far above 1% of the set means the percentile is not describing your
data.

Keep the repository and the data on project storage. This is the layout the variables of
[Step 1](#step-1-log-in-and-set-up-your-shell) describe:

```
/nobackup/proj/disk/<project>/<group path>/  == $GI2_DATA
    graphinvent2-aarch64.sif                 == $GI2_SIF_GPU, for the gpu partition
    graphinvent2-x86_64.sif                  == $GI2_SIF_CPU, for cpu and fat
    GraphINVENT2/                            == $GI2_ROOT
        experiments/                         job directories and their output
        data/datasets/                       the corpora and the HDF5 files
```

`data_root` in `config/defaults.yaml` is the base for any relative `dataset_dir`, and the default is relative, so
the datasets sit inside the clone and are already under `/nobackup`. To put them on a different filesystem, name
a variable rather than a path:

```yaml
data_root: ${GI2_DATA}/datasets
```

A job directory's outputs are written inside the job directory, so `experiments/` follows the clone. If you need
it elsewhere, either pass the job path directly, since `submit.py` takes any path, or symlink
`experiments -> $GI2_DATA/experiments`. Nothing in the code assumes either location.

---

## Model artifacts

No `.pickle` or `.pkl` is committed, anywhere: both are gitignored at the root with no exceptions. A fresh clone
therefore has none of the model artifacts, and this section is the one place that says how to produce each.

> **PENDING: the RetroTAC ensemble is being replaced.** Flagged 2026-12-18. A newer retrained ensemble from the
> same authors is expected, and the pin in `src/metrics/_retrotac.py`
> (`ailab-bio/RetroTAC`, revision `d4bed92`) is the current one rather than the intended one. **Do not report a
> bifunctional `retrotac_*` figure, `quality_filtered_top10_mean`, `retrotac_pass_rate` or triage rate as final
> until it lands and is calibrated.** Four things move together and none follows automatically: the repo id and
> revision in `_retrotac.py`; the `Pinned to` row in `tools/README.md`; `QUALITY_RETROTAC_MIN` in
> `src/metrics/_budget.py`, which is **already** uncalibrated against the present pin because its 0.30 floor was
> matched to 94.0% of real degraders under the superseded single GNN, so a second change leaves it two models
> stale; and every committed `retrotac_*` number, each of which measures whichever model produced it. A
> different predictor has a different spread.

| | How it arrives | How it is pinned |
|---|---|---|
| **Downloaded** | `bash tools/install.sh`, which the image build runs, into `tools/hf-cache/` or `tools/pmo-oracles/` | by **revision or sha256**. Re-running it anywhere gives the same bytes |
| **Fitted here** | one of three `experiments/surrogate_*/fit.sh`, which re-pull the raw TPDdb tables and rebuild their label tables from those — **not** from the committed corpora, and **not** from AutoTPD+, which they do not read at all | by **procedure**: the script, its seed and the `.log` beside the pickle. A refit after a new TPDdb pull is a different fit, which is why the log and `PERFORMANCE.md` are committed and the pickle is not |

### Downloaded by the container build

| Artifact | Fetched by | Loaded by |
|---|---|---|
| `ailab-bio/RetroTAC`, the 27-member ensemble, 1.5 GB → `tools/hf-cache/` | first use, or the image build; pinned to revision `d4bed92` in `src/metrics/_retrotac.py` | `retrotac_*`, the bifunctional triage stack |
| PROTAC-Splitter's XGBoost edge classifier → `tools/hf-cache/` | `tools/install.sh` | every `warhead_*` metric, and `split_type: warhead_scaffold` |
| `tools/pmo-oracles/{drd2,jnk3,gsk3b}.pkl` | `tools/install.sh`, which also asserts each separates its own reference actives from inactives | `benchmark_sample_efficiency`'s three classifier tasks |

These weights were never committed, `tools/.gitignore` already excludes the cache, and `HF_HOME` points inside
`tools/` so nothing lands in a 30 GiB home. The image build downloads them while it still has a network.

### Fitted here

```bash
gi2
sif="apptainer exec -B $GI2_ROOT -B $GI2_DATA $GI2_SIF_CPU"
$sif bash experiments/surrogate_protac_optimization/fit.sh   # the PROTAC reward
$sif bash experiments/surrogate_protac_evaluation/fit.sh     # the evaluation oracle
$sif bash experiments/surrogate_mg_optimization/fit.sh       # the MG reward
```

Each re-downloads TPDdb, rebuilds its `data/surrogates/*.tsv` label tables and writes its pickles beside a
`.log`. Minutes on a login node or in the `cpu` session of [B2](#b2-the-corpus-builds); nothing here needs a GPU.

| Pickle | Written by | Loaded by |
|---|---|---|
| `surrogate_protac_optimization/pooled/{pdc50,dmax}.pickle` | the first script | **`protac_goal_directed`'s reward** |
| `surrogate_protac_optimization/pooled/{pdc50,dmax}_poi_grouped.pickle` | the first script | nothing: the unseen-target error estimate, read from its log |
| `surrogate_protac_optimization/<target>/{pdc50,dmax}.pickle` for SMARCA2, AR, KRAS, BCL2L1, PARP1 | the first script | nothing: per-target diagnostics, read from their logs and `PERFORMANCE.md` |
| `surrogate_protac_evaluation/<target>_pdc50.pickle` | the second script | `protac_goal_directed` and `protac_selectivity` as `evaluation_oracle` |
| `surrogate_mg_optimization/gspt1_selectivity.pickle` | the third script | **`mg_goal_directed`'s reward, all three `rl_gspt1*` jobs** |
| `surrogate_mg_optimization/gspt1_selectivity_{scaffold_grouped,descriptors_only}.pickle` | the third script | nothing: the ablation and the grouped check, read from their logs |
| `surrogate_mg_optimization/{pooled/,}<target>_{pdc50,dmax}.pickle` | the third script | nothing: every arm of the glue potency fit fails, kept as a diagnostic |

The third command gates `mg_goal_directed`, the one campaign that runs today, even though that program needs no
PROTAC surrogate. The script rebuilds its label table from the committed corpora, so a clone can do it.

### Artifacts no script writes

- **`data/surrogates/surfactant_pcmc.pickle`** is supplied by the collaborator, not fitted here, which makes it
  the only program oracle this repository neither trains nor vendors. Until it arrives,
  `surfactant_goal_directed` refuses to start, which is the specified behavior.
- **`data/surrogates/protac_delta_pdc50_oracle.pickle`**, named by `protac_selectivity`'s three `rl_selectivity`
  jobs, is specified nowhere and written by nothing. That experiment does not run.
- **`surrogate_protac_optimization/smarca2/{evaluation,optimization}.pickle`** are superseded names from before
  the artifact paths were unified. No script writes them and no config loads them; both experiments were
  repointed at `pooled/pdc50.pickle` and `surrogate_protac_evaluation/smarca2_pdc50.pickle`. With
  `data/surrogates/QSAR_model_example.pickle`, a zero-byte placeholder nothing references, they are dead weight
  on whichever laptop still has them.

---

## Restarting a killed job

There is no way to extend a running job, so what a kill costs decides how much of a guess the walltime can
afford to be. Set `restart: true` in the job's config and resubmit; the job finds its own state.

| job_type | Killed at the walltime | What it resumes from |
|---|---|---|
| `preprocess` | **resumes** | the HDF5 files already written. It detects which of `valid.h5`, `test.h5`, `train.h5` are complete and continues from the first that is not, so a kill during `train.h5` does not redo the other two |
| `unconditional` | **resumes** | the last `model_restart_<epoch>.pth`, with the optimizer and the learning-rate schedule restored. A kill costs at most one epoch |
| `conditional` | **resumes** | the same path: it is the same training loop |
| `goal_directed` | **resumes** | the last RL checkpoint. A budget-capped run also keeps the oracle call log, so the budget already spent is not spent again |
| `generate` | **starts over** | nothing, by design: a generate job is minutes, and `molecules.smi`, `molecules.likelihood` and `molecules.valid` have to line up by line number, so a half-written sample is worse than no sample |

Give `generate` a generous walltime for that reason: over-requesting costs nothing, under-requesting costs the
whole sample.

Previous outputs are not overwritten in place. A rerun moves the old `results/` aside into a timestamped
`_previous_run_*` directory first, so a kill followed by a restart cannot leave one run's molecules beside
another run's metrics. The same mechanism is what the one-person-per-program convention protects against: two
people submitting the same job in a shared clone both write into the same `results/`, the second displacing the
first's, and nothing detects it.

## Walltime estimation

`-t` must be set explicitly on every job: Arrhenius defaults a job to 2 hours, which kills a real run part-way
through. There is no way to extend a running job, so guess high. There is also a ceiling: `submit.py` refuses to
render a script above `slurm.max_time`, so an over-cap job fails locally instead of being rejected by `sbatch`
after the preprocess job has run. That ceiling is **72 hours** on every partition — `sinfo -o "%P %l"` reports
`3-00:00:00` for `cpu`, `fat` and `gpu`, measured 2026-12-17 — which is what `slurm.max_time` already carries.

1. **Run a short job of the same type.** Set `epochs` to a number that finishes in a few minutes, keep every
   other setting identical to the real run, and submit it.
2. **Read the per-unit cost** from `logs/convergence.log`, which has one row per epoch, or from the
   `time elapsed` line at the end of the job. For `generate`, use the molecules-per-second figure it prints.
3. **Extrapolate linearly** in epochs or in molecules. Training cost per epoch is flat; generation cost per
   molecule is flat.
4. **Add the fixed costs:** preprocessing is paid once, not per epoch; each evaluation round at `sample_every`
   costs roughly one generation of `n_samples` molecules; the end-of-run evaluation costs one more.
5. **Multiply by 1.5 and round up to the hour.** A job killed at 99% has produced nothing but its last
   checkpoint.

`scripts/estimate-walltime.py` applies all five steps to every job and writes the number, the memory request and
the derivation into each `config.yaml`, which the SLURM template renders into `run.sbatch`:

```bash
SIF="apptainer exec -B $GI2_ROOT -B $GI2_DATA $GI2_SIF_CPU"
$SIF python scripts/estimate-walltime.py            # print the table
$SIF python scripts/estimate-walltime.py --write    # write it into each config
```

`--write` edits configs, so re-render afterwards — B3 again — or the walltime in `run.sbatch` is the one it
replaced.

Every number it prints comes from the measured per-unit costs below and in `manuscript/experiment-plan.md`, all
of them on CPU. A job whose dataset is not built yet cannot be sized, and the script says so per job instead of
printing a number derived from a molecule count nobody measured; re-run it after the datasets are built, then
again with measured anchors in place.

CPU numbers measured here, as a starting point. 400 drug-like molecules, `max_nodes` 70 (9,413 training
subgraphs), batch size 250, on a 10-core Apple M-series laptop:

| Job type | Measured | Per unit |
|---|---|---|
| `preprocess` | 17.8 s for 400 molecules | ~45 ms per molecule |
| `unconditional` | 50 s for 2 epochs | ~25 s per epoch over 9,413 subgraphs |
| `generate` | 11.3 / 26.2 / 47.2 s for 250 / 1,000 / 2,000 molecules | ~21 ms per molecule, plus ~6 s fixed |

These were measured after HDF5 compression was enabled, which is why preprocessing is slower than a bare write
would be. Generation was measured at four sample sizes because its fixed start-up cost is hidden by a single
data point: fit your own estimate as `fixed + n × per_molecule`, not by scaling one number.

Re-measure all three on the GPU before trusting them. Training is dense linear algebra and should gain the most,
generation is a sequential autoregressive loop with a Python-level decode and will gain much less, and
preprocessing is RDKit and numpy on the CPU and will not gain at all.

---

## Batch size tuning

Batch size is a hyperparameter, so changing it needs approval and not just a job that fits: it changes the
gradient estimate and therefore the training dynamics, and the values in use come from prior work. What follows
finds the largest value that *fits*, which is the input to that conversation.

Memory grows with batch size and `max_nodes` together: the model holds a
`batch × max_nodes × max_nodes × n_edge_features` edge tensor and an action probability vector linear in
`max_nodes`. Measured on CPU, same 400 molecules, one epoch, batch size 250:

| `max_nodes` | peak RSS, preprocess | peak RSS, train |
|---|---|---|
| 70 | 825 MB | 2,154 MB |
| 85 | 1,047 MB | 2,207 MB |
| 100 | 1,119 MB | 2,238 MB |
| 120 | 1,237 MB | 2,447 MB |

Those are CPU resident-set numbers and include the interpreter, the dataset block in memory and the model. They
establish the shape of the curve, not the GPU figure.

To find it in one sitting:

1. Grab an interactive GPU node: `interactive -A "$ARR_GPU" -p gpu --gpus=1 -t 01:00:00`. An interactive session
   is the right place for a sweep that leaves the GPU idle between runs, and Arrhenius terminates nothing for
   that.
2. Copy a development job directory and point it at the real dataset.
3. For `batch_size` in 250, 500, 1000, 2000, 4000: set it in the job's `config.yaml`, run
   `python submit.py <job dir>` with `epochs: 1`, and record `torch.cuda.max_memory_allocated()` and the wall
   clock for the epoch.
4. Stop at the first value that raises `CUDA out of memory` and take the one below it.
5. Apply a safety margin: use **half** the largest value that fit. Peak memory depends on the largest molecule
   in the batch, so a value that survives one epoch on a shuffled dataset can still fail on an unlucky batch.
6. Record the number, the `max_nodes` it was measured at, and the dataset. It does not transfer between datasets.

Then bring the number to a decision about whether to change the hyperparameter.

---

## Node and architecture, by job

Every allocation here is one of four shapes. For the first two, `submit.py` derives the partition, the account
suffix and the image from the job's `gpus` value, so they cannot disagree and there is nothing to type:

| What | Request | Image | Who emits it |
|---|---|---|---|
| `unconditional`, `conditional`, `goal_directed`, `generate` | `-A <project>-gpu -p gpu --gpus=1 -c 16` | aarch64 | `submit.py`, from `slurm.gpus` |
| `preprocess`, battery's `funnel`, every `smoke_*` and tutorial job — the 46 with `gpus: 0` | `-A <project>-cpu -p cpu -c 16`, no `--gpus` | x86-64 | `submit.py`, from `slurm.partition_cpu` |
| the downloads, the corpus builds, the kekulization pre-flight, the surrogate fits | `-A <project>-cpu -p cpu -c 16` | x86-64 | `download-data.sbatch`, `build-corpora.sbatch`, or your `interactive` line |
| the two image builds, the epoch measurement, the batch-size sweep | one of each, per partition | the one being built | your `interactive` line |

Three rules behind that table, each of which fails quietly:

- **The account must agree with the partition.** `<project>-gpu` reaches the GPU nodes, `<project>-cpu` the CPU
  and fat ones, and a mismatch is rejected at submission. `submit.py` appends the suffix, so the only way to get
  it wrong is to put a suffix in `$NAISS_PROJECT`, which `cluster-env.sh` refuses.
- **The partition decides the architecture.** `gpu` is aarch64, `cpu` and `fat` are x86-64, and the wrong image
  is an `exec format error` inside a job that has already queued and waited.
- **`cpu` is the default partition.** A GPU job naming no partition does not fail; it lands on CPU nodes with no
  GPU, where `device: cuda` raises inside an allocation. `submit.py` always emits `-p`.

`constraint` is null here, since Arrhenius documents no node features (`sinfo -o %f` lists any). Where a cluster
has them they describe GPU nodes, so `submit.py` emits `-C` only on a GPU job: a CPU job carrying one asks for a
node that cannot exist, and SLURM leaves it pending indefinitely instead of rejecting it.

## Allocations

GPU-hours, CPU core-hours and storage are three separate allocations and this project needs all three. The long
training jobs in section D are what absorbs a month's GPU-hours.

`cpus_per_task` is 16, not the 72 the Arrhenius GPU example shows. Over the 46 jobs that run on `cpu`, 72 cores
would bill 4,896 core-hours against 1,088, and nothing here can use 72: preprocessing is single-process RDKit
except for `warhead_scaffold`, which pools at most 8 interpreters. On the GPU side 16 is just under one GPU's
share of a 4-GPU, 72-core Grace node, so `--gpus=1` does not book the whole node's CPU.

**Two ways to be billed for a whole node without asking for one.** `salloc` and `interactive` allocate every GPU
on the node when no `--gpus` is given — it says so when it happens: "A number of GPUs not specified. Allocating 4
per node for a total of 4 GPUs" — and setting `--nodes`/`-N` at all allocates the full node. Every `interactive`
line in this document therefore names `--gpus=1` or `-n 1 -c 16`, and none names `-N`. A batch job is safe
either way, since `submit.py` always emits `--gpus` for a GPU job and never emits `-N`.

Arrhenius documents no idle-GPU policy, unlike Berzelius, where a job under 90 W of moving-average power is
terminated and the owner emailed. That removes the standing risk to the `generate` jobs, whose sequential decode
leaves the GPU mostly idle. An idle GPU is still charged for its whole wall time, which is why every
`interactive` block here ends in `exit`.

---

## Running on Berzelius instead

Berzelius is a different cluster in every respect that matters here, and this project has an allocation on it
too. Everything in Part 1 applies with the changes in this table, and nothing else in this document branches.

| | Arrhenius (this document) | Berzelius Ampere |
|---|---|---|
| login | `login.hpc.arrhenius.naiss.se` | `berzelius.nsc.liu.se` |
| GPU nodes | 4 × GH200, **aarch64** Grace, 72 cores | 8 × A100 40 GB (thin) or 80 GB (fat), **x86_64**, 16 cores per GPU |
| CPU nodes | `cpu` and `fat`, x86-64 AMD Turin, 128 cores | `berzelius-cpu` |
| architectures | **two** — one image per partition | one: x86_64 everywhere, one image |
| account | `<project>-gpu` / `<project>-cpu`, suffix per partition | one account for both partitions, no suffix |
| storage | `/nobackup/proj/disk/<project>`, home 30 GiB | `/proj/<dir>/users/$USER`, home 20 GB, and the account and the directory are different strings |
| GPU partition named? | **yes, `-p gpu`** — `cpu` is the default | no: the default partition is the GPU one |
| node constraint | none documented | `-C thin` or `-C fat`, and `fat` costs double |
| wall-time cap | 72 hours, from `sinfo`, on all three partitions | 72 hours |
| idle-GPU policy | none documented | **jobs under 90 W moving-average power, or holding no GPU on a DGX, are terminated** and the owner emailed. Exempt: the first hour, `interactive` under eight hours, any reservation, the CPU partition, whitelisted projects. `jobgraph <jobid>` shows a job's duty cycle |

A Berzelius `slurm:` block is this document's with `partition_gpu: null`, `partition_cpu: berzelius-cpu`,
`constraint: thin`, `cpus_per_task: 16`, `max_time: "72:00:00"`, and one container rather than two — set
`container` to the image and leave `container_gpu` and `container_cpu` null, since `container` wins over both.
The account there is the whole string: set `$NAISS_PROJECT` to the Berzelius account including any suffix it
already has, and `submit.py` appends nothing, because it only appends to a string that does not already end in
`-gpu` or `-cpu`.

Three things to get right there. **Build the image on Berzelius**, in a Berzelius interactive job: it is x86_64,
so the Arrhenius CPU image is the closer of the two, but nothing checks that and a build is an hour. **The
allocations are separate** — GPU-hours on one say nothing about the other, and `projinfo` on each cluster reports
its own. And **`berzelius-cpu` is mandatory there**, where `-p cpu` here is merely explicit: a `gpus: 0` job left
on Berzelius' default partition is terminated by the policy in the last row.

Berzelius Hopper is a third cluster, not a partition of Berzelius Ampere: its own login host
(`berzelius-hopper.nsc.liu.se`), its own allocation, 8 × H200 at 141 GB, 14 cores per GPU, no node constraint,
and `berzelius-hopper-cpu` as its CPU partition. Everything in the Berzelius column applies with those five
substitutions.

---

## Cluster assumptions

The settings a cluster run depends on and the laptop never exercises. Everything in this section was reasoned
from the code and the NAISS documentation; none of it has been run on the cluster.

### Thread counts come from `slurm.cpus_per_task`

`config/slurm.sh.template` exports `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` from
`slurm.cpus_per_task`, which defaults to 16: just under one GPU's share of a 4-GPU, 72-core Grace node, and a
sane number on a 128-core Turin one. Left unset, the OpenMP runtimes behind torch, numpy and RDKit size their
pools from the node's full core count, 72 on a Grace node and 128 on a Turin one, ignoring the cpuset the job was
allocated. That oversubscription is both antisocial on a shared node and slower than the correct count. PyTorch
takes its intra-op thread count from `OMP_NUM_THREADS`, so no code change is involved.

To use a different number, change `slurm.cpus_per_task`; do not export the variables by hand, or two places
disagree. For a job whose bottleneck is single-threaded graph construction, a smaller number may be faster.
Measure before changing it.

### An absent accelerator is fatal under SLURM

`device: cuda` with no CUDA available falls back to CPU when you run interactively, so a laptop runs any job
directory unchanged. Inside a SLURM allocation it raises, which on Arrhenius also catches a training job that
landed on the default `cpu` partition because its `-p gpu` was lost somewhere. The failure it guards is silent:
a CPU-only torch wheel reports `torch.cuda.is_available() == False` with no error of its own, and the old
behavior spent the full walltime on CPU and wrote metrics that looked right. The check keys off `SLURM_JOB_ID`.

To run on CPU inside an allocation deliberately, set `device: cpu` in the job config. That is the only way, and
it is explicit on purpose.

### `n_workers` must be 0

The HDF5 dataset keeps an open file handle. It cannot be pickled for a spawned worker, and it is not fork-safe
for a forked one, where it corrupts the loaded graphs instead of failing. macOS uses spawn, so the laptop has
only seen the loud half of that; Linux uses fork, which is the silent half. Any `n_workers` above 0 is refused
with a message. Control loading cost with `block_size`.

### `run.sbatch` is machine-specific

Rendering writes the absolute repo root of the machine that rendered it, and either that machine's interpreter or
the `apptainer exec` line for its `slurm.container`. A `run.sbatch` committed from somewhere else points at that
machine's paths and at an image that is not there. It is gitignored; if `git status` still shows one, it is
tracked from before and needs `git rm --cached`.

### Known broken on the cluster

- **`cleanup.py` ignores `data_root`.** It looks in `data/datasets` and `experiments` relative to the working
  directory, so with a `data_root` under `/nobackup` it finds nothing, deletes nothing, and reports success.
  Clean the project filesystem by hand until this is fixed.
- **`src/oracles/_vina.py` sizes its process pool from `os.cpu_count()`**, which reports 256 on these nodes
  against the 72 the job was given, and forks a parent that may already hold a CUDA context. Do not use the
  docking oracle on the cluster until that changes.

### The lock

`uv.lock` is committed, and `uv sync --frozen` on the cluster installs exactly what it names. `--frozen` does
not check the lock against `pyproject.toml`, so a lock that has drifted installs the old answer silently: run
`uv lock` after any `pyproject.toml` edit, and rebuild the image, which carries a copy of both.

Every dependency is now inside the lock. One was outside it until 2026-12-15: an aarch64 CUDA torch wheel,
installed over the locked version, because declaring that index in the lock would have forced it on the laptop
too. On x86_64 the PyPI wheel is already a CUDA build, so `uv sync --frozen` installs exactly the lock. On the
aarch64 GPU partition the image's own assertion decides, and the fix if it ever fires belongs in
`container/graphinvent.def` and not in the lock. `pyproject.toml` pins `torch>=2.11`.

---

# Maintainer actions

Two things no agent in this repository does: it runs no `git` command, and it cannot reach some hosts.

**Untrack the tutorial sbatch files committed with laptop-absolute paths.**

```bash
git rm --cached experiments/tutorial_*/jobs/*/run.sbatch
```

They are gitignored now, so this removes them from the index without deleting them from disk. Until it is run, a
fresh clone on the cluster gets six sbatch scripts pointing at a MacBook.

**Place the ACS Nano main PDF** at `manuscript/refs/acsnano-6c06255-main.pdf`. The Supporting Information is
already on disk at `manuscript/nn6c06255_si_001.pdf`; the main text is obtainable at
`research.chalmers.se/publication/553200`. Battery numbers that depend on the main text are marked unverified
until it is there.

---

# Part 2: data and surrogates, in detail

Every walltime and memory figure comes from `scripts/estimate-walltime.py`, and the derivation is in each job's
`config.yaml` and carried into its `run.sbatch`. Twenty-one jobs could not be sized at all, their dataset not
being built yet. [Walltime estimation](#walltime-estimation) is the procedure.

**No ordering is expressed as a SLURM dependency.** There is no `--dependency=afterok` in any rendered
`run.sbatch`, so nothing stops a job being submitted before the job that writes its input finishes. One failure
mode is recoverable, a `generate` job without its checkpoint, and one is not: two concurrent `preprocess` jobs
write the same HDF5 from two processes. The checklist order is what prevents that. Adding `--after` to
`submit.py` is an interface change and not a fix, and is on the decision list in `CLAUDE.md` § Status. On the
command line, `sbatch --dependency=afterok:<jobid>` works on any of the standalone scripts in `scripts/`, which
is how section A chains the image build to the corpus build.

## Step 2.1: re-render every sbatch

```bash
apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/render-sbatch.py --all
```

Seconds of wall clock. Depends on Step 4, because the account must be set, and on A3, because the x86-64 image
is the only Python on a login node that has numpy in it.

**Check:** `grep -c /nobackup experiments/protac_goal_directed/jobs/rl_smarca2/run.sbatch` returns a non-zero
count, and no sbatch file contains `/Users/`. The versions committed to the repository were rendered on a MacBook
and point at it, which is why this step exists and why it comes before any submission.

**If it fails:** `slurm.account is unset` means Step 1 did not take. No `experiment.yaml` sets an account any
more; the value comes from `config/defaults.yaml` or from a per-experiment override you add yourself.

## Step 2.2: notes on the corpora

The commands are in the checklist, as [B1](#b1-the-downloads) and [B2](#b2-the-corpus-builds) or as the two jobs.
Three things that do not appear there:

**The deduplication works; flattening is what makes it look otherwise.** The build deduplicates on isomeric
canonical SMILES, and on that basis the real degrader table has zero duplicates, which looks implausible for
patent-sourced data. Fed three spellings of ethanol it returns one molecule, so it has not failed. But
`use_chirality` is false, so the model trains on flat graphs, and flattening collapses 1,578 PROTACs and 295
glues; the training-set size is the flattened one. Tautomers are normalized by neither path, which is a separate
and unaddressed gap.

**Still not wired into `download_data.py`**, and therefore blockers for the experiments that need them:
PubChem-120K, KBS-409 and the F/P-holdout.

**PROTAC-DB is unreachable from the development machine** over both https and http: both time out at the
connection level with zero bytes received, so this is not a `http://` mistake. Try it from the cluster, which
sits on a different network.

## Step 2.3: fit the PROTAC surrogates

These are not `submit.py` jobs. A surrogate experiment is a fit script, not a job directory, so it has no
`config.yaml` and `submit.py` rejects it. Run it directly, on the login node or in an interactive allocation, and
through the image, since the script's own `python` lines need the environment:

```bash
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
    bash experiments/surrogate_protac_optimization/fit.sh
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
    bash experiments/surrogate_protac_evaluation/fit.sh
```

The glue surrogates have their own script and it fits nothing: the largest glue target carries thirty labeled
compounds against a floor of about a hundred. Run it to reproduce the counts, then read
`experiments/surrogate_mg_optimization/instructions.md` before deciding what `mg_goal_directed` optimizes:

```bash
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
    bash experiments/surrogate_mg_optimization/fit.sh
```

Under an hour, most of it reading the held-out scatter. Depends on B2.

**Check:** the held-out R², Spearman and RMSE against a mean-prediction baseline, printed by
`scripts/train-surrogate.py` and saved beside the pickle.

**If R² does not beat the mean baseline:** `protac_goal_directed` does not run, and that is the finding rather
than a setback. Publish the scatter and the baseline either way. SMARCA2 has 241 numeric DC50 rows over 186
compounds, which is marginal under a warhead-scaffold split, so expect an R² near zero and decide in advance that
you will report it.

*`scripts/train-surrogate.py` works and has been run on the parsed labels; it has not been run on the cluster.*
---

# Programs

Six sections, one per owner. Each gives the submit order, the gate that stops it, and where its reported number
comes from. The claim, the failure modes and the per-job detail are in each experiment's `instructions.md`;
`PROGRAM.md` is the index across all of them.

Everything here depends on sections A to D, which are shared: the images, the corpora, the surrogates and the
three priors are built once for the project. Start from `gi2` and a clean `check-experiments.py`.

Each section submits a rendered `run.sbatch` and nothing else, so B3 has to have run; see
[Submitting a job](#submitting-a-job) for what to re-render after editing a config. Nothing orders the jobs, so
each line waits for the one above it to land.

Three conventions hold across every program. One person submits a given experiment, since a second run of the
same job displaces the first's results. Every reported number comes from a `generate` job over three seeds, never
from a training job. And every optimization campaign reports the virtual screening baseline beside it —
`scripts/screen-library.py <rl_job> --library <name>`, run through the image and needing no allocation — because
a generative method that does not beat a random draw at matched budget has demonstrated nothing.

---

## Benchmarks: GraphINVENT2 vs REINVENT4 vs Saturn — Télio, Kevin

`benchmark_sample_efficiency`, thirty jobs: five PMO tasks at three seeds, each with an `rl_*` campaign and a
`generate_best_agent_*` sampler. It resumes from `prior_small/jobs/prior_zinc`, not from a prior of its own.

```bash
sbatch experiments/benchmark_sample_efficiency/jobs/rl_<task>_seed<n>/run.sbatch
```

**Blocked on three things, in order.** The three classifier pickles are downloaded but not verified —
`install.sh` defers that inside a container, and nothing here may be reported until it passes, because a 2019
pickle that unpickles wrong returns plausible probabilities. `oracles.guacamol_bridge` does not exist, so
`sitagliptin_mpo` and `deco_hop` fail at construction. And the ExCAPE-DB subsets are absent, so
`top100_outside_domain_rate` is a categorized null for all five tasks.

The external arms are quoted, not run, where a published number exists. REINVENT4 has no PMO entry, so
`reinvent4_benchmark` has to be run; Saturn's published figures are at a 1,000-call budget, so quote them against
`auc_top10_at_1k` and never against `auc_top10`. Neither `experiments/reinvent4_benchmark` nor
`experiments/saturn_benchmark` exists yet, and both need `evaluate_external_sample`, which is unimplemented. Six
fairness conditions must hold before either comparison is evidence; each `submit_*.py` asserts them against the
mirrored job's `results/config.resolved.yaml`.

Reported from: `auc_top10` and `auc_top10_at_1k` per task, over three seeds.

---

## Surfactant design — Richard

`surfactant_transfer` and `surfactant_goal_directed`, built as configuration. Both are blocked on two inputs that
have not arrived: the in-house corpus (`data/datasets/surfactant/surfactant.smi`) and the pCMC model
(`data/surrogates/surfactant_pcmc.pickle`).

```bash
sbatch experiments/surfactant_transfer/jobs/preprocess_surfactant/run.sbatch
sbatch experiments/surfactant_transfer/jobs/scratch_control/run.sbatch
sbatch experiments/surfactant_transfer/jobs/transfer_arm/run.sbatch   # needs prior_small
```

**THE CORPUS HAS ARRIVED AND D1 IS NOT BLOCKED.** Built 2026-12-18 from the SurfPro / SurfPro2 curation into
`data/datasets/surfactant/`: **1,510 molecules**, 1,469 of them carrying pCMC. Its derived vocabulary is a
strict subset of what `prior_small` already derives — elements `C Cl F N O P S` against `Br C Cl F I N O P S`,
charges `[-1, 0, 1]` against `[-1, 0, 1]`, implicit-H `[0, 1, 2, 3]` against the same — so **scanning it
widens nothing** and the small prior can be built as soon as its preprocess job runs.

This paragraph previously said the corpus was the only one carrying −1 and +1 formal charges, which is false:
ZINC250k carries both, 26,264 atoms at −1 and 76,813 at +1.

```bash
python scripts/surfactant-create-dataset.py \
    --input data/raw/surfactants/curated.csv \
    --smiles-column SMILES_raw --pcmc-column pCMC \
    --output data/datasets/surfactant
```

**Feed it `SMILES_raw`, the salt form, not the pre-stripped `SMILES` column.** Both give the same 1,510
molecules, and the salt form is what exercises this builder's counterion list, so an unrecognized partner is
reported rather than accepted on trust. That check earned its place on the first run: it refused 17 records,
and the ions behind them were bicarbonate, tetrafluoroborate and — for twelve esterquats — methosulfate, all
ordinary spectator ions the list simply did not name. With those three added it refuses **none**, and our
independent stripping reproduces the upstream curation exactly. A genuine two-amphiphile mixture would still
fail, which is the point.

**What the corpus costs is the cap:** 27 molecules, 1.8%, exceed `prior_small`'s `max_n_nodes` of 75, against
a median of 33 and a maximum of 319. Those are dropped at splitting time and counted in `preprocessing.yaml`.
See D1.

When the model arrives, check three things before using it as a reward: its `type`, its fingerprint parameters
(nothing in a pickle records them, so a mismatch shows up as uniformly poor predictions and not as an error), and
whether it beats a mean-prediction baseline on held-out data. The campaign refuses to start until `transform`
bounds are set, which is specified behavior: pCMC is unbounded and its bounds come from its own label range.

Reported from: `generate_*` over three seeds, with the `surfactant` triage stack — whose `amphiphilicity` stage
raises `MissingStage` until someone declares what it means.

---

## Molecular glue design — Yaochen, Lukáš

`mg_transfer`, `mg_conditional`, `mg_goal_directed`. The cheapest program — drug-like molecules at `max_n_nodes`
75 — and the one with the cleanest measured domain shift, which makes it the best demonstration of the transfer
claim.

```bash
sbatch experiments/mg_transfer/jobs/preprocess_glue/run.sbatch
sbatch experiments/mg_transfer/jobs/scratch_control/run.sbatch
sbatch experiments/mg_transfer/jobs/transfer_arm/run.sbatch    # needs prior_small
sbatch experiments/mg_transfer/jobs/generate_transfer/run.sbatch
sbatch experiments/mg_conditional/jobs/train/run.sbatch
sbatch experiments/mg_goal_directed/jobs/rl_gspt1/run.sbatch   # and _seed2, _seed3
```

`rl_gspt1` needs its reward fitted first: `gspt1_selectivity.pickle` is not in a clone. That is step C4.

**Read `experiments/surrogate_mg_optimization/PERFORMANCE.md` before quoting `success_rate`.** The label is an
annotation, not a measurement: 1 when GSPT1 is the only protein TPDdb reports for a molecule. The operating point
is per publication, not per molecule — 499 molecules called at threshold 0.70 are 17 observations, and one patent
is 48% of them — and `success_threshold: 0.7` is a stated choice, since no threshold reaches 90% per-group
precision.

The predictable reward hack is drift to big polar molecules, because the nine descriptors alone reach ROC-AUC
0.909: the GSPT1-selective molecules are systematically larger and more polar. `property_window` is set on the
positive class's own range so that this is measured and not discovered.

VAV1 is the conditional panel's positive control, not a conditional result: 204 molecules, below the 300 floor,
kept deliberately because it shares none of its 102 Murcko scaffolds with the other two classes. Its per-class
numbers are read against that denominator. GSPT1 against CK1-alpha is the hard contrast.

Reported from: `mg_transfer/jobs/generate_transfer` and `generate_scratch` for the transfer claim;
`mg_goal_directed`'s `generate_best_agent_*` for the campaign.

---

## PROTAC design — Stefano

`protac_prior`, `protac_transfer`, `protac_conditional`, `protac_goal_directed`, `protac_selectivity`. The
largest program.

```bash
sbatch experiments/protac_transfer/jobs/preprocess_combined/run.sbatch   # the long pole
sbatch experiments/protac_transfer/jobs/scratch_control/run.sbatch       # needs no prior
sbatch experiments/protac_transfer/jobs/transfer_arm/run.sbatch          # needs protac_prior
sbatch experiments/protac_transfer/jobs/generate_transfer/run.sbatch
sbatch experiments/protac_conditional/jobs/train/run.sbatch
sbatch experiments/protac_goal_directed/jobs/rl_smarca2/run.sbatch       # and the other targets
```

**`preprocess_combined` is measured in days and should be submitted first.** `split_type: warhead_scaffold`
decomposes all ~1.32M molecules with PROTAC-Splitter to group them by warhead scaffold — decomposition is not only
a metric — and the on-disk cache at `tools/splitter-cache/` is not in a clone, so it starts cold.

**Gate before any goal-directed submission:**

```bash
grep -n "composite" src/graphinvent/ScoringFunction.py     # must find the composite score logged
grep -n "n_generated_raw" src/metrics/_core.py             # must find the truncation field
ls src/graphinvent/_metrics.py                             # must NOT exist
```

All three must pass, or the budget curve integrates one component instead of the composite reward and validity
can exceed 1.0. Training and conditional jobs are unaffected.

**Read the within-target R², not the pooled one.** The pooled warhead-scaffold-grouped R² of +0.454 is mostly
between-target variance and is worth nothing when the POI is fixed, which it is in every campaign: SMARCA2 is
+0.390, KRAS +0.160, AR +0.031 over its 187 compounds. PARP1's twelve compounds are an exploratory arm, not an
estimate.

`protac_selectivity` does not run. Its three `rl_selectivity` jobs name
`data/surrogates/protac_delta_pdc50_oracle.pickle`, which no script writes and which is specified nowhere.

Two things to say when reporting components. The splitter switch to `xgboost` cost about 4% of decomposition
coverage, so report both models as a band and restrict headline claims to the agreeing subset. And
`QUALITY_RETROTAC_MIN = 0.30` is uncalibrated against the published ensemble, so no bifunctional
`quality_filtered_top10_mean` or triage rate is reportable until it is re-measured.

Reported from: `generate_transfer` and `generate_scratch` for the transfer claim; `generate_*` per campaign for
the optimization results.

---

## Electrolyte design — Rocío

`battery_transfer`, `battery_conditional`, `battery_goal_directed`. The corpora are built: Batt-SLM at 115,714
molecules and `battp30k_dipole.smi` at 29,519 with its dipole labels.

```bash
sbatch experiments/battery_transfer/jobs/preprocess_battslm/run.sbatch
sbatch experiments/battery_transfer/jobs/scratch_control/run.sbatch
sbatch experiments/battery_transfer/jobs/transfer_arm/run.sbatch   # needs prior_small
sbatch experiments/battery_conditional/jobs/preprocess_conditional/run.sbatch
sbatch experiments/battery_conditional/jobs/train/run.sbatch
```

**`scratch_control` is the published procedure**, since the source work trains directly on Batt-SLM with no
transfer stage, so the funnel is reported from that arm and the transfer comparison separately.

`battery_goal_directed` does not run: `score_components: ["battery_s7"]` with no `oracles:` block, and the six S7
terms are unimplemented. It raises at startup by design.

**Two kill points, both before the oracle scores anything.** First validate the chain over KBS-409: the weakly
solvating electrolytes (MEK, 2Me-DOL, DIGDBE, HME, MTBE, OTA) must come out below permittivity 10 and CPI 0.5
while the conventional ones (DMA, DMF, DEF, MPC, EPC, EB, GBL, MF, EF) do not, and if that separation does not
reproduce, nothing in the program runs. Then time it: three ETKDGv3 conformers per molecule, MMFF94-optimized,
means 200 steps at batch 256 is 51,200 scorings, so a second per molecule is 14 hours of oracle alone.

Two of the four triage stages are not computable here: `dielectric_constant` needs LF-MLR-DC-200's coefficients,
published only as a raster figure, and `chelation_propensity` needs four conformer-averaged features. Both raise
`MissingStage`, so every battery `_filtered` metric is a categorized null and not another stack's number.

Reported from: `battery_goal_directed/jobs/funnel*` at 60,000 molecules per seed, not 10,000 — the published
attrition is near 0.02%, so the uniform sample size would yield about two molecules.

---

## Coordination cage design — Rocío

`cage_prior` and `cage_transfer`. The widest boundary in the project: a prior that maxes at 38 heavy atoms onto
cages whose median is 180, a 7.8× step.

```bash
sbatch experiments/cage_prior/jobs/preprocess_zinc/run.sbatch
sbatch experiments/cage_prior/jobs/prior_zinc/run.sbatch
sbatch experiments/cage_transfer/jobs/preprocess_cages/run.sbatch
```

**`cage_prior/jobs/preprocess_zinc`'s `extra_dataset` is load-bearing**: it scans `cage_organic` for the metal
atom types and dative bonds ZINC250k does not have. Without that scan the prior has no metals in its vocabulary
and its checkpoint cannot load into the cage model at all.

The second stage is unreachable. `cage_moc`, the metal-organic corpus, does not exist, and
`scripts/cod-fetch-cages.py` plus `cage-create-dataset.py --source moc` have never been validated end to end
against a known structure — `cage_transfer/instructions.md` makes that a gate on the whole metal-organic half.
`cage_goal_directed` has no directory and no objective.

Expect the from-scratch control to fail outright, and report that as the result. What the prior can reasonably
supply is an atom vocabulary, valence rules and general construction, and nothing about cage size.

Two things that bite only here. The cage corpus parses orders of magnitude more slowly than any other, so the
kekulization pre-flight and the preprocess job both take far longer than their drug-like equivalents. And a
`molecules.smi` from a cage run is readable by this repository and RDKit and nothing else, since `MolToSmiles`
writes dative bonds in RDKit's `->` dialect.

Reported from: `cage_prior/jobs/generate_prior` for the prior's heavy-atom distribution against the cage
corpus's — the number to read first, and not in the core table — and `cage_transfer`'s generate jobs for the
transfer claim.

---

# Aggregation and the report

Three seeds per reported number, **seeds 1, 2 and 3 rather than 0, 1 and 2**. `main.py` guards seeding on
`seed > 0`, so seed 0 is never applied: two seed-0 generate runs produced different molecules. Until that is
fixed, seed 0 is not a seed.

Each seed is a committed job directory, not something to copy by hand: `<job>_seed2` and `<job>_seed3` exist
throughout the tree.

```bash
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
    python scripts/aggregate-seeds.py experiments/<name>
```

It groups every `jobs/*/results/metrics.json` under the experiment by job name with the `_seed<N>` suffix
stripped, and writes `results/aggregate.json` and a matching `report.html` carrying each metric's mean, standard
deviation, per-seed values and seed list. A metric that is null in one seed is reported with the seeds that
produced a value and a count of those that did not, because a mean over two of three seeds is a different
quantity from a mean over three.
