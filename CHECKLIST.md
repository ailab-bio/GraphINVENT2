# CHECKLIST.md

What to run on Arrhenius, in dependency order, with the command and the check that says it worked.
`RUN.md` explains why each step exists and what to do when one fails; this file is only the sequence.
Where the two disagree, `RUN.md` is right.

Status is as of **2026-12-18**: `[x]` done, `[~]` submitted and waiting, `[ ]` not started.

Two cluster facts settled on that date, both of which this sequence depends on. `sinfo -o "%P %l"` reports
`3-00:00:00` on `cpu`, `fat` and `gpu`, so **72 hours is the real wall-time ceiling** and `slurm.max_time`
already carries it. And `apptainer exec "$GI2_SIF_CPU" which sbatch` prints nothing, so **no SLURM client is
bound into the images**: every job below is a render inside the image followed by an `sbatch` outside it, and
`submit.py --slurm` is not available here.

---

## Resume here (2026-12-21) — the long pole is DONE

`preprocess_combined` **completed in 32 h 5 m** (within the 72 h wall), writing `train.h5` at 5.6 GB,
`valid.h5` at 737 MB and `test.h5` at 1.02 GB, with a 419 MB splitter cache beside it. Two of the three
prior preprocess jobs completed. The surrogates, the GPU tutorial job and the config check all passed.

| job | outcome |
|---|---|
| `preprocess_combined` | **COMPLETED**, 1-08:05:03 |
| `prior_small/preprocess_zinc` | COMPLETED, 37 m |
| `protac_prior/preprocess_zinc` | COMPLETED, 1 h 22 m |
| `cage_prior/preprocess_zinc` | **OUT_OF_MEMORY** after 12 m — see below |
| `tutorial_unconditional/debug` | COMPLETED — checklist step 9 is done |
| `fit-surrogates` | COMPLETED, 10 m 32 s |
| `preflight` | TIMEOUT at its wall inside `cage_organic`, as expected |

```bash
cd "$GI2_ROOT" && gi2

# 0. GATE. Ten seconds, and it is what stops a 72-hour job being wasted: confirm
#    the two usable split sets were built AFTER use_chirality went true.
grep -E "use_chirality|^chirality" \
    data/datasets/zinc250k_n75/split_scaffold/preprocessing.yaml \
    data/datasets/zinc250k_n150/split_scaffold/preprocessing.yaml \
    data/datasets/tpddb_protac_combined/split_warhead_scaffold/preprocessing.yaml

# 1. THE 72-HOUR PRIOR. Glue, battery, surfactant and the benchmark all wait on
#    this one checkpoint. Highest value of anything left.
sbatch experiments/prior_small/jobs/prior_zinc/run.sbatch

# 2. The PROTAC prior, 48 h.
sbatch experiments/protac_prior/jobs/prior_zinc/run.sbatch

# 3. The from-scratch control, 47 h. It needs NO prior -- only the combined
#    corpus, which is now preprocessed -- so it runs in parallel with 2 rather
#    than after it, and it is what makes transfer_arm a result rather than a
#    number.
sbatch experiments/protac_transfer/jobs/scratch_control/run.sbatch

# 4. Read what the finished jobs said.
tail -40 logs/preflight-<jobid>.out          # config check + kekulization, before its wall
tail -25 logs/surrogates-<jobid>.out         # the C3 kill point
```

**Check `projinfo` before submitting all three.** Those are 72 + 48 + 47 = **167 GPU-hours** against a
monthly allocation granted separately from the CPU one. If it is tight, step 1 goes first and alone.

### While the GPU jobs pend — six CPU preprocess jobs (E2)

The `gpu` partition queues for hours and the `cpu` one admits in seconds, so this is where the idle
allocation goes. All six are `gpus: 0`, all six have their corpus on disk, and every one of them unblocks a
transfer or conditional arm:

```bash
sbatch experiments/mg_transfer/jobs/preprocess_glue/run.sbatch                      # 1 h
sbatch experiments/protac_conditional/jobs/preprocess_conditional/run.sbatch        # 1 h
sbatch experiments/mg_conditional/jobs/preprocess_conditional/run.sbatch            # 1 h
sbatch experiments/battery_conditional/jobs/preprocess_conditional/run.sbatch       # 2 h
sbatch experiments/surfactant_transfer/jobs/preprocess_surfactant/run.sbatch        # 2 h
sbatch experiments/battery_transfer/jobs/preprocess_battslm/run.sbatch              # 4 h
```

`surfactant_transfer/preprocess_surfactant` is newly possible at all — that corpus arrived on 2026-12-18.

**`cage_transfer/jobs/preprocess_cages` is deliberately NOT in that list.** Two reasons: `cage_prior`'s
preprocess just died of OOM at the same 440 cap, and `cage_organic` is the corpus whose parse has beaten
every wall it has been given. There is a third worth checking before it is ever run — the corpus on disk is
`cage_organic.smi`, a SMILES file, while `CLAUDE.md` requires the cage corpora to be connection tables
because a dative bond has no standard SMILES syntax. Resolve that before spending a node on it.

### Then, once step 1 finishes

`prior_small`'s checkpoint unblocks the glue, battery and surfactant transfer arms, and
`benchmark_sample_efficiency` shares it. Once step 2 finishes, `protac_transfer/jobs/transfer_arm` can run
against the control from step 3.

### The large prior — the one gap in the three

**Two of the three ZINC250k priors are in the works and the large one is not.** `prior_small` (cap 75) and
`protac_prior` (cap 150) both preprocessed cleanly and their training jobs are queued. `cage_prior` (cap 440)
died in preprocessing, so it has nothing to train from.

**Diagnosed and fixed 2026-12-21.** `batch_size` on a preprocess job is how many MOLECULES are expanded at
once, and each becomes one dense subgraph per construction step — 49.2 of them on average for ZINC250k:

| cap | dense per 1000-molecule block | what happened |
|---|---|---|
| 75 | 5.6 GB | COMPLETED, 37 m |
| 150 | 13.2 GB | COMPLETED, 1 h 22 m |
| **440** | **62.1 GB** | **OUT_OF_MEMORY** after 12 m |

`batch_size` is now **100** on both cap-440 preprocess jobs, bringing this one to 6.2 GB — the same
footprint as the cap-75 job that worked. Resubmit it, and the third prior follows:

```bash
apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" \
    python scripts/render-sbatch.py experiments/cage_prior/jobs/preprocess_zinc
grep -n "batch_size" experiments/cage_prior/jobs/preprocess_zinc/config.yaml   # 100
sbatch experiments/cage_prior/jobs/preprocess_zinc/run.sbatch

# then, when it reports COMPLETED and split_scaffold/ holds three .h5 files:
sbatch experiments/cage_prior/jobs/prior_zinc/run.sbatch
```

**The real fix is a derivation, not a number.** `block_size` already learned this for the loader — it sizes
its block from the row size against a byte budget — and preprocessing's own blocking is still a flat count at
every cap. Until that changes, **any preprocess job above cap 150 needs `batch_size` set by hand**, and there
is nothing in the code to remind the next person.

### The cage CORPUS, which is a separate problem from the cage prior

Fixing the OOM unblocks `cage_prior`, whose corpus is ZINC250k — the cap is set for the corpus it will later
be fine-tuned onto, not for what it trains on. **`cage_transfer` is still blocked, and not on memory.**

`cage_transfer/jobs/preprocess_cages` has `batch_size: 100` now too, but 100 is an upper bound carried over
rather than a measured value: its corpus is 180-heavy-atom cages, not 23-atom ZINC molecules, so each
molecule expands to several times as many subgraphs. Measure before trusting it.

Two things to settle before that job is ever submitted. `cage_organic`'s parse has beaten every wall it has
been given — 6,018 stereochemistry-bearing structures, unfinished after 35 minutes on a laptop and after
two hours on a node. And the corpus on disk is `cage_organic.smi`, a SMILES file, while `CLAUDE.md` requires
the cage corpora to be connection tables, because a dative bond has no standard SMILES syntax and
`MolToSmiles` on a metal complex drops the coordination without failing. A `.smi` cage corpus may therefore
be the wrong artifact entirely, whatever its size.

---

---

**Before any command below**, in every new shell:

```bash
cd "$GI2_ROOT" && gi2          # gi2 = source scripts/cluster-env.sh
```

It must print `cluster-env: ready`. Two rules follow from it and apply throughout: `python` means inside
the image, and a job is submitted in two steps — render inside the image, `sbatch` outside it.

---

## Setup

### `[x]` 1. Accounts and paths in `~/.bashrc`

```bash
echo "$ARR_GPU $ARR_CPU $GI2_ROOT"
```

**Check:** two accounts ending `-gpu` and `-cpu`, and a path under `/nobackup`. — `RUN.md` Step 1

### `[x]` 2. Clone on project storage

**Check:** `gi2` prints `cluster-env: ready`. — `RUN.md` Step 2

### `[x]` 3. Both Apptainer images

Built 2026-12-16 (x86-64) and 2026-12-17 (aarch64), ~19 GiB each. **Do not rebuild them** — they carry
nothing per-person and everyone on the project uses the same two files.

```bash
ls -lh "$GI2_SIF_GPU" "$GI2_SIF_CPU"
apptainer exec "$GI2_SIF_CPU" python -c "
import platform, torch; print(platform.machine(), torch.__version__, torch.version.cuda)"
```

**Check:** both files exist; the second prints `x86_64` and a `+cu130` torch, not `None`.
The aarch64 image cannot be checked this way — a login node is x86-64 — which is what step 4 is for.
— `RUN.md` Step 3

### `[x]` 4. The self-test — tests the GPU half

```bash
mkdir -p logs
GRAPHINVENT_SIF="$GI2_SIF_GPU" sbatch -A "$ARR_GPU" scripts/cluster_selftest.sbatch
squeue -u "$USER"
```

**Check:** `logs/selftest-<jobid>.out` ends with `PASS: all 7 checks passed.` Under 10 minutes once it
starts, but the `gpu` partition pended for hours before it did. Nothing on the CPU side waits on this.
— `RUN.md` Step 5

Passed all seven on 2026-12-18: Python 3.13.18 on aarch64, torch 2.14.1+cu130 and CUDA 13.0 on a
GH200 at capability 9.0, rdkit 2026.09.1, h5py 3.16.0 writing to project storage, xgboost 3.4.1 in
its subprocess, a GGNN forward and backward on the device, and `dev_zinc` preprocessed and trained
end to end in 146 s. **What this does not cover:** whether RetroTAC and PROTAC-Splitter import under
aarch64. Both import under x86-64, and check 5 exercises this project's own xgboost rather than the
splitter's interpreter, so that question is still open and is answered only on a GPU node. It blocks
no job before the first `generate`.

---

## Data

### `[x]` 5. Download the raw sources

```bash
sbatch -A "$ARR_CPU" scripts/download-data.sbatch          # or, on a login node:
TMPDIR="$GI2_DATA/tmp" python3 scripts/download_data.py
```

**Check:** a `MANIFEST.json` in each of the five `data/raw/*` directories. `!! <source> HAS MOVED` is not
a failure — TPDdb and AutoTPD+ are updated in place; commit the changed manifest and rebuild any corpus
built from that source. — `RUN.md` B1

### `[~]` 6. Build the corpora — *six of eight built; the job FAILED at battslm*

```bash
mkdir -p logs
sbatch -A "$ARR_CPU" scripts/build-corpora.sbatch
```

Seven corpora, then the kekulization pre-flight and `check-experiments.py`. About half an hour of work in
a three-hour request. **Does not preprocess anything**, and **does not build `battslm`** — see below.

**Check:** in `logs/corpora-<jobid>.out` — the interpreter line names `$GI2_SIF_CPU`; `zinc250k` reports
`249455 usable, 0 unparseable`; kekulization reports 0 failures; and `check-experiments.py` ends with
**`0 inputs a job names that do not exist`**. A few hundred `RESOLVE FAILED` lines are expected and are not
a failure — they are preprocess jobs naming split directories that do not exist until they run.
— `RUN.md` B2, B4, B5

**Run 2026-12-17: six corpora built, then the job FAILED with exit code 1 after 25 minutes**, at
`== battslm and battp30k`. What did build is `zinc250k` (249,455 exactly, the control), the three TPDdb
degrader and glue corpora, and the two conditional panels; counts are in `RUN.md` B2. What did not is
`battslm` and `battp30k` — **and, because `set -e` stops the script there, neither pre-flight ran.** The
kekulization check and `check-experiments.py` are the last two steps and are the ones that gate everything
downstream, so run them on their own — `scripts/preflight.sbatch`, resume block step 1 — rather than
treating six good corpora as a pass. **That script exists because of this**: both checks are needed
independently of a corpus build, and a build that dies part way through must not be able to suppress them.

**The cause, and it is fixed:** this job called `battslm-create-dataset.py` with no arguments, which that
builder refuses. The refusal is right. Batt-P30K is a subset of Batt-SLM, 29,513 of 29,519, so the
conditional experiment's test molecules must be subtracted from this corpus or every conditional number is
measured against its own training set — and those molecules do not exist until
`battery_conditional/jobs/preprocess_conditional` has run, which in turn reads the `battp30k` corpus this
same job builds. **So `battslm` cannot be built at corpus-build time at all**, and the call is gone from
`build-corpora.sbatch` rather than given a flag. The order is `battp30k` → `preprocess_conditional` →
`battslm`, across two SLURM jobs; `RUN.md` B2 carries the invocation.

**It blocks less than it first appeared, and the reason matters.** `data/datasets/battslm/battslm.smi` is a
**committed** corpus — 115,714 molecules, built 2026-10-25 — so it arrived with the clone and the failed
builder was a *rebuild*. `battp30k_dipole.smi` is committed too. Both are on disk and both kekulize, so
**D1 is not blocked by this**: `prior_small/jobs/preprocess_zinc` names `battslm.smi` in `extra_dataset` only
to scan its feature vocabulary, which the committed corpus supplies. The surfactant corpus of step 14 remains
D1's one missing input.

**What it does block is the battery program, and that is a contamination question rather than a missing
file.** The committed corpus predates the `--subtract` requirement and its `PROVENANCE.json` records no
holdout at all, so `battery_transfer/jobs/transfer_arm` must not train on it as it stands — every
conditional and rediscovery number downstream would be measured against its own test split. Rebuild it with
`--subtract` after `battery_conditional/jobs/preprocess_conditional` has run. Its `regenerate_with` field
names a flagless command the builder now refuses, which is the stale record of exactly that gap.

---

## Wire up job submission

### `[x]` 7. Render every `run.sbatch`

```bash
apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/render-sbatch.py --all
```

Seconds, needs no data. `run.sbatch` is gitignored and bakes in absolute paths, so a clone carries none
and every job needs this once.

**Check:** `231 rendered, 0 failed`. Re-run it after editing any `config.yaml` or `experiment.yaml`, and
after `estimate-walltime.py --write` — a config you edited is not in `run.sbatch` until you do.
— `RUN.md` B3

### `[x]` 8. Check what was rendered

```bash
grep -h "^#SBATCH -A\|^#SBATCH -p\|apptainer exec" \
    experiments/prior_small/jobs/prior_zinc/run.sbatch \
    experiments/prior_small/jobs/preprocess_zinc/run.sbatch
```

**Check:** the GPU job carries `-A <project>-gpu -p gpu` with the aarch64 image and `--nv`; the CPU job
carries `-A <project>-cpu -p cpu` with the x86-64 one and no `--nv`. A swapped account gives a rejection
after the queue wait; a swapped image gives `exec format error` inside an allocation you already waited
for. One `-B` is correct while `data_root` is relative — it lives under the repo, which is bound anyway;
a second appears only for an absolute `data_root`. — `RUN.md` Step 4

### `[ ]` 9. One tutorial job through SLURM

```bash
sbatch experiments/tutorial_unconditional/jobs/debug/run.sbatch
```

**Check:** the job leaves `squeue`; `.../logs/slurm-<jobid>.out` ends without a traceback;
`.../checkpoints/` holds a `model_restart_*.pth` and `.../results/config.resolved.yaml` exists.
— `RUN.md` Step 6

### `[ ]` 10. The smoke chain

Four small jobs end to end, each writing a `metrics.json`. Do this before committing a node to anything
multi-day. — `RUN.md` Step 9

### `[ ]` 11. Measure one epoch on the GPU, then re-derive the walltimes

```bash
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
    python scripts/estimate-walltime.py
```

Every `-t` in the tree is a CPU extrapolation from a laptop. Replace them with your hardware's numbers
before submitting a 40-epoch prior. **Needs step 6.** — `RUN.md` Step 7

---

## The science

### `[ ]` 12. E1 — preprocess the combined PROTAC corpus. **Start this first.**

`split_type: warhead_scaffold` decomposes ~1.32M molecules with PROTAC-Splitter against a cold cache.
**Days, not hours** — it is the long pole of the whole run, so it goes in before anything in D.

```bash
sbatch experiments/protac_transfer/jobs/preprocess_combined/run.sbatch
```

**Check:** `data/datasets/tpddb_protac_combined/split_warhead_scaffold/` holds three split files, a
`.h5` and `preprocessing.yaml`. — `RUN.md` E1

### `[ ]` 13. C — fit the surrogates. Independent of everything else; start whenever.

```bash
mkdir -p logs
sbatch -A "$ARR_CPU" scripts/fit-surrogates.sbatch
```

Not `submit.py` jobs — the three `experiments/surrogate_*/fit.sh` in one allocation, about forty
RandomForest fits: per target and endpoint, the pooled warhead-scaffold-grouped and POI-grouped ensembles
that are the actual reward, and the MG chemotype-selectivity classifier with its two ablations. Each fit is
seconds to a minute; the request is two hours. **The three run independently and a failure in one does not
stop the others**, so one allocation reports on all three; the job still exits non-zero and names which
failed. A fit that fits and scores *badly* is a result rather than a failure.

Each `fit.sh` re-pulls TPDdb first, so `!! tpddb HAS MOVED` means the labels are newer than the corpora.
**Check:** a `.log` beside every pickle, and each directory's `PERFORMANCE.md`. No pickle is in a clone.

**C3 is a kill point:** read the held-out R² against the
mean-prediction baseline in `experiments/surrogate_protac_optimization/PERFORMANCE.md`. If it does not
beat the baseline, `protac_goal_directed` and `protac_selectivity` do not run — report that and do not
retry it. Read the **within-target** column, not the pooled one. — `RUN.md` C

### `[ ]` 14. D — preprocess and train the three priors

One preprocess job then one training job per row, three rows independent and runnable at once:

| row | jobs | cap | serves |
|---|---|---|---|
| D1 | `prior_small/jobs/{preprocess_zinc,prior_zinc}` | 75 | glue, battery, surfactant, benchmark |
| D2 | `protac_prior/jobs/{preprocess_zinc,prior_zinc}` | 150 | PROTAC |
| D3 | `cage_prior/jobs/{preprocess_zinc,prior_zinc}` | 440 | cage |

**Decide before submitting D1.** `prior_small/jobs/preprocess_zinc` names the surfactant corpus in
`extra_dataset`, and that corpus does not exist. Either wait for it, or drop the entry and accept that the
prior must be retrained when it arrives — the feature vocabulary is baked into the checkpoint and there is
no third option. — `RUN.md` D

**Check, per row:** the preprocess job writes `<dataset_dir>/split_scaffold/`; the training job writes
`model_restart_*.pth` each epoch, so a walltime kill costs at most one epoch (`restart: true`, resubmit).

### `[ ]` 15. E2–E6 — hand over to the programs

The remaining preprocess jobs, then each program's `transfer_arm` and `scratch_control`, the conditional
models, the optimization campaigns with `screen-library.py` beside each, and finally every `generate_*`
and `aggregate-seeds.py`. Each program has its own owner, order and gate under `RUN.md` § Programs.

---

## Not in this checklist

The surfactant corpus and its pCMC model, both cage corpora, the two `conditional_esm2` experiments, and
the REINVENT4 and Saturn baselines. Each is blocked on an input or is unimplemented; `RUN.md` § "Not in
this checklist" says which and why.
