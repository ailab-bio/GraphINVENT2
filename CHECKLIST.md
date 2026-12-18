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

## When you come back — seven jobs are in flight (submitted 2026-12-18)

Everything in the previous resume block was submitted, and the surfactant corpus was copied across.
Start here.

```bash
cd "$GI2_ROOT" && gi2
squeue -u "$USER"
sacct -S 2026-12-18 --format=JobID%14,JobName%22,State,ExitCode,Elapsed,End
```

`sacct` rather than `squeue` is the point: a job that finished — well or badly — has left the queue, so an
empty `squeue` tells you nothing on its own.

### The one that matters: `preprocess_combined`

Days of PROTAC-Splitter decomposition over 1.32M molecules, then preprocessing, in a 72-hour request.
Estimated 35–75 hours end to end, so it may have hit the wall.

```bash
ls -la tools/splitter-cache/
ls -la data/datasets/tpddb_protac_combined/split_warhead_scaffold/
```

| what you see | what it means | what to do |
|---|---|---|
| `COMPLETED`, and a `.h5` in the split directory | done | go to D's training jobs and E3 |
| `TIMEOUT`, **and** a splitter cache file exists | expected, and fine — the cache is the expensive artifact and it was written as soon as decomposition finished | resubmit; it finishes in about 22 hours from the warm cache |
| `TIMEOUT`, and **no** cache file | decomposition itself exceeded 72 hours, which the serial estimate of 52.7 h says should not happen | **do not just resubmit** — the cache is written once at the end of the whole decomposition, so a second run would lose everything again. Ask for the per-chunk checkpointing first |
| `FAILED` early | read `experiments/protac_transfer/jobs/preprocess_combined/logs/slurm-<jobid>.err` | — |

### The three prior preprocess jobs

`prior_small`, `protac_prior` and `cage_prior`, five hours each, writing `zinc250k_n75`, `zinc250k_n150` and
`zinc250k_n440`. **The walltimes were derived before `use_chirality` went true and they still hold**: storage
is sparse, so a row grew 8.6% (2.55 → 2.77 KB at cap 75), not the 115% the dense row grew.

```bash
for d in zinc250k_n75 zinc250k_n150 zinc250k_n440; do
    echo "== $d"; ls -la "data/datasets/$d/split_scaffold/" 2>/dev/null | tail -4
done
grep -h "chirality\|atom_types\|formal_charge" data/datasets/zinc250k_n75/split_scaffold/preprocessing.yaml
```

**Check that `preprocessing.yaml` records `chirality: [None, R, S]` and `use_chirality: true`.** If it does
not, that job resolved its config before the pull and its HDF5 is at the old width — delete the split
directory and resubmit.

For `prior_small` specifically, confirm it scanned the surfactant corpus: `atom_types` should be
`[Br, C, Cl, F, I, N, O, P, S]` and `formal_charge` `[-1, 0, 1]`. Those are the same with or without it —
the corpus adds nothing — so the way to tell it was read is the printed scan in the job log, not the
vocabulary.

**Then the 72-hour prior that three programs wait on**, which needs nothing else:

```bash
sbatch experiments/prior_small/jobs/prior_zinc/run.sbatch
```

### The surrogate fits

```bash
tail -25 logs/surrogates-<jobid>.out
```

All three green, and **no `SKIPPING PARP1 dmax` line** — AutoTPD+ supplies 12 Dmax rows for it, so that
skip firing would mean the merge did not happen. Then the C3 kill point the job prints at the end: the
**within-target** R² in `experiments/surrogate_protac_optimization/PERFORMANCE.md`, never the pooled
column. Every figure recorded in `CLAUDE.md` for that table is from a pre-merge, drop-censored,
average-everything fit, so **replace the table wholesale rather than comparing against it**.

Expect the label counts to be much larger: SMARCA2 pDC50 243 → 388, AR 414 → 604, KRAS 154 → 233.

### The pre-flights

```bash
tail -40 logs/preflight-<jobid>.out
```

`check-experiments.py` first (seconds), then kekulization, then the stereochemistry report. The job will
again spend its wall in `cage_organic` and be killed there — expected, and it costs nothing, because the
cages are last and every organic corpus is reported before them.

### The GPU tutorial job

```bash
ls experiments/tutorial_unconditional/jobs/debug/checkpoints/
tail -5 experiments/tutorial_unconditional/jobs/debug/logs/slurm-<jobid>.out
```

A `model_restart_*.pth` and no traceback. This is checklist step 9 and it tests the rendered submission
path, not the stack — the self-test already covered that.

### Two housekeeping things

`git status --short data/surrogates/` will be dirty again: the fits rewrite those tables and they are still
tracked. `git checkout -- data/surrogates/` before pulling. The `.gitignore` rule that would end this is
written and inert; finishing it is a decision recorded in that file.

And `rm -f selftest-*.out selftest-*.err` at the repo root if any remain.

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
