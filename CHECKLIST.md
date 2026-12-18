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

## Resume here (2026-12-18 morning)

**Setup is finished except for one builder.** Both images, the raw data, all 231 `run.sbatch` rendered
against the 12-18 fixes, and the self-test, which passed all seven checks on a GH200. **Seven of eight
corpora are buildable and six are built; the corpora job failed at `battslm` and took both pre-flights
with it**, so step 1 runs them as a job of their own. Nothing in steps 2 to 4 depends on `battslm`; D1
does, and so does the battery program. In order:

```bash
cd "$GI2_ROOT" && gi2

# 1. THE TWO PRE-FLIGHTS, as a job. They gate step 2: a kekulization failure
#    costs four minutes here and days inside a 1.3M-molecule preprocess job.
#    NOT on a login node -- it parses 1.33M molecules with RDKit.
mkdir -p logs
sbatch -A "$ARR_CPU" scripts/preflight.sbatch
#    or, for whichever allocation comes first -- the image follows `uname -m`:
#    sbatch -A "$ARR_GPU" -p gpu --gpus=1 scripts/preflight.sbatch
tail -40 logs/preflight-<jobid>.out

# 2. The long pole, and nothing in the PROTAC program starts without it: days
#    of PROTAC-Splitter decomposition over 1.32M molecules, cold cache.
#    WAIT FOR STEP 1 TO PASS. That is the whole point of step 1.
grep "^#SBATCH -t" experiments/protac_transfer/jobs/preprocess_combined/run.sbatch   # 72:00:00
sbatch experiments/protac_transfer/jobs/preprocess_combined/run.sbatch

# 3. Get one GPU job into the queue EARLY -- the gpu partition pended for hours
#    on 12-17, so submit it now and read it whenever it lands. This is step 9,
#    and it tests the rendered submission path rather than the stack.
sbatch experiments/tutorial_unconditional/jobs/debug/run.sbatch

# 4. Fit the three surrogates while those two queue. Minutes each, login node.
for e in surrogate_protac_optimization surrogate_protac_evaluation surrogate_mg_optimization; do
    apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" bash "experiments/$e/fit.sh"
done

# 5. Whenever -- battery only, blocks nothing above.
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
    python scripts/battp30k-create-dataset.py
```

Step 2's first attempt failed in `resolve()` before reading a molecule: `device: cuda was requested but
is not available on this node`. That was the repository's defect, not the cluster's, and it
is fixed — which is what the 12-18 pull and re-render carried. A preprocess job declares `gpus: 0`, so it is
sent to the CPU partition by that key and then refused for having no CUDA; `device` now follows `gpus`
like the partition, account and image already did.

Then the two judgement calls, which are decisions rather than commands: step 13's kill point, the
held-out R² of `surrogate_protac_optimization` against its mean-prediction baseline; and step 14's
open question, the surfactant entry in `prior_small`'s `extra_dataset`.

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

Re-running the job now builds the seven it can, including `battp30k`, and reaches both pre-flights.

`battslm` is not only the battery program's: `prior_small/jobs/preprocess_zinc` names
`data/datasets/battslm/battslm.smi` in `extra_dataset`, so **D1 waits on two missing corpora rather than
one** — this and the surfactant corpus of step 14.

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
for e in surrogate_protac_optimization surrogate_protac_evaluation surrogate_mg_optimization; do
    apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" bash "experiments/$e/fit.sh"
done
```

Minutes each; not `submit.py` jobs. **C3 is a kill point:** read the held-out R² against the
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
