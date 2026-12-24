# RUN.md — Reference & Environment Setup

Operational sequence for Arrhenius lives in **[CHECKLIST.md](CHECKLIST.md)** (merged and authoritative as of 2026-12-24).
This file holds only the non-duplicated reference setup: local laptop environment, first-time Arrhenius account/storage/container setup, rebuilding Apptainer images when dependencies change, and troubleshooting.

---

## 1. Local Laptop Setup (macOS Apple Silicon — native, no container)

```bash
uv sync --extra eval            # core + evaluation metrics (fcd, xgboost, etc.)
bash tools/install.sh           # PROTAC-Splitter, RetroTAC, PMO classifiers (into tools/*/.venv)
.venv/bin/pytest -q             # full test suite (runs on CPU/MPS)
.venv/bin/python scripts/check-experiments.py
python3 manuscript/check-manuscript.py
```

Run a single local job directly:
```bash
.venv/bin/python submit.py experiments/tutorial_unconditional/jobs/debug
```

---

## 2. First-Time Arrhenius Setup (once per person / once per project)

### 2a. `~/.bashrc` variables (once per person)
Arrhenius has a 30 GiB / 500k-file home quota and rejects Apptainer images under `$HOME`. Keep clone, data, and `.sif` images under `/nobackup/proj/...`:

```bash
export ARR_GPU="<project>-gpu"
export ARR_CPU="<project>-cpu"
export GI2_ROOT="/nobackup/proj/disk/<storage_proj>/<path>/GraphINVENT2"
export GI2_DATA="$GI2_ROOT/data"
export GI2_SIF_GPU="/nobackup/proj/disk/<storage_proj>/<path>/graphinvent-aarch64.sif"
export GI2_SIF_CPU="/nobackup/proj/disk/<storage_proj>/<path>/graphinvent-x86_64.sif"
alias gi2='cd "$GI2_ROOT" && source scripts/cluster-env.sh'
```

Verify: `gi2` prints `cluster-env: ready`.

### 2b. Building or Rebuilding Apptainer Images (once per project, ONLY when dependencies change)
**You do NOT rebuild images for code or config edits** — `$GI2_ROOT` is bind-mounted at runtime.
Rebuild **only** when `pyproject.toml`, `uv.lock`, `tools/install.sh`, or `container/graphinvent.def` changes:

```bash
mkdir -p logs
# x86-64 image for cpu/fat/login nodes
sbatch -A "$ARR_CPU" -p cpu -n 1 -c 16 -t 03:00:00 scripts/build-image.sbatch cpu
# aarch64 image for GH200 gpu nodes
sbatch -A "$ARR_GPU" -p gpu --gpus=1 -t 03:00:00 scripts/build-image.sbatch gpu
```

Validate the GPU image once built:
```bash
GRAPHINVENT_SIF="$GI2_SIF_GPU" sbatch -A "$ARR_GPU" scripts/cluster_selftest.sbatch
# Expect: PASS: all 7 checks passed.
```

---

## 3. Data Downloads & Corpus Builds (once per project)

Only needed on a fresh setup or when re-pulling monthly AutoTPD+ / TPDdb snapshots:

```bash
# 1. Fetch raw sources (plain python3 on login node or via sbatch; needs git-lfs for Batt-SLM)
TMPDIR="$GI2_DATA/tmp" python3 scripts/download_data.py
# or: sbatch -A "$ARR_CPU" scripts/download-data.sbatch

# 2. Build corpora + kekulization pre-flight + check-experiments
sbatch -A "$ARR_CPU" scripts/build-corpora.sbatch
```

---

## 4. Walltime Calibration & Resuming After a Timeout

- **Re-derive walltimes from measured GPU epochs:**
  ```bash
  apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
      python scripts/estimate-walltime.py --write
  apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/render-sbatch.py --all
  ```
- **Resuming a walltime-killed `unconditional`, `transfer`, `conditional`, or `goal_directed` job:**
  Checkpoints write every epoch (`model_restart_<n>.pth`). Set `restart: true` in that job's `config.yaml`, re-render its `run.sbatch`, and resubmit — `OneCycleLR` and epoch counters continue cleanly from the last saved checkpoint.

---

## 5. Model Artifacts Summary

No `.pickle`, `.pkl`, `.h5`, or `.sif` is committed to git.
- **Surrogates (fitted on CPU by `scripts/fit-surrogates.sbatch`):**
  - `experiments/surrogate_protac_optimization/pooled/{pdc50,dmax,activity}.pickle` (RF, Morgan r8/2048 + one-hot `poi`/`ligase`/`cell_line`)
  - `experiments/surrogate_protac_evaluation/pooled/{pdc50,dmax,activity}.pickle` (ExtraTrees, independent evaluation refit)
  - `experiments/surrogate_mg_optimization/pooled/{pdc50,dmax,activity}.pickle` (RF, Morgan r2/2048 + one-hot `poi`/`ligase`/`cell_line`) + `gspt1_selectivity.pickle`
  - `experiments/surrogate_mg_evaluation/pooled/{pdc50,dmax,activity}.pickle` (ExtraTrees, independent evaluation refit)
- **Downloaded weights (baked into `.sif` via `tools/install.sh`):**
  - PROTAC-Splitter (`tools/PROTAC-Splitter/.venv`), RetroTAC (`ailab-bio/RetroTAC` @ `d4bed92a`, `tools/RetroTAC/.venv`), PMO activity classifiers (`tools/pmo-oracles/*.pkl`), REINVENT4 (`tools/REINVENT4/.venv`).
- **External pending artifact:** In-house surfactant pCMC model (`data/surrogates/surfactant_pcmc.pickle`).

---

## 6. Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| `ModuleNotFoundError: No module named 'numpy'` | Ran host `python` instead of `apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python ...` |
| `exec format error` | Used `$GI2_SIF_CPU` on a `gpu` (aarch64) node or `$GI2_SIF_GPU` on a `cpu`/login (x86-64) node. Re-render `run.sbatch`. |
| `sbatch` rejected account/partition | GPU jobs need `$ARR_GPU` + `-p gpu`; CPU jobs need `$ARR_CPU` + `-p cpu`. Re-render `run.sbatch`. |
| `ValueError: dataset_dir ... atom_types mismatch` | Downstream split was preprocessed before the unified organic vocabulary. Re-run its `preprocess_*` job. |
| `RuntimeError: CUDA requested ... not available` | GPU job landed without `--nv` or CUDA driver; verify `run.sbatch` has `--nv` and `$GI2_SIF_GPU`. |

---

## 7. What to Do Next on Arrhenius (Exact Sequence)

See [CHECKLIST.md](CHECKLIST.md) for the full command blocks and checks. In order:

1. **No container rebuild needed:** Keep `$GI2_SIF_GPU` and `$GI2_SIF_CPU` as-is (`pyproject.toml`, `uv.lock`, and `tools/install.sh` did not change).
2. **Cancel old pre-2026-12-24 training jobs** (`squeue -u "$USER"` → `scancel ...`) and optionally archive/delete superseded `zinc250k_n{75,150,440}`, old `protac_prior`/`cage_prior` directories, and pre-2026-12-24 checkpoints/pickles (keep `data/raw/*`, `data/datasets/*/*.smi`, `tools/splitter-cache/`, and `.sif` images).
3. **Pull & re-render:** `cd "$GI2_ROOT" && gi2 && git checkout -- data/surrogates/ && git pull` then `apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/render-sbatch.py --all`.
4. **Launch Stage 1 (single ZINC250k preprocess + sequential GPU priors):** submit `prior_small/jobs/preprocess_zinc` → `prior_small/jobs/prior_zinc` → `prior_medium/jobs/prior_zinc` → `prior_large/jobs/prior_zinc` chained with `--dependency=afterok`.
5. **Launch Stage 2 in parallel on CPU:** submit `sbatch -A "$ARR_CPU" scripts/fit-surrogates.sbatch` (all 6 pooled degrader surrogates + ExtraTrees evaluation refits) and the downstream `preprocess_*` jobs (starting `battery_conditional/jobs/preprocess_conditional` first so `battslm` can subtract its test split).
6. **Before launching `battery_transfer` / `battery_conditional` training:** decide whether to lower `accumulation_steps: 512` (currently yielding only 1–4 optimizer steps/epoch) to `16` to match `prior_small` and `surfactant_transfer`.
7. **Stage 3:** once Stage 1 & Stage 2 finish (and surrogate within-target kill points are checked in `*.log`), launch `transfer_arm` + `scratch_control`, then `conditional`, then `goal_directed` + `screen-library.py`, then `generate_*` + `aggregate-seeds.py`.
