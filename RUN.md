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
