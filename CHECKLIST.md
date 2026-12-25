# CHECKLIST.md — Arrhenius Runbook

Single concise operational guide for running GraphINVENT2 on **Arrhenius** (NAISS).
Reference details (laptop setup, `~/.bashrc` template, rebuilding Apptainer images if dependencies ever change, troubleshooting) live in [RUN.md](RUN.md); specifications live in [AGENTS.md](AGENTS.md).

**Two Arrhenius rules:**
1. **`python` runs inside an Apptainer image:** `$GI2_SIF_CPU` (x86-64) on login/`cpu` nodes, `$GI2_SIF_GPU` (aarch64) on `gpu` nodes. Only `scripts/download_data.py` runs natively as `python3`.
2. **Submit in two steps:** render `run.sbatch` inside `$GI2_SIF_CPU`, then run `sbatch` on the host (SLURM is not bound inside the container). Max walltime is **72 h** (`3-00:00:00`).

---

## 0. What changed (2026-12-24): What to KEEP vs. REDO on Arrhenius

### DO NOT REDO (keep as-is)
- **Apptainer container images (`$GI2_SIF_GPU`, `$GI2_SIF_CPU`):** **NO rebuild needed.** Neither `pyproject.toml`, `uv.lock`, nor `tools/install.sh` changed; the repository is bind-mounted at runtime (`-B "$GI2_ROOT"`), so `git pull` picks up every code change immediately.
- **Raw downloads (`data/raw/*`) and built `.smi` corpora (`data/datasets/*/*.smi`):** Keep all of them.
- **PROTAC-Splitter cache (`tools/splitter-cache/`):** Keep! Re-encoding `protac_transfer` reuses the cached decompositions and existing split `.smi` files rather than repeating the 32 h split.

### CANCEL & REDO after `git pull`
1. **Cancel any old training jobs (`prior_zinc`, `scratch_control`, `transfer_arm`)** queued or running from before 2026-12-24. The new **node-equivariant `ActionProbReadout`** changes readout parameter shapes (cutting ~33M–600M params down to ~1M and enabling cross-`max_n_nodes` transfer), so pre-2026-12-24 checkpoints will not load.
2. **Re-render all `run.sbatch` files** after `git pull`.
3. **Preprocess ZINC250k ONCE** (`experiments/prior_small/jobs/preprocess_zinc` → `data/datasets/zinc250k/split_scaffold/`, cap 75, unified organic vocabulary). `prior_medium` (150) and `prior_large` (440) zero-pad this same HDF5 on the fly — you never preprocess ZINC250k a second or third time.
4. **Train the 3 priors sequentially** (`prior_small` → `prior_medium` → `prior_large`) using `--dependency=afterok:<jobid>`.
5. **Fit all 6 pooled degrader surrogates + evaluation refits in parallel on CPU** (`scripts/fit-surrogates.sbatch`) while the priors train on GPU.
6. **Re-run downstream CPU `preprocess_*` jobs** so every task and conditional dataset shares the exact same unified organic vocabulary (`B, Br, C, Cl, F, I, N, O, P, S, Se, Si`) + `use_chirality: true`.

---

## 1. Sync repo & re-render all SLURM scripts (login node, 1 min)

```bash
cd "$GI2_ROOT" && gi2
# Clean any dirty surrogate TSVs written by previous fit runs before pulling
git checkout -- data/surrogates/ 2>/dev/null || true
git pull

# Cancel any pre-2026-12-24 training jobs still in the queue
squeue -u "$USER"
# scancel <old_job_ids>

# Re-render every run.sbatch with current paths, job types, and configs
apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" python scripts/render-sbatch.py --all
```

**Verify rendered scripts** (GPU job must carry `-A <proj>-gpu -p gpu --nv` + aarch64 image; CPU job `-A <proj>-cpu -p cpu` + x86-64 image, no `--nv`):
```bash
grep -h "^#SBATCH -A\|^#SBATCH -p\|apptainer exec" \
    experiments/prior_small/jobs/prior_zinc/run.sbatch \
    experiments/prior_small/jobs/preprocess_zinc/run.sbatch
```

---

## 2. Stage 1 — Preprocess ZINC250k ONCE & chain the 3 sequential priors

ZINC250k is preprocessed once into `data/datasets/zinc250k/split_scaffold/` (`max_n_nodes: 75`, unified organic vocabulary across all 5 programs). Then the 3 priors run sequentially on GPU, zero-padding the same HDF5 upward on the fly (`75 → 150 → 440`):

| Order | Job | Partition | Mode & Cap | Epochs | Resumes from |
|---|---|---|---|---|---|
| 1 | `prior_small/jobs/preprocess_zinc` | `cpu` | `preprocess`, cap 75 | — | — |
| 2 | `prior_small/jobs/prior_zinc` | `gpu` | `unconditional`, cap 75 | 40 | — (from scratch) |
| 3 | `prior_medium/jobs/prior_zinc` | `gpu` | `transfer`, cap 150 | 10 | `prior_small` (`model_restart_40.pth`) |
| 4 | `prior_large/jobs/prior_zinc` | `gpu` | `transfer`, cap 440 | 10 | `prior_medium` (`model_restart_10.pth`) |

Submit the full chain with SLURM dependencies (capture each job ID with `--parsable`):

```bash
mkdir -p logs

J_PREP=$(sbatch --parsable experiments/prior_small/jobs/preprocess_zinc/run.sbatch)
J_SMALL=$(sbatch --parsable --dependency=afterok:$J_PREP experiments/prior_small/jobs/prior_zinc/run.sbatch)
J_MED=$(sbatch --parsable --dependency=afterok:$J_SMALL experiments/prior_medium/jobs/prior_zinc/run.sbatch)
J_LARGE=$(sbatch --parsable --dependency=afterok:$J_MED experiments/prior_large/jobs/prior_zinc/run.sbatch)

echo "Queued chain: prep=$J_PREP -> small=$J_SMALL -> medium=$J_MED -> large=$J_LARGE"
```

**Checks:**
- After `$J_PREP`: `ls data/datasets/zinc250k/split_scaffold/` shows `train.h5`, `valid.h5`, `test.h5`, and `preprocessing.yaml` (`use_chirality: true`, `max_n_nodes: 75`).
- After `$J_SMALL`: `experiments/prior_small/jobs/prior_zinc/checkpoints/model_restart_40.pth` exists. (If walltime-killed, set `restart: true` in `config.yaml`, re-render `run.sbatch`, and resubmit.)
- After `$J_MED` / `$J_LARGE`: `model_restart_10.pth` exists in each `checkpoints/`.
- Optional: after `$J_SMALL` finishes epoch 1, check actual GPU epoch time and update remaining walltimes via `apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" python scripts/estimate-walltime.py --write` followed by `render-sbatch.py --all`.

---

## 3. Stage 2 (RUN IN PARALLEL WITH STAGE 1) — Surrogate Models & Downstream Preprocessing

Both tracks are **CPU-only** (`$ARR_CPU`) and completely independent of the GPU prior chain. Run them immediately while the priors queue/train.

### 3a. Fit all 6 pooled degrader surrogates + independent evaluation models (~1–2 h CPU)

Trains **completely separately** from the generative models (generative corpora keep all SMILES; surrogate tables use labeled rows from merged TPDdb + AutoTPD+):
- **PROTAC optimization (Random Forest, 5-fold warhead-scaffold CV):** `pooled/{pdc50,dmax,activity}.pickle` — Morgan **radius 8, 2048 bits** + descriptors + one-hot `poi`, `ligase`, `cell_line` (`unspecified` augmented).
- **PROTAC evaluation (ExtraTrees, seed 42, all rows):** `surrogate_protac_evaluation/pooled/{pdc50,dmax,activity}.pickle`.
- **Molecular Glue optimization (Random Forest, 5-fold scaffold CV):** `pooled/{pdc50,dmax,activity}.pickle` (Morgan **radius 2, 2048 bits** + descriptors + one-hot `poi`, `ligase`, `cell_line`) + `gspt1_selectivity.pickle` (publication-grouped chemotype classifier).
- **Molecular Glue evaluation (ExtraTrees, seed 42, all rows):** `surrogate_mg_evaluation/pooled/{pdc50,dmax,activity}.pickle`.

```bash
sbatch -A "$ARR_CPU" scripts/fit-surrogates.sbatch
```

**Kill-point check once finished** (read the `.log` files, not hand-written prose):
```bash
for f in \
  experiments/surrogate_protac_optimization/pooled/pdc50.log \
  experiments/surrogate_protac_optimization/pooled/dmax.log \
  experiments/surrogate_protac_optimization/pooled/activity.log \
  experiments/surrogate_mg_optimization/pooled/pdc50.log \
  experiments/surrogate_mg_optimization/pooled/dmax.log \
  experiments/surrogate_mg_optimization/pooled/activity.log \
  experiments/surrogate_mg_optimization/gspt1_selectivity.log; do
    echo "=== $f ==="
    grep -E "across folds:|folds beating|label-noise ceiling|R\^2 within target:|^\s+(smarca2|smarca4|ar|kras|bcl2l1|parp1|gspt1)\s" "$f"
done
```
Verify each target's **within-target** performance beats the mean-prediction / majority baseline before trusting its RL optimization campaign.

### 3b. Preprocess downstream task & conditional corpora (CPU, unified vocabulary)

Every downstream `preprocess_*` job scans the same unified organic vocabulary so every `transfer` and `conditional` warm-start loads its prior cleanly.

```bash
# 1. Battery conditional FIRST (so its test split can be subtracted from Batt-SLM)
J_BCOND=$(sbatch --parsable experiments/battery_conditional/jobs/preprocess_conditional/run.sbatch)

# 2. All other independent preprocess jobs right now
sbatch experiments/mg_transfer/jobs/preprocess_glue/run.sbatch
sbatch experiments/mg_conditional/jobs/preprocess_conditional/run.sbatch
sbatch experiments/protac_conditional/jobs/preprocess_conditional/run.sbatch
sbatch experiments/surfactant_transfer/jobs/preprocess_surfactant/run.sbatch
sbatch experiments/protac_transfer/jobs/preprocess_combined/run.sbatch   # reuses existing split_warhead_scaffold/*.smi + splitter cache
# sbatch experiments/cage_transfer/jobs/preprocess_cages/run.sbatch    # once ready for organic cages
```

**After `$J_BCOND` finishes**, rebuild `battslm` subtracting the conditional test split, then preprocess `battslm`:
```bash
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
    python scripts/battslm-create-dataset.py \
    --subtract data/datasets/battp30k/split_scaffold/test.smi
sbatch experiments/battery_transfer/jobs/preprocess_battslm/run.sbatch
```

**Verify all preprocessed splits carry identical vocabularies & `use_chirality: true`:**
```bash
grep -H "atom_types\|formal_charge\|use_chirality\|max_n_nodes" \
    data/datasets/*/split_*/preprocessing.yaml
```

---

## 4. Stage 3 — Downstream Programs (once Stage 1 & Stage 2 complete)

Submit per program in dependency order (`transfer_arm` + `scratch_control` → `conditional` → `goal_directed` + `screen-library.py` → `generate_*` → `aggregate-seeds.py`):

### 4a. Transfer learning (`job_type: transfer`) & From-scratch controls (`job_type: unconditional`)
```bash
# Molecular glues (needs prior_small + preprocess_glue)
for j in transfer_arm transfer_arm_seed2 transfer_arm_seed3 scratch_control scratch_control_seed2 scratch_control_seed3; do
    sbatch experiments/mg_transfer/jobs/$j/run.sbatch
done

# PROTACs (needs prior_medium + preprocess_combined)
for j in transfer_arm transfer_arm_seed2 transfer_arm_seed3 scratch_control scratch_control_seed2 scratch_control_seed3; do
    sbatch experiments/protac_transfer/jobs/$j/run.sbatch
done

# Battery & Surfactant (need prior_small + their preprocess jobs)
sbatch experiments/battery_transfer/jobs/transfer_arm/run.sbatch
sbatch experiments/battery_transfer/jobs/scratch_control/run.sbatch
sbatch experiments/surfactant_transfer/jobs/transfer_arm/run.sbatch
sbatch experiments/surfactant_transfer/jobs/scratch_control/run.sbatch

# Large-molecule / Organic cages (needs prior_large + preprocess_cages)
sbatch experiments/cage_transfer/jobs/transfer_arm/run.sbatch
sbatch experiments/cage_transfer/jobs/scratch_control/run.sbatch
```

### 4b. Conditional generation (warm-starts from each program's `transfer_arm`)
```bash
sbatch experiments/mg_conditional/jobs/train/run.sbatch
sbatch experiments/protac_conditional/jobs/train/run.sbatch
sbatch experiments/battery_conditional/jobs/train/run.sbatch
```

### 4c. Goal-directed RL & Selectivity (needs `transfer_arm` + Stage 2a surrogates)
```bash
# Molecular glues (chemotype * continuous SA * pooled glue pDC50/Dmax/activity)
for j in rl_gspt1 rl_gspt1_seed2 rl_gspt1_seed3; do
    sbatch experiments/mg_goal_directed/jobs/$j/run.sbatch
done

# PROTACs (pooled PROTAC pDC50 * Dmax * activity gate)
for t in smarca2 ar kras bcl2l1 parp1; do
    for s in "" _seed2 _seed3; do
        sbatch experiments/protac_goal_directed/jobs/rl_${t}${s}/run.sbatch
    done
done

# PROTAC selectivity (reuses pooled PROTAC pDC50/Dmax/activity: SMARCA2 maximize * SMARCA4 minimize)
for j in rl_selectivity rl_selectivity_seed2 rl_selectivity_seed3; do
    sbatch experiments/protac_selectivity/jobs/$j/run.sbatch
done

# Benchmark sample efficiency (5 PMO tasks on prior_small; requires tools/pmo-oracles + guacamol bridge)
# Surfactant goal-directed (needs in-house data/surrogates/surfactant_pcmc.pickle)
# Battery goal-directed (blocked on missing upstream Batt-SLM property tables)
```

### 4d. Virtual screening baselines, Final sampling (`generate_*`), and Seed aggregation
Run matched-budget virtual screening for each RL campaign, submit all `generate_*` jobs (3 seeds × 10,000 samples per experiment), then aggregate across seeds:
```bash
# Example: virtual screen + seed aggregation (inside $GI2_SIF_CPU)
apptainer exec -B "$GI2_ROOT" -B "$GI2_DATA" "$GI2_SIF_CPU" \
    python scripts/screen-library.py experiments/protac_goal_directed/jobs/rl_smarca2 \
    --library data/datasets/tpddb_protac/split_warhead_scaffold/train.smi

apptainer exec -B "$GI2_ROOT" "$GI2_SIF_CPU" \
    python scripts/aggregate-seeds.py experiments/protac_goal_directed
```

---

## 5. Quick Monitoring Commands

```bash
squeue -u "$USER"                                                              # active / pending jobs
sacct -S $(date +%Y-%m-%d) --format=JobID%12,JobName%24,State,ExitCode,Elapsed # completed / failed today
projinfo                                                                       # monthly GPU/CPU/storage balance
storagequota                                                                   # bytes + file count quotas
```

## Pending external inputs (not blocking Stages 1–4a/b/c for PROTAC & MG)
- In-house surfactant pCMC model (`data/surrogates/surfactant_pcmc.pickle`) — blocks `surfactant_goal_directed` only.
- 3rd RetroTAC release on Hugging Face (currently pinned at `d4bed92a`, re-checked 2026-12-24) + re-calibrating `QUALITY_RETROTAC_MIN` on Arrhenius GPU node.
- Metal-organic cage SDF corpus (`cage_moc`) from COD.
- Upstream Batt-SLM missing label tables (DC-200, DN-218, VISC-664, MP-4K) for `battery_goal_directed`.
- REINVENT4 / Saturn benchmark mirrors + `oracles.guacamol_bridge` for `benchmark_sample_efficiency`.
