# External tools

Everything the metrics and oracles need that is not a plain `uv pip install`
from `pyproject.toml`: packages distributed only from GitHub, data files lifted
from other projects, and model weights downloaded on first use.

`bash tools/install.sh` installs the software at the pinned versions below. It
is idempotent and reports what it installed and what was already there. The
**Batt-SLM repository assets are the exception**: they are data rather than
software and come from `python scripts/download_data.py --source battslm`,
which is pinned the same way and recorded in the same table.

**On a cluster you do not run `install.sh` yourself.** The Apptainer image runs
it at build time and ships the result, which is the entry immediately below.
`install.sh` by hand is the laptop route.

Downloaded weights land under `tools/`, never in a library's default cache.
Cluster home directories have small quotas and a surprise download into one is
a failure waiting to happen. Inside the image they land in the image, and
`GRAPHINVENT_TOOLS` is what points the code at them.

**A dependency used but not listed here is a bug.** If you add one, add it here.

**This file covers what is DOWNLOADED. The models fitted here are in `RUN.md`
§ "Model artifacts", and between the two every artifact is accounted for.** No
`.pickle` or `.pkl` is committed anywhere, settled 2026-12-16, so a clone has
neither kind: a downloaded one is pinned by revision or sha256 and reproduces
bit-for-bit from `install.sh`, while a fitted one comes from one of the three
`experiments/surrogate_*/fit.sh` and is pinned only by its script, its seed and
the `.log` beside it, both of which are committed.

---

## Apptainer — required, and the default way to run on a cluster

| | |
|---|---|
| What | The container that holds the project's environment and every tool below it |
| Needed by | Every job on a cluster. Nothing on a laptop, where Apptainer does not run |
| Source | the definition is `container/graphinvent.def` in this repository |
| Pinned to | `uv.lock`, `pyproject.toml` and `tools/install.sh`, copied into the image at build time |
| License | Apache 2.0 (Apptainer itself); the image's contents keep their own, listed below |
| Install | `apptainer build graphinvent.sif container/graphinvent.def`, then set `slurm.container` to the `.sif` |
| Required? | Required on a cluster. The native `uv venv` of RUN.md Step 3 is the fallback and the laptop route |

**The image is built per machine and is never committed or shared.** `*.sif` is
in `.gitignore`. Which torch wheel is correct inside it depends on the
architecture it was built on — the CPU-only-on-aarch64 trap of RUN.md Step 3 —
so an image built on one cluster and copied to another hides exactly the choice
that matters. It is 8 to 10 GB; a cluster project filesystem, not a home
directory.

**Rebuild it when `uv.lock`, `pyproject.toml` or `tools/install.sh` changes.**
Nothing checks this for you. The image carries a copy of all three, so a stale
image is a silently old environment rather than an error.

What is in it, and why each piece is baked in rather than bind-mounted, is in
the header of `container/graphinvent.def`. The short version: the project's
dependencies from `uv.lock`, plus PROTAC-Splitter, RetroTAC and REINVENT4 in
their own interpreters, plus the ~1.5 GB RetroTAC ensemble and the splitter
weights — so that **a compute node with no outbound network needs nothing from
the login node**. The repository, the data root and `tools/splitter-cache/` stay
outside and are bind-mounted, the first two by the rendered `run.sbatch`.

*Both images are built and both run: x86-64 on 2026-12-16 and aarch64 on
2026-12-17, each with `--fakeroot`, about 19 GiB apiece. The aarch64 one passed
all seven checks of `scripts/cluster_selftest.sbatch` on a GH200 on 2026-12-18,
and RetroTAC and PROTAC-Splitter were confirmed to import inside the x86-64 one
from a login node. What is still unverified is whether those two import under
**aarch64**, which only a GPU node can answer; see TODO 102.*

---

## PROTAC-Splitter — required for Group 5

| | |
|---|---|
| What | Splits a bifunctional molecule into POI warhead, linker and E3 ligand |
| Needed by | `split_success_rate`, every `warhead_*` metric, `e3_recognizable_rate` |
| Source | https://github.com/ribesstefano/PROTAC-Splitter |
| Pinned to | commit `f1920122e1aa4f1d5f3643b8e92e72e99826e43a` (version 1.5.0) |
| Citation | Ribes et al., *J. Cheminform.* 18:30 (2026), doi 10.1186/s13321-025-01135-9. Data: doi 10.5281/zenodo.15797310 |
| License | MIT |
| Install | `bash tools/install.sh` |
| Required? | Required for component-level metrics; absent, they record null |

**It runs in its own virtual environment, at `tools/PROTAC-Splitter/.venv`.**
This is not tidiness. Its XGBoost edge-classifier was pickled under
`xgboost<3`, and loading it under the `xgboost>=3.2` this project needs for
aarch64 GPU support fails with `'XGBModel' object has no attribute
'feature_weights'`. The two pins cannot coexist in one interpreter, so
`src/metrics/_components.py` calls into that interpreter as a subprocess.

Its `model="heuristic"` strategy does load under our own xgboost, and it is
**not accurate enough to use**: on a VH032-based degrader it cut inside the E3
ligand, assigning the hydroxyproline and 4-methylthiazole to the linker and
calling only the acetyl-*tert*-leucine cap the E3 ligand. The `adaptive`
default, which escalates to the XGBoost classifier, gets the same molecule
right. That is why the isolated environment is worth its cost.

Its ~17 MB model downloads from the HuggingFace Hub into `tools/hf-cache` on
first use; `install.sh` warms it so the first metrics run does not.

When absent, these record null: `split_success_rate`, `warhead_usable_rate`,
`n_split_successfully`, `n_warheads_usable`, `warhead_*`,
`e3_recognizable_rate`, `e3_max_similarities`.

**Cost, measured 2026-10-19** on 1,011 uncached PROTAC-sized molecules (median
68 heavy atoms) on an otherwise idle 10-core Apple M-series laptop:

| | |
|---|---|
| Interpreter to ready | 32.6 s — 19.5 s library import, ~1.8 s model load, the rest the first molecule |
| Per molecule, marginal at n = 1,000 | **2.045 s**, with an order of magnitude of variance between molecules (0.46 s to 11 s) |
| Eight interpreters in parallel, 120 molecules | **0.483 s per molecule**, a 4.2x speedup |

So the fixed cost is about 21 s and inference dominates it a hundred to one.
Batching one invocation per call amortizes that 21 s to 1% at n = 1,000 and
there is nothing further to win there, which is why `decompose` runs a pool of
interpreters rather than a larger batch. The pool is sized from
`SLURM_CPUS_PER_TASK` and capped at 8; it uses `subprocess.Popen` with one
thread per worker to wait on the pipes, because `communicate` in a loop starts
every worker and then runs them one at a time — measured at 2.27 s per
molecule, slower than no pool at all.

**Its pickles were made with scikit-learn 1.7.2 and the environment resolves
1.9.1**, so every call prints `InconsistentVersionWarning` for `OneHotEncoder`,
`TruncatedSVD` and `FunctionTransformer`. The decompositions are sane — 0.98
split rate on real degraders, and `e3_recognizable_rate` 0.84 against a
whole-molecule ceiling of 0.84 — so the warning has no observed effect, but it
is unverified across the version gap and is the first thing to suspect if
component numbers move without a code change.

---

## E3-binder cores — required for `e3_recognizable_rate`

| | |
|---|---|
| What | four SMARTS, one per recognized E3-ligase-binder pharmacophore |
| Needed by | `e3_recognizable_rate` |
| Source | written here from the primary literature; each entry carries its citation in the file |
| Pinned to | `tools/data/e3_binder_cores.smarts`, committed; sha256 begins `0683aa17a4c7cd02` |
| Citation | Ito et al., *Science* 327:1345 (2010) and Fischer et al., *Nature* 512:49 (2014) for glutarimide; Buckley et al., *J. Am. Chem. Soc.* 134:4465 (2012) and Galdeano et al., *J. Med. Chem.* 57:8657 (2014) for hydroxyprolinamide; Vassilev et al., *Science* 303:844 (2004) for the nutlin imidazoline; Ohoka et al., *J. Biol. Chem.* 292:4556 (2017) for the AVPI mimetic |
| License | not applicable; four SMARTS strings written from published structures |
| Install | committed |
| Required? | Required for `e3_recognizable_rate`; it is an exact substructure test and has no fallback |

Each core was verified to match its family's reference ligand and no other
family's, and to match neither a kinase inhibitor nor aspirin. **On 500 real
TPD-DB degraders, 84.2% contain a listed core** — 319 glutarimide, 102
hydroxyprolinamide, no nutlin or AVPI match — so that is roughly the ceiling a
perfectly decomposed set of real degraders would score here. A degrader
recruiting DCAF15, DCAF16, KEAP1 or a ligase whose first ligand postdates the
file is counted as unrecognizable, which makes the rate a lower bound.

When absent: `e3_recognizable_rate` raises rather than recording null, because
a substructure test with no patterns would match nothing and report 0.0, which
is a number rather than an absence.

---

## MOSES MCF SMARTS — required for `filter_pass_rate`

| | |
|---|---|
| What | 22 SMARTS patterns for medicinal-chemistry filters |
| Needed by | `filter_pass_rate`, and `quality_filtered_top10_mean` through it |
| Source | https://raw.githubusercontent.com/molecularsets/moses/master/moses/metrics/mcf.csv |
| Pinned to | `tools/data/mcf.csv`, committed; sha256 begins `f4a2bfacb4cb8877` |
| Citation | Polykovskiy et al., *Front. Pharmacol.* 11:565644 (2020) |
| License | MIT (MOSES) |
| Install | committed; `install.sh` verifies the checksum |
| Required? | Required for `filter_pass_rate` |

Committed rather than downloaded, because it is 739 bytes of data and upstream
publishes no release tag for it. `install.sh` checksums it, so an upstream
change is noticed rather than silently altering a published number.

**It contains 22 SMARTS, not 29.** All 22 parse under RDKit.

Two deliberate differences from MOSES's own filter, so our number is not
compared to theirs by mistake:

- We apply **MCF and PAINS only**, which is what AGENTS.md defines. MOSES also
  requires every atom to be in an allowed element set and the molecule to be a
  single fragment.
- Our PAINS comes from **RDKit's `FilterCatalog`** (480 entries; Baell &
  Holloway, *J. Med. Chem.* 53:2719, 2010), not from MOSES's vendored
  `wehi_pains.csv`. Those are different sets.

---

## SA score — required, ships with RDKit but not in its API

| | |
|---|---|
| What | Ertl & Schuffenhauer synthetic accessibility score |
| Needed by | `sa_score_mean`, `sa_score_median`, `quality_filtered_top10_mean` |
| Source | RDKit Contrib: `$RDConfig.RDContribDir/SA_Score/sascorer.py` |
| Pinned to | whatever ships with the installed RDKit |
| Citation | Ertl & Schuffenhauer, *J. Cheminform.* 1:8 (2009) |
| License | BSD (RDKit) |
| Install | nothing to do; comes with RDKit |
| Required? | Required |

Recorded here because it is **not part of the RDKit library API**. It is a
Contrib script reached by appending `RDConfig.RDContribDir/SA_Score` to
`sys.path` and importing `sascorer`, which `src/metrics/_properties.py` does.
The path is an RDKit implementation detail and has moved before; if
`sa_score_*` ever starts failing after an RDKit upgrade, this is why.

---

## fcd — required for the headline unconditional metric

| | |
|---|---|
| What | Fréchet ChemNet Distance |
| Needed by | `fcd` |
| Source | PyPI: `fcd` |
| Pinned to | 1.2.2 |
| Citation | Preuer et al., *J. Chem. Inf. Model.* 58:1736 (2018) |
| License | LGPL |
| Install | `uv pip install fcd==1.2.2` |
| Required? | Required in practice. AGENTS.md calls `fcd` the headline number for unconditional generation, so a run without it has no headline result |

**It downloads nothing.** The ChemNet weights ship inside the wheel as
`fcd/ChemNet_v0.13_pretrained.pt` (5.6 MB), so there is no cache to redirect
and no first-use network call. An earlier note here claimed otherwise; it was
wrong.

Two things about how it is called, both load-bearing:

- `src/metrics/_unconditional.py` composes `get_predictions` and
  `calculate_frechet_distance` instead of calling `fcd.get_fcd`, because
  `get_fcd` does not expose `n_jobs` and so inherits `DataLoader(num_workers=1)`
  — a worker process for no gain. `n_jobs=0` is roughly forty times faster on a
  small sample.
- **Both sides need at least two molecules.** `np.cov` of a single row divides
  by `n - 1 == 0` and returns a 512x512 matrix of NaN, and
  `calculate_frechet_distance` hands that to `scipy.linalg.sqrtm` *before* its
  own finiteness check. `sqrtm` of a NaN matrix that size never finishes: the
  process sits at 100% CPU with no error. That was a real hang in the generate
  smoke test, whose briefly-trained model produced one valid molecule. The
  floor is enforced on our side and records a reason instead.

FCD compares two 512-dimensional Gaussians, so it is only meaningful once each
side has enough molecules to estimate a covariance. At AGENTS.md's N = 10,000
that is fine. Below a few hundred the number is dominated by the rank
deficiency of the covariance rather than by any property of the model, so treat
a small-sample `fcd` as a smoke signal and not a result.

---

## RetroTAC — required for whole-PROTAC synthesizability

| | |
|---|---|
| What | Route-derived synthesizability of a whole PROTAC, from SMILES, with no retrosynthesis planner at inference |
| Needed by | `retrotac_mean`, `retrotac_median`, and `quality_filtered_top10_mean` on a bifunctional dataset |
| Source | https://github.com/ribesstefano/RetroTAC |
| Pinned to | code at commit `5ba851656753542d4a7f23438c033af280db9935`; weights at the Hub repo `ailab-bio/RetroTAC` (27-member Caruana ensemble, RMSE 0.1320), revision `d4bed92aa9a73ee41af49da9f9bce4d1e026a079`, downloaded into `tools/hf-cache` on first use |
| Citation | Ribes, Zhu, Zhu, Mo, Hudec, Papadopoulos, Patronov & Mercado, arXiv:2610.13639 |
| License | MIT |
| Install | `bash tools/install.sh` |
| Required? | Required when `bifunctional: true`; absent, `retrotac_*` record null and the quality gate has no substitute for SA score |
| **Pending update** | **A newer retrained ensemble from the same authors is expected and this pin is not it.** Flagged 2026-12-18; re-checked on Hugging Face Hub on 2026-12-24 and `d4bed92aa9a73ee41af49da9f9bce4d1e026a079` remains the latest revision on `ailab-bio/RetroTAC`. When the new release lands, move together: `RETROTAC_HF_REPO` and `RETROTAC_HF_REVISION` in `src/metrics/_retrotac.py`, the `Pinned to` row above, `QUALITY_RETROTAC_MIN` in `src/metrics/_budget.py` (already uncalibrated against *this* pin, so it would be two models stale), and every committed `retrotac_*` figure, each of which measures whichever model produced it |

**Why it exists at all.** SA score reads a PROTAC's size as difficulty.
Measured here on 500 real TPD-DB degraders, median SA is 4.71 and **58.6% fail
`sa_score < 4.5`**, against 2.87 and 6.2% for drug-like ZINC. Those degraders
were synthesized and assayed, so at the whole-PROTAC level SA score rejects the
majority of chemistry that demonstrably exists. SA score remains correct for the
**decomposed warheads**, which are drug-sized, and for molecular glues.

**It runs in its own environment at `tools/RetroTAC/.venv`**, like
PROTAC-Splitter and for the same class of reason: RetroTAC pins
`python ==3.12.*` and `xgboost>=2.0,<3.0`, against this project's 3.13 and
`xgboost>=3.2`. `src/metrics/_retrotac.py` calls into that interpreter.

Two install notes, both found the hard way on macOS arm64:

- There is **no Python 3.12 on the dev machine**, so `install.sh` builds the
  env with conda when `python3.12` is absent. On a cluster with `uv`, `uv venv
  --python 3.12` is equivalent.
- The pip `xgboost` wheel links `@rpath/libomp.dylib` and looks for Homebrew's
  copy, which is not present. Without it **every** import fails, including the
  GNN-only path, which pulls xgboost transitively. `install.sh` installs
  `llvm-openmp` into the env prefix, where the dlopen search path finds it.

**Which model is installed.** The released final **GNN refit** (held-out R²
0.615, RMSE 0.140), which ships in the clone under `release/` as a 90.7 MiB
gzipped checkpoint, SHA-256 verified by `install.sh` against
`release/MANIFEST.txt` and unpacked to 105.8 MiB. The XGBoost and MLP refits are
unpacked too.

**The model this work uses is the published ensemble at `ailab-bio/RetroTAC`**,
a Caruana-weighted ensemble of 27 per-fold members (GNN 13, MLP 7, XGB 7)
selected by greedy forward selection over 5x5-CV fold models, **RMSE 0.1320**.
`src/metrics/_retrotac.py` loads it with
`RetroTAC.from_pretrained("ailab-bio/RetroTAC")`; the local `release/`
checkpoints are no longer read by any code path.

**Changed 2026-11-14** from the single GNN refit `gnn_20260828_182305_final`
(held-out R² 0.615, RMSE 0.140), which had been approved 2026-10-19 and which
is now one of the 13 GNN members the ensemble weights. Three things follow:

- **`QUALITY_RETROTAC_MIN = 0.30` is no longer calibrated.** It was set so that
  `retrotac >= 0.30` passed 94.0% of the 500 real TPD-DB degraders under the
  single GNN. Re-measure it on the ensemble before reporting a triage number.
- **The weights are pinned by revision** as of 2026-11-15, at
  `d4bed92aa9a73ee41af49da9f9bce4d1e026a079` (`RETROTAC_HF_REVISION` in
  `src/metrics/_retrotac.py`, passed through to `from_pretrained`). Without it
  `from_pretrained` resolves `main`, and an upstream re-push would move every
  `retrotac_*` number with nothing in a config or a log to show it.
- **First use downloads about 1.5 GB** into `tools/hf-cache`. The image build
  warms it, so only the native route has to; do that before the first job needs
  it rather than inside one.

Two properties of the score to know before reading one:

- **It is not clipped to [0, 1].** The authors treat an out-of-range value as a
  signal that the molecule is far from the training distribution, so nothing
  clips it. 11 of the 500 real degraders scored outside [0, 1].
- **The 0.7 threshold in the paper is a reporting convention, not a calibrated
  decision boundary**, and only 18.8% of real degraders reach it. The
  continuous score and its ranking are the primary output. The gate constant
  `QUALITY_RETROTAC_MIN` in `src/metrics/_budget.py` is therefore 0.30, chosen
  to admit ~94% of real degraders and so match what `sa_score < 4.5` admits of
  drug-like molecules. **Approved 2026-10-18.**

Measured cost: 12.2 s for 500 molecules, of which ~6 s is the one-off model
load, so ~12.5 ms per molecule after that. Everything goes over in one
subprocess call for that reason. Projected 2.2 min for 10,000 molecules and
6.3 min for three seeds. Taken on a machine with other load, so treat as an
upper bound.

When absent, these record null: `retrotac_mean`, `retrotac_median`, and the
bifunctional form of `quality_filtered_top10_mean`.

---

## AutoDock Vina and meeko — optional, not a plain install on aarch64

| | |
|---|---|
| What | Docking oracle |
| Needed by | `src/oracles/_vina.py`, when an experiment declares a docking oracle |
| Source | PyPI `vina`, `meeko`; conda-forge for aarch64 |
| Pinned to | not pinned |
| Citation | Eberhardt et al., *J. Chem. Inf. Model.* 61:3891 (2021) |
| License | Apache 2.0 |
| Install | `uv sync --extra docking` on x86; **conda-forge on aarch64** |
| Required? | Optional. No experiment declares a docking oracle yet |

`vina` publishes **no aarch64 wheel at any version**, so the `docking` extra
does not install on the cluster and the `pip` route will try to compile.
conda-forge has `linux-aarch64` builds.

---

## Batt-SLM repository assets — required for the battery program

| | |
|---|---|
| What | The battery source work's corpora, reference sets and property scripts: `Batt-SLM.smi`, `Batt-P30K.h5`, `KBS-409.csv`, `KBS-FP-174.smi`, `SolvFunc-87.csv`, `RX-392.csv` with `EA-Red.csv` and `IE-Ox.csv`, and the `chelation_propensity_index.py`, `redox_potential.py`, `redox_free_ener.py` and `filter_smiles.py` sources |
| Needed by | `scripts/battslm-create-dataset.py` and `scripts/battp30k-create-dataset.py`; the `S_f`, `S_r` and chelation terms of the battery objective; `KBS-FP-174.smi` is the reference set for the maximum-Tanimoto term |
| Source | https://github.com/Teoroo-CMC/Batt-SLM |
| Pinned to | `HEAD` for the files current at the tip; commit `f2fe0b0` for `KBS-409.csv` and `KBS-FP-174.smi`, which were deleted from the tip in `00ed98f` and exist only in history. `Batt-P30K.h5` is a Git LFS object, 183,771,012 bytes |
| Citation | the battery source work; SI at `manuscript/nn6c06255_si_001.pdf`, main text at research.chalmers.se/publication/553200 |
| License | as published by the upstream repository |
| Install | `python scripts/download_data.py --source battslm`; needs `git` and `git-lfs`, not HTTP, because one asset is an LFS object and two are read out of history |
| Required? | Required for every battery experiment. Absent, the two dataset builders have no input and the battery jobs have no corpus |

The fitted CPI coefficients are **also committed**, at
`tools/data/cpi_logistic_coefficients.txt` (405 bytes, provenance in
`cpi_logistic_PROVENANCE.json`), because `predict_cpi()` has an implementation
and no model without them and the funnel's chelation stage cannot be computed.

Four of the paper's five property datasets are **not in the public release** —
DC-200, DN-218, VISC-664 and MP-4K. `SolvFunc-87.csv` carries `DC_Pred` and
`DN_Pred`, which are *outputs* of the unreleased models rather than
measurements, and `KBS-409.csv` carries no property column, so neither is a
label source. `RX-392.csv` is the only released experimental label set. See
`AGENTS.md` § Status.

---

## PiNet2 — required for achieved dipole, not installed

| | |
|---|---|
| What | The electronic-property predictor the battery oracle's dipole and dielectric chain starts from |
| Needed by | measuring achieved dipole on generated molecules in `battery_conditional`; the `dielectric_constant` triage stage through the LF-MLR-DC-200 chain |
| Source | https://github.com/Teoroo-CMC/Batt-SLM — `Batt-P30K/build_pinet2.py` and `Batt-P30K/io/hdf5_gsds.py`, fetched by `--source battslm` |
| Pinned to | the loader scripts are pinned with the rest of the Batt-SLM assets; **no checkpoint and no package version is pinned**, because neither is installed |
| Citation | published PiNet2-P3 validation MAEs, SI Table S2: dipole 0.062 ± 0.002 D, HOMO 76.55 ± 1.74, LUMO 53.62 ± 3.36, EA 139.67 ± 6.46, IP 81.72 ± 4.36 meV |
| License | as published by the upstream repository |
| Install | **not installed.** Its aarch64 viability is unknown — see `experiments/battery_goal_directed/instructions.md:16` |
| Required? | Required for achieved-dipole measurement; absent, that measurement cannot be made. The loader is on disk, the model is not |

The dielectric constant is **not** reachable even with PiNet2: LF-MLR-DC-200's
fitted coefficients are published only in raster Figure S15, which is why
`_filters._BATTERY_STAGE_BLOCKERS` raises for that stage rather than
substituting a refit.

---

## ESM-2 — required for the `*_conditional_esm2` experiments, not installed

| | |
|---|---|
| What | Protein language model supplying the per-target condition vector that replaces the one-hot |
| Needed by | `protac_conditional_esm2` and `mg_conditional_esm2` |
| Source | `esm2_t33_650M_UR50D`, loaded through `transformers` |
| Pinned to | **not pinned.** When it is added it goes by revision under the `HF_HOME` → `tools/hf-cache/` pattern the other downloaded weights use |
| Citation | Lin et al., *Science* 379:1123 (2023) |
| License | MIT |
| Install | **not installed**, and no code reaches for it |
| Required? | Required for those two experiments, neither of which exists. Mean-pooled, 1,280 dimensions |

Specified in `AGENTS.md` § *Conditional, categorical labels*; neither
experiment directory exists and `condition_dim` is bound to the count of named
property columns by four validations, so this is a dependency of unwritten
code and is recorded here rather than installed.

---

## Jelfs cage precursor library — required for the organic cage prior

| | |
|---|---|
| What | 191 precursor SMILES, each marking its reactive sites with `[AsH2]` as a placeholder |
| Needed by | `scripts/cage-build-from-precursors.py`, which assembles them into `data/datasets/cage_organic/`. Nothing else |
| Source | Supporting Information of the paper below, file `cm8b03572_si_002.zip`, free of charge from the ACS website |
| On disk | **`tools/data/jelfs_cage_precursors.smi`**, vendored verbatim and committed. sha256 of the SI original `3523763f42bc2b648b2c500059d1057899961df665921c47ded83c121ea916d5` |
| Citation | **Turcani, L.; Greenaway, R. L.; Jelfs, K. E. "Machine Learning for Organic Cage Property Prediction", *Chem. Mater.* **2019**, *31* (3), 714–727. doi:10.1021/acs.chemmater.8b03572** |
| BibTeX key | `turcani2019cageml` |
| Required? | Required for the organic cage prior |

**CITE IT FOR THE PRECURSOR LIBRARY, AND FOR NOTHING ELSE.** What this repository
takes is the 191 precursor SMILES. What it does **not** take, and must not imply:

- their **63,472-cage database**, which is not in this SI;
- their **shape-persistence, cavity-size and symmetry models**, which are the
  paper's actual contribution;
- their **`create_structs.py`**, which targets the 2018 `stk` API
  (`stk.StructUnit`, `stk.CACHE_SETTINGS`) and does not run against current
  `stk`. It also builds PRECURSOR structures rather than cages — the assembly
  step is not in the SI. **It was read and deliberately not carried over**:
  vendoring dead code that cannot execute would be worse than recording what it
  did, which is what this entry does.

**Vendored on 2026-12-14 so the SI directory can be deleted.** The 191 SMILES
live at `tools/data/jelfs_cage_precursors.smi`, which is where this repository
keeps small externally sourced data files, and that path is the default for
`--precursors`. The file carries the citation in its own header, so provenance
travels with it if it is ever moved. Verified byte-identical to the SI copy once
the header is stripped, and the corpus rebuilt from it is identical: 6,018
cages, median 180 heavy atoms.

The [4+6] imine assembly in `cage-build-from-precursors.py` is this
repository's own: four tritopic vertices and six ditopic edges on a tetrahedron,
twelve imine condensations, written as a molecular graph.

**THE CAVEAT THE PAPER OBLIGES US TO CARRY.** Its central finding is that **most
hypothetical organic cages are not shape persistent** — they collapse, and a
collapsed cage has no intrinsic porosity. Shape persistence is a property of the
3D structure and cannot be read off a graph, so `cage_organic` is a corpus of
**constructible cage graphs, a majority of which would collapse if built**. For
a generative prior over topology that is arguably the right training signal; it
is not a set of usable cages and must not be described as one. The paper's own
models predict shape persistence from the precursors alone at up to 93%
accuracy, so filtering this corpus with them is the obvious next step.

**Why this route exists at all.** A precursor drawn in a paper's scheme is a
chemical fact, and a cage assembled from two of them is our own construction, so
nothing here depends on a licensed collection.

**What it measured, against the corpus it replaced.** 6,018 unique [4+6] imine
cages from 51 trialdehydes and 118 diamines, no failures. Heavy atoms: min 60,
median **180**, 99th percentile 340, max 436, and **54.5% reach the 172-atom
minimum of the real cage corpus against MCD's 1.20%**. That is the size-regime
problem AGENTS.md records as possibly fatal to the cage prior, and this corpus
does not have it.

---

## COD, the Crystallography Open Database — required for both cage corpora

| | |
|---|---|
| What | 535,080 experimental crystal structures: organic, inorganic and metal-organic, excluding biopolymers |
| Needed by | `scripts/cod-fetch-cages.py`, which feeds `scripts/cage-create-dataset.py`. Nothing else |
| Source | `https://www.crystallography.net/cod/`, REST API at `result.php?format=json&...` |
| License | **Public domain.** "All data on this site have been placed in the public domain by the contributors." Acknowledge the original depositors regardless |
| Install | No install. `python scripts/cod-fetch-cages.py --metal --output data/raw/cod_moc` |
| Required? | Required for the cage program; unused by the other four |

**It replaced MCD on 2026-12-14.** Do not add MCD or CSD-derived structures: we
have no licence for them. That rules out MCD, the 26,860-entry GNN expansion and
the 1,839-structure MOC subset together.

**Two things to know before running the fetcher.**

**COD silently ignores a volume bound in the query string.** `volmin=8000`
returns the unfiltered element match — measured, rows from 24 to 459,764 Å³.
`vmin` is recognized and returns nothing; `vol_min` and `volmin`+`volmax` error.
So the fetcher filters the rows it gets back, every one of which carries `vol`.
Do not reintroduce a server-side bound without checking that it bites.

**The payload is large and the service rate-limits.** With no server-side
filter, each metal query returns the whole element match: one Fe/N/C response
was **39 MB**, so a ten-metal sweep moves a few hundred megabytes of COD's
bandwidth. Two of the first seven probes were refused outright. The fetcher
sleeps between requests and retries with backoff; use `--count-only` while
deciding and run the sweep once.

**What it fetches is candidates, not cages.** COD has no "is a cage" field, so
the queries select on elements and cell volume, which also catches MOFs,
coordination polymers and large organometallics — in the metal case, the great
majority. The cage test is `cage-create-dataset.py`: one connected component, at
least two metal vertices, each at a coordination number its element supports.
Expect to discard most of the download.

**Coverage is thinner**, because many groups deposit elsewhere. Expect
materially fewer cages than the 1,839 of the subset we cannot use.

## Benchmark activity classifiers — required for three of the five benchmark tasks

| | |
|---|---|
| What | Three pickled scikit-learn classifiers: DRD2, JNK3 and GSK3β activity |
| Needed by | `rl_drd2`, `rl_jnk3`, `rl_gsk3b` and their samplers in `benchmark_sample_efficiency`. Nothing else |
| Lands at | `tools/pmo-oracles/{drd2,jnk3,gsk3b}.pkl` |
| Install | `bash tools/install.sh` |
| Required? | Required for those three tasks. Absent, the jobs fail at construction, which is correct: an RL campaign with no reward must not run |

**These are vendored artifacts, not fits of ours**, and they are the only
oracles in this repository that this repository did not train. They are what
TDC's `Oracle('DRD2')`, `Oracle('JNK3')` and `Oracle('GSK3B')` wrap; TDC is not
used here, so they are fetched from their original sources directly.

| Task | Source | Model | License |
|---|---|---|---|
| DRD2 | `MarcusOlivecrona/REINVENT`, `data/clf.pkl` | Gaussian-kernel SVM, C = 2⁷, γ = 2⁻⁶ | MIT |
| JNK3 | `wengong-jin/multiobj-rationale`, `data/jnk3/jnk3.pkl` | random forest | MIT |
| GSK3β | `wengong-jin/multiobj-rationale`, `data/gsk3/gsk3.pkl` | random forest | MIT |

Citations: Olivecrona et al., *J. Cheminform.* 9:48 (2017) for DRD2; Li et al.
(2018) for the JNK3 and GSK3β models, distributed with Jin et al., *Multi-
Objective Molecule Generation using Interpretable Substructures*, ICML 2020.
`gsk3.pkl` is renamed to `gsk3b.pkl` on download, so the file matches the task
name used throughout this repository; the installer records that it renamed it.

**THE FEATURIZATION IS PART OF THE DEPENDENCY.** A fingerprint that does not
match what a model was fitted on produces a job that runs and whose scores are
noise — there is nothing in a pickle to check it against. Read off each source's
own scoring code and verified on 2026-12-14:

| Task | RDKit call in the original | Our config |
|---|---|---|
| DRD2 | `GetMorganFingerprint(mol, 3, useCounts=True, useFeatures=True)`, folded `idx % 2048` | `radius: 3`, `use_counts: true`, **`use_features: true`** |
| JNK3, GSK3β | `GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)` | `radius: 2`, `use_counts: false` |

Two traps. **DRD2 is a *feature* fingerprint** — FCFP6, pharmacophoric atom
invariants — not FCFP4 and not ECFP6; `use_features` exists in `SklearnOracle`
for this model alone. **JNK3 and GSK3β are ECFP4, binary**, although MARS
(arXiv:2103.10432) and CombiMOTS both describe them as ECFP6; the code that
loads the pickles carries the comment `# use ECFP4`. RDKit's current
`rdFingerprintGenerator` path was checked to reproduce both original foldings
**bit-for-bit over 300 ZINC molecules**, so the modern API is not a source of
drift here.

Each returns `predict_proba(X)[:, 1]`, already a desirability in [0, 1], so none
declares a transform — and since 2026-11-15 a value outside [0, 1] from an
oracle with no transform raises, so a swapped artifact stops the job.

**Not installed, and the loading risk is unresolved.** These are scikit-learn
pickles written around 2019 and nothing has yet tried to open one under this
project's scikit-learn 1.6. Two outcomes: a loud unpickling error, which is
fine, or a model that loads and scores, which is the dangerous one, because a
mis-restored tree ensemble returns plausible probabilities. **So `install.sh`
checks behavior rather than merely checking the file exists.** Four assertions
per artifact, all of which need no data we do not have:

1. it unpickles, and exposes `predict_proba`;
2. `n_features_in_` is 2048, which catches a width mismatch before a job does;
3. every output lies in [0, 1];
4. scores over a seeded 200-molecule ZINC sample are **not degenerate** —
   more than one distinct value, and a standard deviation above zero. A tree
   ensemble restored wrongly enough to matter usually collapses to a constant.

For DRD2 there is a fifth, because its pharmacology is unambiguous enough to
assert on: a set of well-known D2 antagonists — haloperidol, risperidone,
clozapine, chlorpromazine, sulpiride — must score above the sample median.
JNK3 and GSK3β get no such check, because naming a handful of actives for a
kinase from memory is not evidence and a wrong list would be worse than no list.

**So the three artifacts are not equally guarded, and that asymmetry is the
honest state.** Assertions 1–4 catch a corrupt or mis-restored model; only DRD2
is checked for scoring the right chemistry highly. A separation test for the
other two needs their ExCAPE-DB actives, which is the same missing input as the
training sets below. A benchmark number from a classifier that failed any check
is not a number.

*Fallback, specified and not built:* if they will not load under any pinnable
scikit-learn in this environment, they move to their own interpreter at the
version that wrote them and are reached by subprocess — the pattern
PROTAC-Splitter and RetroTAC already use, and for the same reason. Refitting
them from ExCAPE-DB is **not** the fallback: it would make our numbers
incomparable to the published work these tasks exist to be compared against,
which is the entire reason for using standard tasks.

**The training sets are not here.** Each was fitted on an ExCAPE-DB subset that
is not redistributed with the artifact, so `surrogate_training_set` is unset for
all three jobs and `top100_outside_domain_rate` records a categorized null.
Obtaining them from ExCAPE-DB would restore that one metric.

---

## GuacaMol — required for two of the five benchmark tasks, not installed

| | |
|---|---|
| What | The GuacaMol benchmark suite; we use two of its goal-directed objectives |
| Needed by | `rl_sitagliptin_mpo`, `rl_deco_hop` and their samplers. Nothing else |
| Source | `https://github.com/BenevolentAI/guacamol`, on PyPI as `guacamol` |
| Citation | Brown et al., *J. Chem. Inf. Model.* 59:1096 (2019) |
| License | MIT |
| Install | `bash tools/install.sh` — into its own interpreter, see below |
| Required? | Required for those two tasks |

**It cannot be a project dependency, and that is a hard constraint rather than
a preference.** `guacamol` requires `rdkit-pypi`, which is a *different
distribution* of RDKit from the `rdkit` this project uses — installing both puts
two RDKits in one environment — and `rdkit-pypi` is unmaintained, with no wheels
for current macOS arm64. Adding it would break the "every dependency resolves on
all three architectures" guarantee. It also wants `FCD>=1.1` against our pinned
`fcd==1.2.2`. So it goes in `tools/guacamol/.venv`, like PROTAC-Splitter and
RetroTAC, and is reached by subprocess.

**What we use, exactly two objectives:**

- **Sitagliptin MPO** (`standard_benchmarks.sitagliptin_replacement`) — the
  geometric mean of ECFP4 Tanimoto to sitagliptin under a Gaussian at μ = 0, so
  dissimilarity is rewarded; logP and TPSA under Gaussians centered on
  sitagliptin's own values at σ 0.2 and 5; and an isomer term on the formula
  C₁₆H₁₅F₆N₅O. The hardest task in PMO.
- **Deco Hop** (`standard_benchmarks.decoration_hop`) — the **arithmetic** mean
  of a PHCO pharmacophore-fingerprint Tanimoto to the query under a clipped
  modifier, two SMARTS terms rewarding absence of the original decorations, and
  one rewarding presence of the original scaffold.

**Why the composite is computed upstream.** Deco Hop is an arithmetic mean while
`score_type: continuous` multiplies. Handing its four terms to our aggregator
would compute a geometric mean and call it Deco Hop, and the two diverge most
where a term is near zero, which is every molecule early in a run. So each task
arrives as **one** oracle returning the benchmark's own number in [0, 1], not as
several of our score components. Sitagliptin MPO is a geometric mean and would
survive decomposition; it is composed upstream anyway, for consistency.

**Not installed, and the bridge is not written.** `oracles.guacamol_bridge`,
which the two configs name as their `PythonOracle` target, does not exist. Both
jobs therefore fail when they start — `PythonOracle` imports its target at
construction — which is the correct failure for a campaign with no reward. The
PHCO fingerprint is slower than an ECFP by enough to matter over 10,000 calls;
the oracle cache absorbs it, since a hit is free and is not counted against the
budget.

---

## Saturn — required for the external benchmark baseline, not installed

**What it is.** A language-model molecular generative design framework built on
Mamba, aimed at sample-efficient de novo design. The second baseline arm
alongside REINVENT4: REINVENT4 answers whether a graph model matches a
SMILES-based one, Saturn answers whether it matches a *sample-efficient* one,
which is the sharper comparison for an oracle-budget claim.

**Who needs it.** `experiments/saturn_benchmark`, which mirrors
`benchmark_sample_efficiency` task for task, and nothing else. Nothing in `src/`
imports it and nothing is reachable from `submit.py`, exactly as for REINVENT4.
It used to be named as an arm of all four `<program>_goal_directed`
experiments; as of 2026-12-14 the external comparison is one experiment on five
standard tasks and the programs carry virtual screening alone.

**Source.** `https://github.com/schwallergroup/saturn`, default branch `master`,
pinned at commit `0aea0ea5532d953db85cee081d4a9b7be5fdccfc` (2026-11-21,
"update READMEs for paper revision"). **Apache 2.0** — the repository ships the
license text although GitHub does not classify it.

**Install.** Conda, not uv: `conda env create -f environment.yml` from the
clone, or its `setup.sh`. It deliberately pins one tested stack (PyTorch, CUDA,
Mamba) rather than tracking releases. Not added to `tools/install.sh` yet; see
the blockers below.

**Entry point and shape.** One command, `python saturn.py <config.json>`, with
`running_mode` selecting the phase: `distribution_learning` for a prior (or use
a bundled checkpoint), then `goal_directed_generation`, which loops sample →
score → filter → memory manipulation → update until the oracle budget is spent.
It writes `oracle_history.csv`, which is the per-call record our budget-indexed
metrics need, and `Oracle.budget_exceeded` is its own budget gate. Its oracle
layer is acknowledged in-source as derived from `reinvent-scoring`, so the
component shape is familiar.

**Two blockers, and the first may be fatal on Arrhenius.**

1. **Linux only, and almost certainly x86_64 only.** The README states Linux,
   tested on Ubuntu 20.04/24.04 and RHEL 9.4, Python 3.10, and a driver
   compatible with CUDA 11.3. It depends on `mamba-ssm` and `causal-conv1d`,
   whose installation is already the subject of its own issue thread, and which
   publish CUDA wheels for x86_64. **Arrhenius GPU nodes are aarch64**, so by
   AGENTS.md's "no architecture assumptions" rule this dependency may simply not
   be usable there, and it cannot run on the macOS laptop at all. Establish
   whether it builds on aarch64 BEFORE designing experiments around it.
2. **It has no external-oracle component, so a fair comparison needs a patch.**
   `oracles/utils.py::construct_oracle_component` is a hard-coded if/elif chain
   over component names — similarity, physchem, structural, synthesizability,
   docking, xTB — with no generic subprocess component. REINVENT4 needs no patch
   because its `ExternalProcess` component exists upstream; Saturn does. The
   patch is small (one `OracleComponent` subclass that shells out to our scorer,
   plus one `elif`), but it must live in this repository as a tracked diff
   applied at the pinned commit, or the fairness condition is unauditable.
   **Do not instead reimplement our objective in Saturn's configuration
   language**: a baseline scored by other code is not a comparison, which is the
   same rule the REINVENT4 entry below states.

## Reserved, not installed

These have entries so the inventory is complete and whoever adds them has
somewhere to put the pin.

| Tool | For | Status |
|---|---|---|
| **AiZynthFinder** | retrosynthetic accessibility; needs downloaded model files | Not installed, and **no code reaches for it**. Reserved |
| **RSE_Atlas** | ring-strain energies, implied by the Table S11 candidate comparison in `experiments/battery_goal_directed/instructions.md:75` | Not installed, and **no code reaches for it**. Reserved |
| **PubChem, OpenAlex, Semantic Scholar and PubMed APIs** | the literature-novelty stage of the battery funnel, same source | Not wired, and **no code reaches for them**. Reserved |

---

## REINVENT4 — required for the goal-directed baseline comparison

| | |
|---|---|
| What | The reference generative optimizer this work compares against |
| Needed by | `experiments/reinvent4_benchmark`, which mirrors `benchmark_sample_efficiency`. Nothing else |
| Source | https://github.com/MolecularAI/REINVENT4 |
| Pinned to | tag `v4.8`, commit `80a8d21aefd9c0d3ec806377522effb30cfca12a` |
| Citation | Loeffler et al., *J. Cheminform.* 16:20 (2024) |
| License | Apache-2.0 |
| Install | `bash tools/install.sh` |
| Required? | Required for the baseline comparison; absent, the mirror cannot run and no REINVENT number may be reported |

**Scope narrowed 2026-12-14.** This entry used to read "the six `reinvent_*`
jobs under `experiments/*_goal_directed/`", when every program specified a
REINVENT4 arm against its own surrogate. The comparison is now one experiment on
five standard tasks — see `experiments/benchmark_sample_efficiency` — and the
five programs carry virtual screening alone. The prior arms are gone with them:
distribution matching is reported as `fcd` against the test split and needs no
second model.

**Platform-gated, and this is not a defect in the installer.** REINVENT4 pins
`torch==2.12.0`, which publishes wheels for `manylinux_2_28_aarch64` and
`manylinux_2_28_x86_64` but none for macOS arm64. So it installs on the cluster
and `tools/install.sh` skips it with a message on the dev machine. It gets its
own virtual environment for the same reason PROTAC-Splitter and RetroTAC do:
its torch pin and ours cannot share an environment.

**The tag was wrong and the installer could never have worked.** It pinned
`v4.8.24`, which does not exist upstream; `git clone --branch v4.8.24` fails
with `Remote branch not found`. Upstream's tags stop at `v4.8`. Corrected here
and in `tools/install.sh`.

### What the source says, read at `v4.8`

Established by reading the repository rather than its documentation, because
the comparison is only worth running if both methods are scored by the same
code.

**Our oracle is registered as an `ExternalProcess` component.**
`reinvent_plugins/components/comp_external_process.py` takes `executable`,
`args` and `property`, passes the SMILES newline-separated on **stdin**, and
expects `{"version": 1, "payload": {"<property>": [scores]}}` on **stdout**. No
reimplementation of our objective in their configuration language is needed or
permitted: our scorer is the executable and our composite is the one property
it returns.

**Their aggregation is the identity for a single component, which is what makes
the comparison fair.** `reinvent/scoring/aggregators/means.py` normalizes the
weights before aggregating, so with one component the weight ratio is 1 and
both `arithmetic_mean` and `geometric_mean` return the component's own value.
Declare **one** component with **one** endpoint, weight 1, no `transform`
(transforms are `Optional` and skipped when absent, per
`reinvent/scoring/config.py`), and their scoring layer passes our number
through untouched. Prefer `arithmetic_mean`: the geometric path applies
`np.maximum(scores, 1e-8)`, so an exact zero comes out as 1e-8.

**It cannot be capped on molecules scored, and that is the asymmetry to
manage.** `reinvent/runmodes/RL/learning.py` runs `for step in
range(self.max_steps)` and the only early exit is `converged(mean_scores,
step)`, which receives the mean score and the step index and no molecule count.
So the budget is enforced on our side: our external scorer is the only code
that sees molecules, so it keeps the per-run counter of unique canonical
SMILES, writes the trajectory, and marks the 1,000 and 5,000 crossings. Set
`max_steps` so the budget is always reached first — at the default
`batch_size = 64`, 10,000 unique molecules needs at least 157 steps before
duplicates, so request several times that and truncate the trajectory at the
budget. `run_program.run_command` runs with `check=True`, so a
non-zero exit from our scorer aborts the whole run rather than ending it
cleanly.

**The diversity filter is off by default.** `reinvent/runmodes/RL/validation.py`
declares `diversity_filter: Optional[SectionDiversityFilter] = None`, so the
section is absent unless written. When present its defaults are
`bucket_size = 25`, `minscore = 0.4`, `minsimilarity = 0.4` and
`penalty_multiplier = 0.5`, and `type` is required. Both configurations are run
and both are reported, because this is the dominant lever on exactly the
diversity metrics we report.

**Its priors are not in the repository.** `configs/staged_learning.toml` points
at `priors/reinvent.prior`, and that directory does not exist in the clone;
upstream publishes the prior models on Zenodo at doi 10.5281/zenodo.15641296.
They are trained on drug-like space, which is not our corpus, so specialize one
onto the same task corpus we transfer onto with `run_type =
"transfer_learning"` (`configs/transfer_learning.toml`: `input_model_file`,
`smiles_file`, `validation_smiles_file`, `output_model_file`, `num_epochs`).
That training is not charged to the oracle budget, because ours is not either.

**One more difference, better stated than discovered.** Its
default learning strategy is DAP with `sigma = 128`; ours is BAR with
`sigma = 10` or `20`. These are different algorithms with a parameter of the
same name, and the numbers are not comparable as tuning effort.

**The comparison is not evidence until all six fairness conditions are met**,
which are listed in `experiments/*_goal_directed/instructions.md`: the pinned
version, a prior specialized on the same task corpus, matched tuning effort
with what each side received stated, the diversity filter both on and off with
both results reported, matched size constraints, the same scoring code through
a single component, and per-run budget accounting. A comparison failing any of
these is not a result, and the instructions say so.

## Reference, not a dependency

**Degrader property windows.** Hornberger & Araujo, "Physicochemical Property
Determinants of Oral Absorption for PROTAC Protein Degraders", *J. Med. Chem.*
(2023), doi 10.1021/acs.jmedchem.3c00740, derives limits from real degrader rat
PK: MW ≤ 950, cLogP 1–7, HBD ≤ 4 with unsatisfied HBD ≤ 2, HBA ≤ 15, TPSA ≤ 200
Å², rotatable bonds ≤ 14, aromatic rings ≤ 5.

This is **not** what `bRo5_pass_rate` computes. AGENTS.md defines that as a core
metric reported for every setting, small molecules included, so a
degrader-specific window would be the wrong rule there. Recorded as the
reference for degrader property windows if a PROTAC-specific metric is ever
added.
