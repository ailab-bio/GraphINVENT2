# Scripts

Standalone utilities for dataset preparation, checking and analysis. Everything
here runs from the repository root and none of it is imported by the package.
The tables below cover the whole directory.

**Data**

| Script | Purpose |
|---|---|
| `download_data.py` | fetch every raw source into `data/raw/`, checksummed and idempotent; writes the committed `MANIFEST.json` |
| `zinc-create-dataset.py` | build `data/datasets/zinc250k/`, the corpus all three priors train on |
| `tpddb-create-dataset.py` | build the degrader and glue corpora from TPDdb and AutoTPD+, plus the conditional variants |
| `battslm-create-dataset.py`, `battp30k-create-dataset.py` | build the two battery corpora, checking Batt-SLM's published selection criteria |
| `surfactant-create-dataset.py` | build the surfactant corpus from the in-house file, stripping counterions |
| `cod-fetch-cages.py`, `cage-create-dataset.py`, `cage-build-from-precursors.py` | fetch cage candidates from COD and convert them; the third assembles precursors instead |
| `tpddb-activity-labels.py` | build the activity label tables the surrogates are fitted on |

**Checks, run before something expensive**

| Script | Purpose |
|---|---|
| `check-experiments.py` | resolve every job config through the three-layer merge; report missing inputs, silently inherited parameters and stale checkpoints |
| `check-kekulization.py` | kekulize every built corpus and report what cannot be, before a preprocess job finds out 40 hours in |
| `scan_features.py` | report a corpus's feature vocabulary and `max_n_nodes` |
| `cluster_selftest.py` | check the whole stack on a new machine or node |
| `cluster_selftest.sbatch` | the same check as a GPU job |
| `cluster-env.sh` | check a cluster session: the `~/.bashrc` accounts and paths, and that the working directory is on project storage. **Source it, do not run it** |

**Cluster and jobs**

| Script | Purpose |
|---|---|
| `build-image.sbatch` | build one Apptainer image as a batch job; takes `gpu` or `cpu` and refuses to build the wrong architecture for the node it lands on |
| `download-data.sbatch` | fetch every raw source as a job on the `cpu` partition. Needs no image, so it can run before one is built |
| `build-corpora.sbatch` | build every corpus from those downloads and kekulize them all, on the `cpu` partition inside the x86-64 image. Preprocessing is not part of it |
| `render-sbatch.py` | render a job's `run.sbatch` without submitting it |
| `estimate-walltime.py` | derive a walltime for every job by RUN.md's procedure, and write it into each config |

**Models and results**

| Script | Purpose |
|---|---|
| `train-surrogate.py` | fit a scikit-learn surrogate from SMILES and labels, ready for the `sklearn` oracle |
| `screen-library.py` | the virtual screening baseline: spend an oracle budget on a declared library |
| `aggregate-seeds.py` | aggregate one experiment's per-seed metrics into `results/aggregate.json` and a report |
| `measure-mg-panel-separation.py` | measure how separable the glue conditional panel's classes are |
| `measure-corpus-sizes.py` | heavy-atom median and maximum for every built corpus, side by side; the cross-corpus check that caught AGENTS.md attributing the curated degrader corpus's figures to the combined one |

---

## Dataset feature scanning

### `scan_features.py`

Scans one or more SMILES files and reports the molecular feature vocabulary
(`atom_types`, `formal_charge`, `imp_H`, `max_n_nodes`) needed for preprocessing.

> **Note:** a normal preprocessing run detects these values itself, so this
> script is optional. Use it to inspect a vocabulary ahead of time, or to check
> that two datasets share a compatible feature space before transfer learning.

```bash
python scripts/scan_features.py --corpus path/to/train.smi path/to/valid.smi path/to/test.smi
```

Optional flags match the corresponding preprocessing parameters:

| Flag | Effect |
|------|--------|
| `--use_explicit_H` | Add explicit Hs before scanning atoms (use when `use_explicit_H: true`) |
| `--ignore_H` | Omit implicit H count report (use when `ignore_H: true`) |

---

## Dataset creation

### `tpddb-create-dataset.py`

Builds a dataset of targeted protein degraders from
[TPDdb](https://tpddb.idrblab.net), which publishes its release as static
tab-separated files, so the download needs no login or API key.

```bash
python scripts/tpddb-create-dataset.py \
    --modality both --n-molecules 10 --output data/datasets/tpddb_small/
```

Molecules are kept only if RDKit sanitizes them and they are a single fragment,
since the BFS/DFS decoding route cannot order a disconnected graph. Selection
is deterministic: candidates are sorted by heavy-atom count and then by
canonical SMILES, and the smallest are taken first. Preferring small molecules
matters more here than in most datasets, because a PROTAC routinely has 60 to
120 heavy atoms and GraphINVENT sizes its action-probability tensor and readout
MLPs from `max_n_nodes`, so cost grows steeply with the largest molecule in the
set. Each run writes a `PROVENANCE.json` recording the source URL, the
retrieval time, and a SHA-256 of every raw file, so two runs can be compared
rather than assumed identical.

---

## Surrogate models for goal-directed generation

### `train-surrogate.py`

Trains a random forest over Morgan fingerprints from a table of SMILES and
labels, and pickles it in the form the `sklearn` oracle loads. This is the
intended route to a target-specific objective: the model is trained on data you
supply, so its quality and provenance are yours to report.

```bash
python scripts/train-surrogate.py \
    --input data/assays/egfr.csv --smiles-column smiles --label-column pIC50 \
    --threshold 6.0 --split scaffold --output data/surrogates/egfr_rf.pkl
```

Passing `--threshold` binarises the label and trains a classifier, whose oracle
`output` is then `"proba"`; omitting it trains a regressor, whose `output` is
`"predict"` and which needs a transform to map its native scale onto a
desirability. The script prints the config block to paste into the `oracles`
section of a job, and the held-out metrics that say whether the model is worth
optimizing against at all. A surrogate that cannot predict its own test set
will still drive an RL run perfectly happily, producing molecules that score
well and mean nothing.

A random forest is the default partly because its per-tree spread is a free
uncertainty estimate, which is what the uncertainty modulation described in
`tutorials/goal_directed.md` consumes. The default scaffold split is
deliberately pessimistic relative to a random split, which on congeneric series
measures memorization.

---

## Cluster self-test

### `cluster_selftest.py`

Checks the stack end to end — interpreter and architecture, torch and CUDA,
RDKit, h5py on the configured data root, XGBoost, a GGNN forward and backward
pass, and one development job — stopping at the first failure and saying what to
do about it.

```bash
python scripts/cluster_selftest.py                 # here, whatever device exists
python scripts/cluster_selftest.py --require-cuda  # fail if no GPU is visible
```

### `cluster_selftest.sbatch`

The same check on a GPU node. The account is passed on the command line because
it is the one value that differs per person:

```bash
sbatch -A <your-project>-gpu scripts/cluster_selftest.sbatch
```
