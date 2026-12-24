"""
Trains a scikit-learn surrogate from SMILES and labels, ready for the sklearn oracle.

The goal-directed workflow expects the objective to be a model the user owns.
This produces one in the format `oracles.SklearnOracle` loads: a random forest
over Morgan fingerprints, pickled together with the featurisation settings it
was trained with.

A random forest is the default for a reason beyond convenience: its per-tree
predictions give an ensemble spread at no extra cost, which is what the
uncertainty-modulated RL described in `oracles._uncertainty` consumes. A single
model would score just as well and offer nothing to modulate with.

The held-out metrics printed at the end are the honest part of this script. A
surrogate that cannot predict its own test set will still happily drive an RL
run, producing molecules that score well and mean nothing, so the numbers are
printed prominently and a scaffold split is offered because a random split of
congeneric series flatters a model that has merely memorised scaffolds.

Input is a CSV or TSV with a SMILES column and a label column. Classification
labels may be 0/1 or a continuous activity thresholded with --threshold.

Usage:
    python scripts/train-surrogate.py \
        --input data/assays/egfr.csv --smiles-column smiles --label-column pIC50 \
        --threshold 6.0 --split scaffold --output data/surrogates/egfr_rf.pkl
"""

import argparse
import csv
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)


def read_table(
    path: Path, smiles_column: str, label_column: str, extra=(), optional=()
):
    """
    Read SMILES, labels and any extra columns from a CSV/TSV, in one pass.

    One pass is the point. The one-hot columns used to be read by a second
    `DictReader` over the same file, which indexed them by raw file row while
    the featurizer indexed them by position in the label-filtered `smiles`
    list. Any row with a blank label shifted every later molecule's assay
    context by one, silently, and a group column read the same way would have
    inherited it. Everything the fit needs now comes out of the same loop and
    the same skip.

    `extra` columns must exist; `optional` ones are read when the table has
    them and omitted from the result when it does not, which is how the noise
    floor gets a target column from the tables that carry one without
    breaking the fits whose tables have no target at all.
    """
    delimiter = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    smiles, labels = [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if reader.fieldnames is None:
            raise ValueError(f"{path} appears to be empty.")
        for column in (smiles_column, label_column, *extra):
            if column not in reader.fieldnames:
                raise ValueError(
                    f"Column '{column}' not in {path}; found {reader.fieldnames}."
                )
        # Deduplicated: a column named in both `extra` and `optional` would
        # otherwise be appended twice per row, so every value after the first
        # would belong to a different molecule than the index says.
        present = list(
            dict.fromkeys([*extra, *(c for c in optional if c in reader.fieldnames)])
        )
        extras: dict[str, list] = {name: [] for name in present}
        for row in reader:
            value = row[label_column]
            if value is None or value == "":
                continue
            smiles.append(row[smiles_column])
            labels.append(float(value))
            for name in present:
                extras[name].append(row.get(name, ""))
    return smiles, np.asarray(labels, dtype=float), extras


DESCRIPTORS = (
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "FractionCSP3",
    "HeavyAtomCount",
)


def featurize(
    smiles,
    radius: int,
    n_bits: int,
    counts: bool = False,
    categorical: dict | None = None,
    use_fingerprint: bool = True,
):
    """
    Morgan fingerprints, physicochemical descriptors and one-hot categoricals.

    Fingerprint bits alone were the whole feature set, which leaves out the
    block the experiment plan calls load-bearing: the descriptors that carry
    size and polarity, and the assay context. Pooling measurements across cell
    lines and ligases without telling the model which is which asks it to fit a
    label that means different things in different rows.

    `counts` uses the count fingerprint rather than the binary one. Two real
    degraders differing by one linker methylene score a binary Tanimoto of
    1.000 even at 65,536 bits, because they contain the same set of radius-2
    environments and differ only in their multiplicities; linker length is the
    most tuned variable in degrader chemistry.

    `categorical` is {column name: [value per row]}; each column becomes one
    indicator per observed value, with the vocabulary pickled alongside.

    `use_fingerprint=False` drops the fingerprint and leaves the descriptors
    and the indicators. That is not a cheaper model, it is the ABLATION: the
    descriptors carry size and polarity and nothing about substructure, so a
    fit that keeps its performance without the fingerprint was never reading
    chemistry. For a classifier whose classes differ in molecular weight the
    difference between the two is the whole question.
    """
    from rdkit.Chem import Descriptors

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    vocab = {}
    for name, values in (categorical or {}).items():
        vocab[name] = sorted({str(v).strip().lower() for v in values if str(v).strip()})

    rows, kept = [], []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            continue
        parts = []
        if use_fingerprint:
            if counts:
                fp = generator.GetCountFingerprintAsNumPy(mol)
            else:
                fp = generator.GetFingerprintAsNumPy(mol)
            parts.append(np.asarray(fp, dtype=np.float64))
        parts.append(
            np.asarray(
                [getattr(Descriptors, d)(mol) for d in DESCRIPTORS], dtype=np.float64
            )
        )
        for name, values in (categorical or {}).items():
            observed = str(values[i]).strip().lower()
            parts.append(
                np.asarray(
                    [1.0 if observed == v else 0.0 for v in vocab[name]],
                    dtype=np.float64,
                )
            )
        rows.append(np.concatenate(parts))
        kept.append(i)
    if not rows:
        raise ValueError("No parseable molecules in the input.")
    return np.vstack(rows), kept, vocab


def _warhead_key(smiles_list):
    """
    The Bemis-Murcko scaffold of each molecule's target-binding component.

    A whole-molecule scaffold of a PROTAC contains every ring system and is
    nearly unique per compound: measured on the curated degrader corpus, 14,406
    scaffolds over 21,429 molecules with 55% singletons, so grouping by it
    leaves near analogues on both sides and the split is a random one with
    extra steps.
    """
    repo = Path(__file__).resolve().parent.parent
    sys.path[:0] = [str(repo / "src")]
    from metrics._components import decompose, warhead_of

    print(
        "* Decomposing for a warhead_scaffold split (cached under tools/)", flush=True
    )
    keys = []
    for smi, fragments in zip(smiles_list, decompose(list(smiles_list))):
        warhead = warhead_of(fragments["poi"])[0] if fragments else None
        mol = Chem.MolFromSmiles(warhead) if warhead else None
        scaffold = None
        if mol is not None:
            try:
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(
                    mol=mol, includeChirality=False
                )
            except (ValueError, RuntimeError):
                scaffold = None
        # Its own group, so a molecule with no usable warhead cannot silently
        # join another warhead's group.
        keys.append(scaffold or f"__no_warhead__{smi}")
    return keys


GROUP_KINDS = ("scaffold", "warhead_scaffold", "poi", "compound", "series")
CV_MODES = ("none", "grouped")

# The measured noise floor of the degrader pDC50 labels: the pooled
# within-compound standard deviation across cell lines, over the compounds
# measured in more than one line. It caps what any model of this label can
# reach, so an R^2 is reported against this ceiling and not against 1.0.
# Derivation and the per-corpus numbers are in each surrogate's PERFORMANCE.md.


def label_noise_floor(labels, compound_keys):
    """
    Pooled within-compound SD, and the R^2 ceiling it implies.

    A compound measured in three cell lines carries three labels that the model
    sees as one feature vector plus an assay one-hot. The spread among them is
    irreducible for a model that does not know more than the context columns
    say, so it bounds achievable performance: R^2_max = 1 - (noise/total)^2.
    Returns (noise_sd, total_sd, r2_ceiling, n_compounds_with_replicates).

    `compound_keys` must identify the compound and the target. On a pooled
    multi-target table, keying on the compound alone pools a degrader's
    SMARCA2 and SMARCA4 potencies into one "replicate" group, so a real
    difference between two proteins is counted as assay noise and the ceiling
    comes out far too low -- measured at 0.410 instead of 0.774 on the pooled
    pDC50 table, which would have made a usable model look impossible.
    """
    by_compound = defaultdict(list)
    for key, value in zip(compound_keys, labels):
        by_compound[key].append(float(value))
    repeated = [v for v in by_compound.values() if len(v) > 1]
    total_sd = float(np.std(np.asarray(labels, dtype=float), ddof=1))
    if not repeated:
        return None, total_sd, None, 0
    # Pooled within-group variance, weighted by degrees of freedom.
    numerator = sum(np.var(np.asarray(v), ddof=1) * (len(v) - 1) for v in repeated)
    denominator = sum(len(v) - 1 for v in repeated)
    noise_sd = float(np.sqrt(numerator / denominator))
    ceiling = float(1.0 - (noise_sd / total_sd) ** 2) if total_sd > 0 else None
    return noise_sd, total_sd, ceiling, len(repeated)


def _spearman(truth, predictions):
    """
    Spearman's rho, with the UNDEFINED case told apart from a failure.

    A constant vector has no ranks to correlate, so rho is undefined rather
    than missing -- and scipy returns `nan` for it, which is also what the
    bare `except Exception` here returned for an import or runtime failure.
    The two were indistinguishable in every committed fold report: KRAS Dmax
    fold 2 holds out constant labels and printed as `nan` beside folds whose
    `nan` would have meant scipy was absent.

    Returns `(rho, reason)`. `reason` is None when rho is a number, and
    otherwise says which of the two happened, in the same
    one-null-one-reason form `src/metrics/_json.py` requires of a metric.
    """
    if len(truth) < 2:
        too_few = f"rho needs two held-out rows and this fold has {len(truth)}"
        return float("nan"), too_few
    if float(np.ptp(truth)) == 0.0:
        return float("nan"), "the held-out labels are constant, so their ranks are tied"
    if float(np.ptp(predictions)) == 0.0:
        return float("nan"), "the predictions are constant, so their ranks are tied"
    try:
        from scipy.stats import spearmanr

        rho = float(spearmanr(truth, predictions).statistic)
    except Exception as exc:  # scipy absent, or it raised on this input
        return float("nan"), f"spearmanr failed: {type(exc).__name__}: {exc}"
    if np.isnan(rho):
        return rho, "spearmanr returned nan on an input that is not constant"
    return rho, None


def rho_text(report):
    """`rho` for a one-line fold summary, saying `undefined` instead of `nan`."""
    if report["spearman_undefined"] is None:
        return f"rho {report['spearman']:+.3f}"
    return "rho undefined"


def regression_report(truth, predictions, train_labels):
    """
    The held-out numbers for one test set, against the mean-prediction baseline.

    `r2_train_mean` is the stated kill criterion -- variance explained against
    predicting the TRAINING mean, which is what a model at fit time could
    actually do. `r2_test_mean` is sklearn's `r2_score`, against the test mean,
    which no model can know. They differ by 0.075 on the SMARCA2 fit, so naming
    either one "the" held-out R^2 misreports whichever criterion is applied.
    """
    truth = np.asarray(truth, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    baseline = np.full_like(truth, float(np.mean(train_labels)))
    rmse = float(np.sqrt(np.mean((truth - predictions) ** 2)))
    rmse_baseline = float(np.sqrt(np.mean((truth - baseline) ** 2)))
    rho, rho_undefined = _spearman(truth, predictions)
    return {
        "n": int(len(truth)),
        "rmse": rmse,
        "rmse_baseline": rmse_baseline,
        "margin": rmse_baseline - rmse,
        "r2_train_mean": (
            float(1.0 - (rmse**2) / (rmse_baseline**2))
            if rmse_baseline > 0
            else float("nan")
        ),
        "r2_test_mean": float(r2_score(truth, predictions)),
        "spearman": rho,
        # None when `spearman` is a number; otherwise the reason it is not,
        # so a reader can tell an undefined rho from an uncomputed one.
        "spearman_undefined": rho_undefined,
        "mae": float(mean_absolute_error(truth, predictions)),
    }


def clustered_bootstrap_margin(truth, predictions, baseline, clusters, seed, n=2000):
    """
    Bootstrap interval for the RMSE margin, resampling COMPOUNDS not rows.

    The earlier interval resampled residual pairs independently, and said so in
    a comment: it does not correct for one compound appearing in several rows.
    On the SMARCA2 table 186 compounds supply 241 rows, so roughly 55 are
    repeated and an iid resample treats correlated rows as independent
    evidence, which makes the interval too narrow in the direction that matters
    -- the lower bound is the whole decision. Resampling whole compounds is the
    right unit: the cluster, not the measurement, is what was sampled.
    """
    truth = np.asarray(truth, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    by_cluster = defaultdict(list)
    for position, key in enumerate(clusters):
        by_cluster[key].append(position)
    blocks = [np.asarray(v) for v in by_cluster.values()]
    rng = np.random.default_rng(seed)
    margins = []
    for _ in range(n):
        pick = np.concatenate(
            [blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]
        )
        boot_rmse = float(np.sqrt(np.mean((truth[pick] - predictions[pick]) ** 2)))
        boot_base = float(np.sqrt(np.mean((truth[pick] - baseline[pick]) ** 2)))
        margins.append(boot_base - boot_rmse)
    lo, hi = (float(v) for v in np.percentile(margins, [2.5, 97.5]))
    return lo, hi, len(blocks)


def group_keys(smiles, kind: str, column=None):
    """
    One group key per molecule, for a grouped split or a grouped k-fold.

    The same vector serves both, which is why it lives here rather than inside
    `scaffold_split`: a held-out fifth and a held-out fold have to be grouped
    the same way or the two estimates are not of the same quantity.

      scaffold          whole-molecule Bemis-Murcko
      warhead_scaffold  Bemis-Murcko of the target-binding component
      compound          canonical SMILES, which groups the replicate rows of
                        one compound measured in several cell lines
      poi               the protein, as the connected component over shared
                        canonical symbols
      series            the value of --group-column verbatim, which for a
                        TPDdb table is the source publication

    `series` exists because a Bemis-Murcko scaffold does not separate a
    congeneric series: the members of one patent's SAR campaign differ at the
    periphery and so carry different Murcko scaffolds, which puts near
    analogues on both sides of a scaffold-grouped fold. Holding out a whole
    publication is the closest thing this data allows to asking whether the
    model works on chemistry it has not seen a relative of, and the gap
    between the two numbers is how much of a scaffold-grouped result was
    series memorization.

    The `poi` case is the one with a decision in it. A composite target such as
    `KRAS/CRAF` carries two symbols, so grouping on the string alone would put
    it in a different fold from plain `KRAS` and the model would see KRAS
    chemistry while "holding out" KRAS. Taking connected components over shared
    symbols makes the hold-out strict: no protein named in a test fold is named
    anywhere in the training folds. The cost is coarseness, since a chain of
    composites can merge two families into one group, so the component sizes
    are printed rather than left implicit.
    """
    if kind not in GROUP_KINDS:
        raise SystemExit(
            f"--group-by {kind} is not implemented; implemented kinds are "
            f"{', '.join(GROUP_KINDS)}."
        )
    if kind == "warhead_scaffold":
        return _warhead_key(smiles)
    if kind == "compound":
        keys = []
        for smi in smiles:
            mol = Chem.MolFromSmiles(smi) if smi else None
            keys.append(Chem.MolToSmiles(mol) if mol is not None else smi)
        return keys
    if kind == "series":
        if column is None:
            raise SystemExit(
                "--group-by series needs the column naming each molecule's "
                "series, which this table does not have. Pass --group-column "
                "with the name of a column holding it; for a TPDdb "
                "selectivity table that column is `source`."
            )
        keys = []
        for value in column:
            text = str(value).strip()
            if not text:
                raise SystemExit(
                    "A row has an empty series column. A fold cannot place it, "
                    "and giving it a group of its own would hold out nothing "
                    "identifiable."
                )
            keys.append(text)
        return keys
    if kind == "poi":
        if column is None:
            raise SystemExit(
                "--group-by poi needs the target column, which this table does "
                "not have. Rebuild the labels with "
                "`scripts/tpddb-activity-labels.py`, which writes a `poi` "
                "column, and pass --group-column if it is named something else."
            )
        parent: dict[str, str] = {}

        def find(symbol: str) -> str:
            parent.setdefault(symbol, symbol)
            while parent[symbol] != symbol:
                parent[symbol] = parent[parent[symbol]]
                symbol = parent[symbol]
            return symbol

        for value in column:
            symbols = [s for s in str(value).split(";") if s]
            for other in symbols[1:]:
                root_a, root_b = find(symbols[0]), find(other)
                if root_a != root_b:
                    parent[root_a] = root_b
        keys = []
        for value in column:
            symbols = [s for s in str(value).split(";") if s]
            if not symbols:
                raise SystemExit(
                    "A row has an empty target column. POI-grouped folds "
                    "cannot place it, and giving it a group of its own would "
                    "be a fold that holds out nothing identifiable."
                )
            keys.append(find(symbols[0]))
        return keys
    keys = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            keys.append(None)
            continue
        try:
            keys.append(
                MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            )
        except (ValueError, RuntimeError):
            keys.append(smi)
    return keys


def scaffold_split(smiles, test_fraction: float, seed: int, kind: str = "scaffold"):
    """
    Split by scaffold group, filling TRAIN first from the largest groups.

    The direction matters and was backwards: filling test first held out the
    dominant congeneric series and trained on the singleton tail, so the
    reported score was pessimistic for a reason that had nothing to do with
    generalization. `DataProcessor._assign_groups` fills train first and this
    now matches it, including the shuffle that stops equal-sized groups from
    being ordered by their scaffold string.

    `kind` is "scaffold" for a whole-molecule Bemis-Murcko split or
    "warhead_scaffold" for the target-binding component, which is the only one
    that means anything on a bifunctional corpus.
    """
    import random as _random

    keys = group_keys(smiles, kind)

    groups = defaultdict(list)
    for i, key in enumerate(keys):
        if key is not None:
            groups[key].append(i)

    ordered = sorted(groups.items(), key=lambda kv: kv[0])
    _random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda kv: -len(kv[1]))

    n_total = sum(len(g) for _, g in ordered)
    n_train_target = int(round((1.0 - test_fraction) * n_total))
    train_idx, test_idx = [], []
    for _, group in ordered:
        if len(train_idx) < n_train_target:
            train_idx.extend(group)
        else:
            test_idx.extend(group)

    # Whole groups are assigned, so a corpus with a few very large groups can
    # exhaust the training target before any group is left over. Reporting "no
    # held-out performance" without saying why is the failure this guards: the
    # kill criterion for the goal-directed arm is a held-out number.
    if not test_idx:
        raise SystemExit(
            f"The {kind} split put all {n_total} molecules in train and left "
            f"the test set empty: {len(ordered)} groups, the largest holding "
            f"{len(ordered[0][1])}.\nWhole groups are assigned, so a corpus "
            "this concentrated cannot be split this way. Use --split random "
            "and say so, or raise --test-fraction."
        )
    return sorted(train_idx), sorted(test_idx)


ESTIMATES = {
    "warhead_scaffold": "the error on novel molecules for a target the model "
    "has seen, which is what the reward does",
    "scaffold": "the error on a novel whole-molecule scaffold",
    "compound": "the error on a compound not measured in training, with its "
    "analogues possibly present",
    "poi": "the error for a target the model has NEVER seen; for an unseen POI "
    "the one-hot column is all zeros, so this estimate is honest and "
    "pessimistic",
    "series": "the error on a chemical series the model has never seen, with "
    "every molecule from the held-out publication absent from training. This "
    "is the strictest split this data supports and the only one a scaffold "
    "split's congeneric analogues cannot flatter",
}


def _threshold_table(
    out_of_fold, labels, clusters, target_precision: float = 0.90, seed: int = 1
):
    """
    Out-of-fold precision and recall against the score, on the right unit.

    `success_rate` counts the molecules scoring at or above a threshold, so
    that threshold is a claim about what a score MEANS and it cannot be
    chosen before the fit exists. Reading it off the shipped model is worse
    than arbitrary: the shipped model is refitted on all rows, so it scores
    its own training molecules near 0 and 1 and every threshold in between
    looks equally good. These numbers come from the grouped folds, where each
    molecule was scored by a model that did not see its group.

    Precision is reported twice and the second one is the estimate. Weighting
    by molecule treats every row as an independent observation, which on a
    grouped table it is not: `clusters` is the CV group, and the group is the
    independent unit by construction, since it is what a fold holds out. This
    is not a refinement. On the GSPT1 chemotype label every one of 225 source
    publications is single-class, 499 molecules called at 0.70 came from 17
    publications, and one patent was 48% of them, so the molecule-weighted
    precision of 0.926 was one patent's correctness repeated 240 times. The
    cluster-weighted figure is 0.706, with 5 of those 17 publications
    entirely misclassified, and the clustered interval is [0.66, 1.00]
    against [0.90, 0.95] per molecule -- not a wider estimate of the same
    thing, but an interval for a sample size the data has.

    `clustered_bootstrap_margin` does this for the regression path, for a far
    milder version of the same problem. This function did not, and shipped a
    "nine in ten" claim in three configs on the strength of it.

    Recall stays molecule-weighted and stays beside precision rather than
    being chosen on: an RL campaign generating fresh molecules does not care
    how many good ones it missed.
    """
    scored = ~np.isnan(out_of_fold)
    probabilities, truth = out_of_fold[scored], np.asarray(labels)[scored]
    keys = np.asarray([str(c) for c in clusters])[scored]
    if truth.sum() == 0 or truth.sum() == len(truth):
        return None
    rng = np.random.default_rng(seed)
    table, chosen = [], None
    for threshold in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        called = probabilities >= threshold
        n_called = int(called.sum())
        precision = float(truth[called].mean()) if n_called else float("nan")
        recall = float(called[truth == 1].mean())
        # One vote per cluster, and a bootstrap that resamples clusters rather
        # than rows. With few clusters the interval is wide, which is the
        # point: it is wide because the evidence is thin.
        by_cluster = {
            key: np.flatnonzero(called & (keys == key)) for key in np.unique(keys)
        }
        present = [key for key, rows in by_cluster.items() if len(rows)]
        per_cluster = [float(truth[by_cluster[key]].mean()) for key in present]
        clustered = float(np.mean(per_cluster)) if present else float("nan")
        if present:
            # The resampled statistic must be the same quantity as the point
            # estimate: the unweighted mean of the drawn clusters' own
            # precisions. Pooling the drawn clusters' rows and taking one mean
            # over them instead gives a molecule-weighted figure, which is an
            # interval for a different quantity -- on the descriptors-only
            # ablation it put the interval [0.455, 0.899] around a point
            # estimate of 0.405, outside its own interval.
            votes = np.asarray(per_cluster)
            draws = [
                float(votes[rng.integers(0, len(votes), len(votes))].mean())
                for _ in range(2000)
            ]
            low, high = (float(v) for v in np.percentile(draws, [2.5, 97.5]))
        else:
            low, high = float("nan"), float("nan")
        table.append(
            {
                "threshold": threshold,
                "n_called": n_called,
                "n_clusters_called": len(present),
                "n_clusters_all_wrong": sum(1 for v in per_cluster if v == 0.0),
                "precision": precision,
                "precision_clustered": clustered,
                "precision_ci": [low, high],
                "recall": recall,
            }
        )
        # Chosen on the CLUSTERED figure. Against the molecule-weighted one,
        # 0.70 looked like "the lowest threshold reaching 90% precision"; on
        # the real unit nothing on this label reaches it at all.
        if chosen is None and present and clustered >= target_precision:
            chosen = threshold
    print(
        f"* Out-of-fold threshold table over {len(truth)} molecules "
        f"({int(truth.sum())} positive) in {len(set(keys))} groups. Read "
        "success_threshold off this, not off the shipped model, which was "
        "refitted on all rows.",
        flush=True,
    )
    print(
        "    thresh  called  groups  per-mol  per-group  95% CI on per-group"
        "    groups all wrong",
        flush=True,
    )
    for row in table:
        mark = (
            f"  <- lowest reaching {target_precision:.2f} per group"
            if (chosen is not None and row["threshold"] == chosen)
            else ""
        )
        low, high = row["precision_ci"]
        print(
            f"     {row['threshold']:.2f}  {row['n_called']:6d}  "
            f"{row['n_clusters_called']:6d}   {row['precision']:.3f}     "
            f"{row['precision_clustered']:.3f}     [{low:.3f}, {high:.3f}]"
            f"        {row['n_clusters_all_wrong']:3d} of "
            f"{row['n_clusters_called']:<4d}{mark}",
            flush=True,
        )
    print(
        "  PER-GROUP IS THE ESTIMATE. A group is what a fold holds out, so it "
        "is the independent unit; per-molecule precision counts one group's "
        "molecules as that many observations.",
        flush=True,
    )
    if chosen is None:
        print(
            f"    NO threshold reaches per-group precision "
            f"{target_precision:.2f} out of fold, so no threshold is derived "
            "here. A success_threshold set in a config is then a stated "
            "choice, and whatever is written beside it must quote the "
            "per-group number and its interval rather than the per-molecule "
            "one.",
            flush=True,
        )
    return {"target_precision": target_precision, "chosen": chosen, "rows": table}


def run_grouped_cv(
    args,
    features,
    labels,
    kept_smiles,
    extras,
    is_classification: bool,
    model_cls,
    r2_ceiling,
    eval_mask=None,
):
    """
    Grouped k-fold, reported with what it estimates and kept as an ensemble.

    Two things come out of this and they are not the same thing. The reported
    numbers are a generalization estimate, labeled with the quantity they
    estimate, because a warhead-scaffold-grouped error and a POI-grouped error
    answer different questions and a single "held-out R^2" hides which was
    asked. The fold MODELS are the reward-hacking detector: their per-molecule
    disagreement is evidence that RL has driven a molecule outside the data,
    which the spread across one forest's trees cannot show, since those trees
    saw the same rows.
    """
    from sklearn.model_selection import GroupKFold

    keys = group_keys(
        kept_smiles,
        args.group_by,
        column=(
            extras.get(args.group_column)
            if args.group_by in ("poi", "series")
            else None
        ),
    )
    # A molecule the grouping could not place gets its own group rather than a
    # shared None group, which would be a fold holding out an arbitrary mixture.
    keys = [k if k else f"__ungrouped__{i}" for i, k in enumerate(keys)]
    n_groups = len(set(keys))
    folds = min(args.folds, n_groups)
    if folds < 2:
        raise SystemExit(
            f"--group-by {args.group_by} produced {n_groups} group(s) over "
            f"{len(keys)} rows, so there is nothing to hold out. A grouped "
            "k-fold needs at least two groups; pick a different grouping or "
            "drop --cv grouped and say in the write-up that no grouped "
            "estimate exists for this table."
        )
    if folds < args.folds:
        print(
            f"* Only {n_groups} groups, so {folds} folds rather than {args.folds}",
            flush=True,
        )

    sizes = sorted(Counter(keys).values(), reverse=True)
    print(
        f"* {folds}-fold CV grouped by {args.group_by}: {n_groups} groups over "
        f"{len(keys)} rows, largest {sizes[0]}, median {sizes[len(sizes) // 2]}",
        flush=True,
    )
    print(f"  this estimates {ESTIMATES[args.group_by]}", flush=True)

    fold_models, rows, per_group = [], [], defaultdict(list)
    # Out-of-fold probabilities, one per row, each from the fold model that
    # did not see that row's group. For a classifier these are what a
    # threshold has to be chosen on: the all-rows refit scores its own
    # training molecules near 0 and 1, so a threshold read off it is a
    # threshold on memorization.
    out_of_fold = np.full(len(labels), np.nan)
    splitter = GroupKFold(n_splits=folds)
    for number, (train_idx, test_idx) in enumerate(
        splitter.split(features, labels, groups=keys), start=1
    ):
        fold = model_cls(
            n_estimators=args.n_estimators, random_state=args.seed, n_jobs=-1
        )
        fold.fit(features[train_idx], labels[train_idx])
        fold_models.append(fold)
        held_out = sorted({keys[i] for i in test_idx})
        # The guarantee the whole scheme rests on, asserted rather than assumed.
        leaked = {keys[i] for i in train_idx} & set(held_out)
        if leaked:
            raise SystemExit(
                f"Fold {number} has {len(leaked)} group(s) on both sides of the "
                f"split, so it holds out nothing: {sorted(leaked)[:5]}. That is "
                "a bug in the grouping, not a result."
            )
        # When `--augment-unspecified` duplicated training rows, evaluate the
        # held-out fold on ONE row per original measurement -- the `unspecified`
        # inference view -- so metrics reflect actual RL inference without
        # double-counting molecules or mixing cell-line-known rows into the score.
        eval_test_idx = (
            np.asarray([i for i in test_idx if eval_mask[i]], dtype=int)
            if eval_mask is not None
            else test_idx
        )
        eval_train_idx = (
            np.asarray([i for i in train_idx if eval_mask[i]], dtype=int)
            if eval_mask is not None
            else train_idx
        )
        if is_classification:
            probabilities = fold.predict_proba(features[eval_test_idx])[:, 1]
            auc = (
                float(roc_auc_score(labels[eval_test_idx], probabilities))
                if len(set(labels[eval_test_idx])) > 1
                else float("nan")
            )
            out_of_fold[eval_test_idx] = probabilities
            report = {"n": int(len(eval_test_idx)), "roc_auc": auc}
            print(
                f"  fold {number}: n={report['n']:5d}  ROC-AUC {auc:.3f}  "
                f"({len(held_out)} groups held out)",
                flush=True,
            )
        else:
            predictions = fold.predict(features[eval_test_idx])
            report = regression_report(
                labels[eval_test_idx], predictions, labels[eval_train_idx]
            )
            print(
                f"  fold {number}: n={report['n']:5d}  RMSE {report['rmse']:.3f} "
                f"(baseline {report['rmse_baseline']:.3f})  "
                f"R^2 {report['r2_train_mean']:+.3f}  "
                f"{rho_text(report)}  "
                f"({len(held_out)} groups held out)",
                flush=True,
            )
            for i, prediction in zip(eval_test_idx, predictions):
                per_group[str(extras.get(args.group_column, keys)[i])].append(
                    (float(labels[i]), float(prediction))
                )
        report["groups_held_out"] = len(held_out)
        rows.append(report)

    summary = {
        "scheme": f"{folds}-fold GroupKFold",
        "group_by": args.group_by,
        "estimates": ESTIMATES[args.group_by],
        "n_groups": n_groups,
        "n_rows": len(keys),
        "folds": rows,
    }

    if is_classification:
        aucs = [r["roc_auc"] for r in rows if not np.isnan(r["roc_auc"])]
        summary["roc_auc_mean"] = float(np.mean(aucs)) if aucs else None
        summary["roc_auc_sd"] = float(np.std(aucs, ddof=1)) if len(aucs) > 1 else None
        if aucs:
            print(
                f"  across folds: ROC-AUC {summary['roc_auc_mean']:.3f} "
                f"({summary['roc_auc_sd']:.3f} SD) against 0.500 for the "
                f"majority class; worst fold {min(aucs):.3f}",
                flush=True,
            )
        # `keys` is the CV group, which is the independent unit: it is what
        # a fold holds out, so precision has to be weighted on it.
        summary["out_of_fold_thresholds"] = _threshold_table(
            out_of_fold, labels, keys, seed=args.seed
        )

    if not is_classification:
        for field in ("rmse", "rmse_baseline", "margin", "r2_train_mean", "spearman"):
            values = [r[field] for r in rows if not np.isnan(r[field])]
            summary[f"{field}_mean"] = float(np.mean(values)) if values else None
            # Sample SD. Five folds is a small n and a population SD would
            # understate the spread by about 10% at that size.
            summary[f"{field}_sd"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else None
            )
        # `spearman_mean` is taken over the folds where rho is defined, and a
        # mean over three of five folds is a different quantity from a mean
        # over five. Say how many were dropped and why, rather than letting
        # the nan-filter above do it silently.
        undefined = [r["spearman_undefined"] for r in rows if r["spearman_undefined"]]
        summary["spearman_undefined_folds"] = len(undefined)
        summary["spearman_undefined_reasons"] = sorted(set(undefined))
        for reason in sorted(set(undefined)):
            print(
                f"  rho is undefined on "
                f"{sum(1 for u in undefined if u == reason)} of {len(rows)} "
                f"folds: {reason}",
                flush=True,
            )
        print(
            f"  across folds: RMSE {summary['rmse_mean']:.3f} "
            f"({summary['rmse_sd']:.3f})   "
            f"margin {summary['margin_mean']:.3f} ({summary['margin_sd']:.3f})   "
            f"R^2 {summary['r2_train_mean_mean']:+.3f} "
            f"({summary['r2_train_mean_sd']:.3f})",
            flush=True,
        )
        beaten = sum(1 for r in rows if r["rmse"] < r["rmse_baseline"])
        print(
            f"  folds beating the mean-prediction baseline: {beaten} of "
            f"{len(rows)}"
            + (
                ""
                if beaten == len(rows)
                else "   <- a fold that does not beat its baseline is a FAILED "
                "FIT on that fold and is reported as one, not averaged away"
            ),
            flush=True,
        )
        if r2_ceiling is not None and summary["r2_train_mean_mean"] is not None:
            summary["r2_ceiling"] = r2_ceiling
            mean_r2 = summary["r2_train_mean_mean"]
            if r2_ceiling <= 0:
                # noise_sd == total_sd: the label is all noise and no model of
                # it can explain anything. A fraction of zero is undefined, so
                # it is said rather than divided.
                print(
                    "  the label-noise ceiling is zero or below, so this label "
                    "carries no explainable variance and no fraction of it is "
                    "defined",
                    flush=True,
                )
                summary["fraction_of_achievable"] = None
            elif mean_r2 < 0:
                # A negative mean R^2 is worse than predicting the training
                # mean. Printing it as a percentage of the achievable variance
                # read as "-20% of achievable" -- a fraction of a quantity it
                # does not have any of.
                print(
                    f"  the {r2_ceiling:.3f} label-noise ceiling is not the "
                    f"binding constraint here: a mean R^2 of {mean_r2:.3f} is "
                    "below zero, so the fit does not beat predicting the "
                    "training mean and explains none of the achievable variance",
                    flush=True,
                )
                summary["fraction_of_achievable"] = None
            else:
                fraction = mean_r2 / r2_ceiling
                print(
                    f"  against the {r2_ceiling:.3f} label-noise ceiling, that "
                    f"is {fraction:.0%} of the achievable variance",
                    flush=True,
                )
                if fraction > 1.0:
                    # Exceeding the ceiling is not a better-than-perfect fit:
                    # it means the ceiling is underestimated. The within-group
                    # SD underestimates independent assay error on a bounded,
                    # saturating label like Dmax, where many replicates sit at
                    # the same clipped value and agree for that reason rather
                    # than because the assay is precise.
                    print(
                        "  a fraction above 100% means the CEILING is wrong, "
                        "not that the fit beat it: on a bounded saturating "
                        "label the within-group SD understates assay error, so "
                        "read this fit against the fold spread instead",
                        flush=True,
                    )
                summary["fraction_of_achievable"] = float(fraction)

        # Per-TARGET performance, because a pooled R^2 can look healthy while
        # one target sits at zero -- AGENTS.md asks for this alongside the
        # overall number, and it matters MOST for the warhead-scaffold scheme,
        # which is the one the reward runs under. The condition is whether
        # there is a target column to key on, not which scheme is in use: with
        # one, `per_group` is per TARGET and holds a useful 18 rows; without
        # one it falls back to the grouping key, and on a scaffold grouping
        # that is hundreds of n=1 RMSEs that bury the fold summary above.
        per_target = args.group_column in extras
        if len(per_group) > 1 and (per_target or args.group_by == "poi"):
            label = args.group_column if per_target else "group"
            print(
                f"  per {label}, pooled over the folds that held it out:",
                flush=True,
            )
            summary["per_group"] = {}
            for name, pairs in sorted(per_group.items(), key=lambda kv: -len(kv[1])):
                truth = np.asarray([p for p, _ in pairs])
                predicted = np.asarray([q for _, q in pairs])
                rmse = float(np.sqrt(np.mean((truth - predicted) ** 2)))
                spread = float(np.std(truth, ddof=1)) if len(truth) > 1 else None
                # R^2 WITHIN this target: the error against predicting this
                # target's own held-out mean, not the pooled mean. It is the
                # number a single-target campaign lives on, because the POI is
                # fixed for the whole campaign and the reward only ever has to
                # rank molecules against each other at that one target. The
                # pooled R^2 above is a different and easier quantity: much of
                # it is between-target variance -- knowing that degraders of
                # one protein are more potent than degraders of another -- and
                # none of that helps inside a campaign.
                within = (
                    float(1.0 - (rmse / spread) ** 2) if spread and spread > 0 else None
                )
                summary["per_group"][name] = {
                    "n": len(pairs),
                    "rmse": rmse,
                    "label_sd": spread,
                    "r2_within_target": within,
                }
                flag = ""
                if within is not None and within <= 0.0:
                    flag = "  <- no better than this target's own mean"
                print(
                    f"    {name:22s} n={len(pairs):5d}  RMSE {rmse:.3f}"
                    + (f"  label SD {spread:.3f}" if spread else "")
                    + (f"  R^2_within {within:+.3f}" if within is not None else "")
                    + flag,
                    flush=True,
                )
            usable = [
                v["r2_within_target"]
                for v in summary["per_group"].values()
                if v["r2_within_target"] is not None
            ]
            if usable:
                print(
                    f"  R^2 within target: median {np.median(usable):+.3f} over "
                    f"{len(usable)} targets, {sum(1 for v in usable if v <= 0)} "
                    "of them no better than their own mean. A pooled R^2 can "
                    "look healthy while a target sits at zero, so this line is "
                    "the one to read before using the fit as a single-target "
                    "reward.",
                    flush=True,
                )
    else:
        values = [r["roc_auc"] for r in rows if not np.isnan(r["roc_auc"])]
        summary["roc_auc_mean"] = float(np.mean(values)) if values else None
        summary["roc_auc_sd"] = (
            float(np.std(values, ddof=1)) if len(values) > 1 else None
        )

    return fold_models, summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument("--label-column", default="label")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Binarise the label at this value. Omit to train a regressor.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument(
        "--features",
        choices=("fingerprint_and_descriptors", "descriptors"),
        default="fingerprint_and_descriptors",
        help="descriptors drops the Morgan fingerprint and fits on the "
        f"{len(DESCRIPTORS)} physicochemical descriptors and the assay "
        "indicators alone. It is the ablation that says whether a fit read "
        "chemistry or only size and polarity, and it is never a reward: two "
        "classes that differ in molecular weight are separable by a model "
        "that knows no substructure at all.",
    )
    parser.add_argument("--n-bits", type=int, default=2048)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument(
        "--model-type",
        choices=("rf", "et"),
        default="rf",
        help="Tree ensemble family: 'rf' (RandomForest, default for optimization "
        "surrogates) or 'et' (ExtraTrees, used for independent evaluation "
        "surrogates so optimization and evaluation use distinct learners).",
    )
    parser.add_argument(
        "--split",
        choices=["scaffold", "warhead_scaffold", "random"],
        default="scaffold",
        help="Scaffold splitting gives a more honest estimate for congeneric "
        "data. Use warhead_scaffold for a bifunctional corpus, where a "
        "whole-molecule scaffold is nearly unique per compound and the "
        "split degenerates into a random one.",
    )
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--cv",
        choices=list(CV_MODES),
        default="none",
        help="grouped runs a grouped k-fold in addition to the single held-out "
        "split, reports the across-fold spread, and keeps the fold models in "
        "the pickle. Those fold models are the ensemble-disagreement "
        "reward-hacking detector: disagreement between models fitted on "
        "different data is evidence of extrapolation, which the spread across "
        "the trees of one forest is not.",
    )
    parser.add_argument(
        "--group-by",
        choices=list(GROUP_KINDS),
        default="warhead_scaffold",
        help="what a fold holds out. warhead_scaffold estimates the error on "
        "novel molecules for a target the model has seen, which is what the "
        "reward actually does. poi estimates the error for a target it has "
        "never seen, which is what a held-out-target experiment needs. The two "
        "are different quantities and both are labeled with what they estimate. "
        "series holds out a whole --group-column value, which for a TPDdb "
        "table is one source publication, and is the only one of the three a "
        "congeneric series cannot leak across.",
    )
    parser.add_argument(
        "--group-column",
        default="poi",
        help="the column holding the canonical target symbols, for --group-by poi",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--no-store-folds",
        action="store_true",
        help="compute the grouped-CV numbers but keep the fold models out of "
        "the pickle. The fold models exist to give an oracle its "
        "per-molecule disagreement signal, and they multiply the artifact's "
        "size by the fold count: the pooled pDC50 fit is 123 MB with them and "
        "20 MB without. A fit that is reported rather than used as a reward "
        "needs the numbers, which go in the log, and not the models.",
    )
    parser.add_argument(
        "--count-fingerprint",
        action="store_true",
        help="use the count fingerprint rather than the binary one, which is "
        "the only form that can distinguish linker homologues",
    )
    parser.add_argument(
        "--categorical",
        action="append",
        default=[],
        metavar="COLUMN",
        help="a column to one-hot encode, e.g. --categorical cell_line "
        "--categorical ligase. Repeatable. Pooling across assay contexts "
        "without telling the model which is which fits a label that means "
        "different things in different rows.",
    )
    parser.add_argument(
        "--augment-unspecified",
        action="append",
        default=[],
        metavar="COLUMN",
        help="duplicate every row whose COLUMN is specified, with a copy whose "
        "COLUMN reads 'unspecified'. Repeatable. A generated molecule has no "
        "assay context, so inference has to fill the indicator block with "
        "something; without this the only thing it can fill it with is the "
        "modal training value, and every generated molecule is then scored as "
        "though it had been assayed in that one cell line. Training on both "
        "readings of each measurement makes 'unspecified' a value the model "
        "has actually seen, so scoring without a cell line is a prediction "
        "rather than an extrapolation.",
    )
    args = parser.parse_args()

    RDLogger.DisableLog("rdApp.*")

    # The group column is read whenever the table has one, not only when POI
    # grouping asks for it: the label noise floor keys replicates on
    # (compound, target), and requesting the column only for `--group-by poi`
    # silently degraded that key to compound alone for every other scheme. On
    # the pooled table that reported the achievable R^2 ceiling as 0.410 when
    # it is 0.755, because one compound measured against two proteins became
    # its own replicate pair.
    wanted = list(dict.fromkeys(args.categorical))
    if args.cv == "grouped" and args.group_by in ("poi", "series"):
        wanted = list(dict.fromkeys([*wanted, args.group_column]))
    try:
        smiles, labels, extras = read_table(
            args.input,
            args.smiles_column,
            args.label_column,
            extra=wanted,
            optional=(args.group_column,),
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"* Read {len(smiles)} rows from {args.input}", flush=True)

    # Augmentation, before featurization and before the vocabulary is built, so
    # 'unspecified' becomes a real column of the indicator block rather than an
    # unseen token at inference.
    #
    # When multiple columns are passed (e.g. `--augment-unspecified cell_line
    # --augment-unspecified ligase`), create ONE jointly-unspecified copy per
    # original row that specifies any of those columns, setting all of them to
    # `unspecified` together -- which is the exact context RL queries at
    # inference time. `eval_row` marks the single non-duplicated `unspecified`
    # view of each original measurement for honest held-out evaluation.
    aug_cols = list(dict.fromkeys(args.augment_unspecified))
    for column in aug_cols:
        if column not in args.categorical:
            print(
                f"--augment-unspecified names '{column}', which is not one of "
                "the --categorical columns, so duplicating it would add rows "
                "the model cannot tell apart.",
                file=sys.stderr,
            )
            return 1
        if column not in extras:
            print(
                f"--augment-unspecified names '{column}', which is not a "
                f"column of {args.input}; it has {sorted(extras)}.",
                file=sys.stderr,
            )
            return 1

    augmented = [False] * len(smiles)
    eval_row = [True] * len(smiles)
    if aug_cols:
        n_orig = len(smiles)
        source = [
            i
            for i in range(n_orig)
            if any(
                str(extras[col][i]).strip()
                and str(extras[col][i]).strip() not in (".", "unspecified")
                for col in aug_cols
            )
        ]
        # Original rows that have a copy are excluded from `eval_row`; their
        # jointly-unspecified copies stand in as the single evaluation row per
        # measurement, matching inference.
        for i in source:
            eval_row[i] = False
        smiles = smiles + [smiles[i] for i in source]
        labels = np.concatenate([labels, labels[source]])
        for name, values in extras.items():
            extras[name] = values + [
                "unspecified" if name in aug_cols else values[i] for i in source
            ]
        augmented = augmented + [True] * len(source)
        eval_row = eval_row + [True] * len(source)
        print(
            f"  augmented {aug_cols}: {len(source)} rows duplicated with "
            f"unspecified context, {len(smiles)} rows total "
            "(held-out metrics evaluated on the non-duplicated unspecified view)",
            flush=True,
        )

    categorical = {column: extras[column] for column in args.categorical}
    if categorical:
        print(f"  one-hot columns: {list(categorical)}", flush=True)

    use_fingerprint = args.features == "fingerprint_and_descriptors"
    features, kept, vocabulary = featurize(
        smiles,
        args.radius,
        args.n_bits,
        counts=args.count_fingerprint,
        categorical=categorical or None,
        use_fingerprint=use_fingerprint,
    )
    fingerprint_width = args.n_bits if use_fingerprint else 0
    print(
        f"  feature width {features.shape[1]}: "
        f"{fingerprint_width} fingerprint "
        f"({'count' if args.count_fingerprint else 'binary'}) + "
        f"{len(DESCRIPTORS)} descriptors + "
        f"{features.shape[1] - fingerprint_width - len(DESCRIPTORS)} indicators",
        flush=True,
    )
    if not use_fingerprint:
        print(
            "  THIS IS THE ABLATION, not a candidate reward. With no "
            "fingerprint the model sees size, polarity and the assay "
            "indicators and nothing about substructure. Read its number as "
            "the floor the real fit has to clear: a fingerprint model that "
            "does not beat it has learned the gross physical properties of "
            "its positive class rather than its chemistry.",
            flush=True,
        )
    labels = labels[kept]
    kept_smiles = [smiles[i] for i in kept]
    # Every parallel column follows the same `kept` subset as the labels, or
    # the assay context and the group key belong to a different molecule from
    # the row they are used with.
    extras = {name: [values[i] for i in kept] for name, values in extras.items()}
    categorical = {name: extras[name] for name in categorical}
    augmented = [augmented[i] for i in kept]
    eval_row = [eval_row[i] for i in kept]
    if len(kept) < len(smiles):
        print(f"  {len(smiles) - len(kept)} unparseable SMILES dropped", flush=True)

    is_classification = args.threshold is not None
    if is_classification:
        labels = (labels >= args.threshold).astype(int)
        n_positive = int(labels.sum())
        print(
            f"  {n_positive} active / {len(labels) - n_positive} inactive "
            f"at threshold {args.threshold}",
            flush=True,
        )
        if n_positive == 0 or n_positive == len(labels):
            print(
                "One class is empty; a model trained on this cannot discriminate.",
                file=sys.stderr,
            )
            return 1

    if args.split in ("scaffold", "warhead_scaffold"):
        train_idx, test_idx = scaffold_split(
            kept_smiles, args.test_fraction, args.seed, kind=args.split
        )
    else:
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(kept_smiles))
        n_test = int(round(args.test_fraction * len(order)))
        test_idx, train_idx = sorted(order[:n_test]), sorted(order[n_test:])

    print(
        f"* {args.split} split: {len(train_idx)} train / {len(test_idx)} test",
        flush=True,
    )

    if args.model_type == "et":
        model_cls = ExtraTreesClassifier if is_classification else ExtraTreesRegressor
    else:
        model_cls = RandomForestClassifier if is_classification else RandomForestRegressor
    model = model_cls(n_estimators=args.n_estimators, random_state=args.seed, n_jobs=-1)
    model.fit(features[train_idx], labels[train_idx])

    print("* Held-out performance", flush=True)
    eval_test_idx = [i for i in test_idx if eval_row[i]] if aug_cols else test_idx
    eval_train_idx = [i for i in train_idx if eval_row[i]] if aug_cols else train_idx
    if eval_test_idx:
        if is_classification:
            probabilities = model.predict_proba(features[eval_test_idx])[:, 1]
            if len(set(labels[eval_test_idx])) > 1:
                print(
                    f"  ROC-AUC : {roc_auc_score(labels[eval_test_idx], probabilities):.3f}",
                    flush=True,
                )
            else:
                print("  ROC-AUC : undefined (test set has one class)", flush=True)
            accuracy = (model.predict(features[eval_test_idx]) == labels[eval_test_idx]).mean()
            print(f"  accuracy: {accuracy:.3f}", flush=True)
        else:
            predictions = model.predict(features[eval_test_idx])
            truth = labels[eval_test_idx]
            report = regression_report(truth, predictions, labels[eval_train_idx])
            # The clustered interval. A compound measured in three cell lines
            # is three rows and one piece of evidence, so the resample is over
            # compounds. The decision to spend an optimization allocation rests
            # on this lower bound.
            baseline = np.full_like(truth, labels[eval_train_idx].mean(), dtype=float)
            compounds = group_keys([kept_smiles[i] for i in eval_test_idx], "compound")
            lo, hi, n_clusters = clustered_bootstrap_margin(
                truth, predictions, baseline, compounds, args.seed
            )
            print(
                f"  RMSE    : {report['rmse']:.3f}   (mean-prediction baseline "
                f"{report['rmse_baseline']:.3f})",
                flush=True,
            )
            if report["spearman_undefined"] is None:
                print(f"  Spearman: {report['spearman']:.3f}", flush=True)
            else:
                print(
                    f"  Spearman: undefined ({report['spearman_undefined']})",
                    flush=True,
                )
            print(
                f"  margin over baseline: {report['margin']:.3f} "
                f"[95% bootstrap {lo:.3f}, {hi:.3f}] over {n_clusters} held-out "
                f"compounds in {report['n']} rows (clustered on compound)",
                flush=True,
            )
            # The verdict reads the INTERVAL, not the point estimate. It used
            # to print an unqualified YES whenever the point margin was
            # positive and then parenthesize "(interval includes zero)" after
            # it, so a fit whose advantage was indistinguishable from nothing
            # was recorded as beating its baseline.
            if report["rmse"] >= report["rmse_baseline"]:
                verdict = "NO -- worse than predicting the training mean"
            elif lo > 0:
                verdict = "YES"
            else:
                verdict = (
                    "NOT ESTABLISHED -- the point margin is positive but the "
                    "95% interval includes zero, so this fit does not clear "
                    "the kill criterion on this split"
                )
            print(f"  beats the mean-prediction baseline: {verdict}", flush=True)
            print(
                f"  R^2     : {report['r2_train_mean']:.3f} against the "
                f"mean-prediction baseline (the stated kill criterion); "
                f"{report['r2_test_mean']:.3f} against the test mean "
                "(sklearn r2_score)",
                flush=True,
            )
            print(f"  MAE     : {report['mae']:.3f}", flush=True)
    else:
        print("  no test set; performance unknown", flush=True)

    # The label noise floor, which caps what any model of this label can reach.
    # The replicate group is (compound, target): two measurements of one
    # compound against two proteins are not replicates of each other.
    compound_of = group_keys(kept_smiles, "compound")
    targets = extras.get(args.group_column)
    noise_keys = (
        [f"{c}|{t}" for c, t in zip(compound_of, targets)]
        if targets
        else list(compound_of)
    )
    # Computed on the ORIGINAL rows only. An augmented copy carries the same
    # label as the row it came from, so counting it as a replicate would read
    # a duplication we performed as agreement between two measurements and
    # drive the estimated assay noise toward zero.
    original = [i for i, is_copy in enumerate(augmented) if not is_copy]
    if len(original) < len(augmented):
        noise_keys = [noise_keys[i] for i in original]
        noise_labels = labels[original]
    else:
        noise_labels = labels
    unit = "(compound, target)" if targets else "compound"
    noise_sd, total_sd, ceiling, n_repeated = label_noise_floor(
        noise_labels, noise_keys
    )
    if not is_classification and noise_sd is not None:
        print(
            f"* Label noise floor: within-{unit} SD {noise_sd:.3f} "
            f"against a total label SD of {total_sd:.3f}, over {n_repeated} "
            f"{unit} group(s) measured more than once",
            flush=True,
        )
        if not targets:
            # Naming the omission, because on a multi-target table keyed on
            # compound alone the ceiling is wrong in the flattering direction:
            # a genuine biological difference between two proteins is counted
            # as assay noise, which inflates the apparent noise and lowers the
            # apparent ceiling.
            print(
                f"  NOTE: no '{args.group_column}' column in this table, so "
                "replicates are keyed on compound alone. If the table pools "
                "several targets, this ceiling is not trustworthy.",
                flush=True,
            )
        if ceiling <= 0:
            # noise_sd >= total_sd. Two measurements of the same compound
            # against the same target disagree by as much as two measurements
            # picked at random, so the label carries no reproducible signal
            # for any model to find. Printing this as "capped at -0.406, not
            # 1.0" read as a tight ceiling rather than as a dead label.
            print(
                f"  THE REPLICATE DISAGREEMENT ({noise_sd:.3f}) EQUALS OR "
                f"EXCEEDS THE TOTAL LABEL SPREAD ({total_sd:.3f}), so this "
                "label has no reproducible signal: repeat measurements of one "
                "compound against one target differ by as much as two "
                "measurements drawn at random. No model of it can explain "
                "anything, and a held-out R^2 above zero here is fitting "
                "noise. This is a data problem, not a modeling one.",
                flush=True,
            )
        else:
            print(
                f"  so R^2 for this label is capped at {ceiling:.3f}, not 1.0; "
                "read the held-out R^2 against that ceiling",
                flush=True,
            )

    fold_models, cv_summary = [], None
    if args.cv == "grouped":
        fold_models, cv_summary = run_grouped_cv(
            args,
            features,
            labels,
            kept_smiles,
            extras,
            is_classification,
            model_cls,
            ceiling,
            eval_mask=eval_row if aug_cols else None,
        )
        # The shipped model is refitted on every row. AGENTS.md specifies an
        # oracle "fitted on all available data", and with grouped CV in hand
        # the held-out error estimate no longer comes from the single split,
        # so there is nothing left for the 20% to do but be withheld from the
        # reward. Before this it was fitted on train_idx alone while the fold
        # models each saw 80% of all rows, so the reward came from a narrower
        # fit than the disagreement reported beside it.
        print(
            f"* Refitting on all {len(labels)} rows for the shipped model; the "
            "error estimate above comes from the grouped folds, not from the "
            "single split",
            flush=True,
        )
        model = model_cls(
            n_estimators=args.n_estimators, random_state=args.seed, n_jobs=-1
        )
        model.fit(features, labels)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        # A dict, not a bare estimator: the featurization is part of the
        # model. Pickling only the estimator meant the oracle had to be told
        # the fingerprint settings by hand and nothing could check them, and
        # once the feature block grew past the fingerprint the two silently
        # disagreed on width. The oracle reads these and reproduces them.
        pickle.dump(
            {
                "model": model,
                # The fold models, in fold order. `model` is what predicts:
                # the all-rows fit under --cv grouped, the train-split fit
                # under --cv none, where the split is the only held-out
                # estimate there is. These exist so the oracle can report
                # per-molecule disagreement between models fitted on different
                # data, which is the reward-hacking detector AGENTS.md
                # specifies. Empty when --cv none, and the oracle then falls
                # back to one forest's trees and records which source it used.
                "models": [] if args.no_store_folds else fold_models,
                "cv": cv_summary,
                "featurization": {
                    "radius": args.radius,
                    "n_bits": args.n_bits,
                    "use_counts": bool(args.count_fingerprint),
                    "use_fingerprint": use_fingerprint,
                    "descriptors": list(DESCRIPTORS),
                    "categorical_vocab": vocabulary,
                    # A generated molecule has no assay context, so inference fills
                    # the indicator block with the modal training value and the
                    # prediction is for that context. Recorded here so a reader
                    # knows which one rather than guessing.
                    "categorical_defaults": {
                        name: Counter(
                            str(v).strip().lower()
                            for v in categorical[name]
                            if str(v).strip()
                        ).most_common(1)[0][0]
                        for name in vocabulary
                    },
                    "n_features": int(features.shape[1]),
                },
                "label_column": args.label_column,
                "n_features": int(features.shape[1]),
            },
            f,
        )

    oracle_type = "proba" if is_classification else "predict"
    print(f"* Wrote {args.output}", flush=True)
    if is_classification:
        transform_advice = (
            "A classifier's probability is already a desirability in [0, 1], so "
            "no transform is needed."
        )
        transform_block = ""
    else:
        # The advice used to omit the transform, and this text is copied
        # verbatim into the fit log and from there into the oracle block, so
        # the omission propagated: with no transform the identity clamps every
        # prediction into [0, 1] and a label scale above 1.0 collapses the
        # reward to a constant. The bounds printed here are this fit's own
        # label range, as a starting point, not a recommendation.
        low, high = float(np.min(labels)), float(np.max(labels))
        transform_advice = (
            "THE TRANSFORM IS REQUIRED for a regression output and the oracle "
            "raises without one: the raw value is not a desirability, and the "
            f"identity transform clamps to [0, 1] while this fit's labels span "
            f"{low:.2f} to {high:.2f}. Choose low and high on the label scale "
            "as a modeling decision and state them in the write-up; the "
            "bounds below are this fit's label range, not advice. Then "
            "re-derive success_threshold on the transformed [0, 1] scale, "
            "because success_rate compares the transformed composite."
        )
        transform_block = (
            f'      "transform": {{"type": "clipped_linear", '
            f'"low": {low:.1f}, "high": {high:.1f}}},\n'
        )
    print(
        "\nUse it by adding this to the 'oracles' block of a goal_directed config:\n"
        f'  "{args.output.stem}": {{\n'
        f'      "type": "sklearn",\n'
        f'      "path": "{args.output}",\n'
        f'      "output": "{oracle_type}",\n'
        f"{transform_block}"
        f'      "direction": "maximize"\n'
        "  }\n"
        "and naming it in 'score_components'. The featurization is stored in "
        "the pickle and the oracle reads it, so there is nothing to keep in "
        f"sync by hand.\n\n{transform_advice}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
