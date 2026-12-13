"""
Justification for this file, per the rule in CLAUDE.md's Tests section.

Nothing in `tests/` imported `src/oracles/` or `scripts/train-surrogate.py`
before this file, and the three failures it guards are all silent:

1. A group on both sides of a fold split still produces a plausible R².
   Grouped cross-validation exists only to stop that, and a leaking grouping
   reports a better number, not an error, so there is no symptom to notice. The
   POI case is the one with real logic in it: a composite target such as
   `KRAS/CRAF` must land in the same fold as plain `KRAS`, or the fold "holds
   out" a protein the model saw.
2. Fold models the oracle ignores still produce a plausible uncertainty.
   The detector CLAUDE.md specifies is disagreement between models fitted on
   different data. If the oracle silently falls back to the spread across one
   forest's trees, every number still arrives, in the same units, and reward
   modulation runs on a signal that cannot detect extrapolation.
3. A feature-width mismatch in the uncertainty path only fires when
   uncertainty modulation is switched on. It shipped broken: the method
   featurized without the descriptors and one-hots that `predict` uses, so the
   first RL run to enable modulation would have died mid-run.

Each case below was mutation-tested: the thing it guards was broken
deliberately, the test was confirmed to fail, and the break reverted.
"""

import importlib.util
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from oracles._surrogate import SklearnOracle  # noqa: E402

# train-surrogate.py is not importable by name, because of the hyphen.
_spec = importlib.util.spec_from_file_location(
    "train_surrogate", REPO / "scripts" / "train-surrogate.py"
)
train_surrogate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train_surrogate)


# Four real, distinct molecules; enough to featurize and fit on.
MOLECULES = [
    "c1ccccc1",
    "CCO",
    "CC(=O)Oc1ccccc1C(=O)O",
    "c1ccc2ccccc2c1",
    "CCN(CC)CC",
    "OCC1OC(O)C(O)C(O)C1O",
]


def test_poi_groups_put_a_composite_target_with_both_of_its_members():
    """
    `KRAS/CRAF` names two proteins. Grouping on the raw string would put it in
    a different fold from plain `KRAS` and from plain `CRAF`, so a fold that
    "holds out KRAS" would train on KRAS chemistry. The connected component
    over shared symbols is what makes the hold-out strict.
    """
    poi = ["KRAS", "RAF1", "KRAS;RAF1", "SMARCA2"]
    keys = train_surrogate.group_keys(MOLECULES[:4], "poi", column=poi)
    assert (
        keys[0] == keys[1] == keys[2]
    ), f"KRAS, RAF1 and the KRAS;RAF1 composite must share one group; got {keys[:3]}"
    assert keys[3] != keys[0], "SMARCA2 shares no symbol and must stay separate"


def test_poi_groups_are_order_independent():
    """`14-3-3s/ERa` and `ERa/14-3-3s` are one complex, so one group."""
    keys = train_surrogate.group_keys(
        MOLECULES[:2], "poi", column=["SFN;ESR1", "ESR1;SFN"]
    )
    assert keys[0] == keys[1]


def test_poi_grouping_without_a_target_column_refuses_rather_than_inventing_one():
    with pytest.raises(SystemExit, match="needs the target column"):
        train_surrogate.group_keys(MOLECULES[:2], "poi", column=None)


def test_an_unimplemented_grouping_raises_and_names_the_implemented_set():
    with pytest.raises(SystemExit, match="implemented kinds are"):
        train_surrogate.group_keys(MOLECULES[:2], "by_vibes")


def test_compound_grouping_collapses_the_replicate_rows_of_one_compound():
    """
    The same compound written two ways is one group, because its rows are one
    piece of evidence. This is also the clustering unit of the bootstrap.
    """
    keys = train_surrogate.group_keys(["c1ccccc1", "C1=CC=CC=C1", "CCO"], "compound")
    assert keys[0] == keys[1]
    assert keys[2] != keys[0]


def test_the_noise_floor_does_not_treat_two_targets_as_replicates():
    """
    A compound measured against SMARCA2 and SMARCA4 has two different true
    potencies, not two replicates. Keying the replicate group on the compound
    alone counted that difference as assay noise and dropped the measured R²
    ceiling of the pooled table from 0.755 to 0.410, which would have made a
    usable model look impossible.
    """
    labels = [6.0, 9.0, 6.1, 9.1]
    by_compound = ["A", "A", "B", "B"]
    by_compound_and_target = ["A|SMARCA2", "A|SMARCA4", "B|SMARCA2", "B|SMARCA4"]

    wrong = train_surrogate.label_noise_floor(labels, by_compound)
    right = train_surrogate.label_noise_floor(labels, by_compound_and_target)
    assert wrong[0] > 1.0, "keying on the compound alone inflates the noise"
    # Keyed correctly, no (compound, target) pair repeats, so there is no
    # replicate evidence at all and the function says so rather than guessing.
    assert right[0] is None and right[2] is None


def test_the_noise_floor_caps_r2_below_one():
    labels = [5.0, 5.4, 7.0, 7.4, 9.0, 9.4]
    keys = ["A", "A", "B", "B", "C", "C"]
    noise, total, ceiling, n = train_surrogate.label_noise_floor(labels, keys)
    assert n == 3
    assert 0.0 < ceiling < 1.0
    assert np.isclose(ceiling, 1.0 - (noise / total) ** 2)


def test_the_clustered_bootstrap_is_wider_than_an_unclustered_one():
    """
    Three rows of one compound are one piece of evidence. Resampling rows
    treats them as three, which narrows the interval in the direction the kill
    criterion depends on: on the real SMARCA2 fit the lower bound moved from
    0.017 to 0.003 when the resample was clustered.
    """
    rng = np.random.default_rng(0)
    n_compounds = 30
    truth, predictions, clusters = [], [], []
    for compound in range(n_compounds):
        level = rng.normal(7.0, 0.8)
        error = rng.normal(0.0, 0.3)
        for _ in range(4):
            truth.append(level + rng.normal(0.0, 0.02))
            # One correlated error per compound, which is what clustering is for.
            predictions.append(level + error)
            clusters.append(f"compound{compound}")
    truth = np.asarray(truth)
    predictions = np.asarray(predictions)
    baseline = np.full_like(truth, truth.mean())

    lo_c, hi_c, n_blocks = train_surrogate.clustered_bootstrap_margin(
        truth, predictions, baseline, clusters, seed=1, n=400
    )
    lo_i, hi_i, n_rows = train_surrogate.clustered_bootstrap_margin(
        truth, predictions, baseline, list(range(len(truth))), seed=1, n=400
    )
    assert n_blocks == n_compounds
    assert n_rows == len(truth)
    assert (hi_c - lo_c) > (hi_i - lo_i), (
        "clustering on the compound must widen the interval when the error is "
        f"correlated within compound; clustered {hi_c - lo_c:.4f} vs "
        f"unclustered {hi_i - lo_i:.4f}"
    )


# --- the oracle half -------------------------------------------------------


def _fit_table(tmp_path, with_cv: bool, extra_args=()):
    """Fit a real surrogate on a tiny table and return the pickle path."""
    table = tmp_path / "labels.tsv"
    rows = ["smiles\tpdc50\tcell_line\tligase\tpoi"]
    for i, smi in enumerate(MOLECULES):
        rows.append(f"{smi}\t{6.0 + 0.5 * i:.2f}\thek293\tvhl\tSMARCA2")
    table.write_text("\n".join(rows) + "\n")
    out = tmp_path / ("cv.pickle" if with_cv else "plain.pickle")
    command = [
        sys.executable,
        str(REPO / "scripts" / "train-surrogate.py"),
        "--input",
        str(table),
        "--smiles-column",
        "smiles",
        "--label-column",
        "pdc50",
        "--split",
        "random",
        "--test-fraction",
        "0.34",
        "--seed",
        "1",
        "--n-estimators",
        "12",
        "--count-fingerprint",
        "--categorical",
        "cell_line",
        "--output",
        str(out),
        *extra_args,
    ]
    if with_cv:
        command += ["--cv", "grouped", "--group-by", "compound", "--folds", "3"]
    done = subprocess.run(command, capture_output=True, text=True, cwd=REPO)
    assert done.returncode == 0, done.stdout + done.stderr
    return out, done.stdout


def _oracle(path):
    return SklearnOracle(
        name="t",
        path=str(path),
        output="predict",
        transform={"type": "clipped_linear", "low": 5.0, "high": 10.0},
    )


def test_the_uncertainty_comes_from_the_fold_models_when_they_are_present(tmp_path):
    """
    The detector is disagreement between models fitted on different data. A
    silent fall-back to one forest's trees still returns numbers in the same
    units, so the source is asserted, not the magnitude.
    """
    cv_path, _ = _fit_table(tmp_path, with_cv=True)
    oracle = _oracle(cv_path)
    assert oracle.uncertainty_source == "cv_fold_models"
    assert len(oracle._sub_estimators) == 3, "three folds were requested"
    assert oracle.supports_uncertainty


def test_without_cross_validation_the_source_is_the_forest_and_says_so(tmp_path):
    plain_path, _ = _fit_table(tmp_path, with_cv=False)
    oracle = _oracle(plain_path)
    assert oracle.uncertainty_source == "forest_trees"
    assert len(oracle._sub_estimators) == 12, "the forest's own trees"


def test_no_store_folds_keeps_the_numbers_and_drops_the_models(tmp_path):
    path, stdout = _fit_table(tmp_path, with_cv=True, extra_args=("--no-store-folds",))
    assert "fold 1:" in stdout, "the CV still runs and still reports"
    with open(path, "rb") as handle:
        payload = pickle.load(handle)
    assert payload["models"] == []
    assert payload["cv"] is not None, "the summary is kept even without models"
    assert _oracle(path).uncertainty_source == "forest_trees"


def test_predict_with_uncertainty_featurizes_exactly_as_predict_does(tmp_path):
    """
    Regression test for a shipped crash. This path omitted the descriptors and
    the one-hot block, so it offered 2048 columns to a model fitted on more and
    raised an sklearn feature-count error the first time uncertainty modulation
    was enabled. The guarantee is stronger than "it does not raise": the value
    must be the same number `predict` returns, or the uncertainty is not the
    uncertainty of the score.
    """
    cv_path, _ = _fit_table(tmp_path, with_cv=True)
    oracle = _oracle(cv_path)
    probe = ["c1ccccc1", "CCO", "not_a_molecule", "CC(=O)Oc1ccccc1C(=O)O"]
    values, uncertainties = oracle.predict_with_uncertainty(probe)
    # Parallel tree accumulation makes these agree to float noise, not bitwise.
    assert np.allclose(values, oracle.predict(probe), atol=1e-9)
    assert uncertainties[2] == 0.0, (
        "an unparseable molecule already scores the worst available value; "
        "giving it uncertainty would let modulation undo the penalty"
    )
    assert all(u >= 0.0 for u in uncertainties)


def test_a_models_entry_that_is_not_estimators_is_refused(tmp_path):
    """
    A pickle whose `models` list holds something unfittable must fail at load,
    naming the problem, rather than at the first scoring call deep inside an
    RL run.
    """
    cv_path, _ = _fit_table(tmp_path, with_cv=True)
    with open(cv_path, "rb") as handle:
        payload = pickle.load(handle)
    payload["models"] = ["not an estimator"]
    broken = tmp_path / "broken.pickle"
    with open(broken, "wb") as handle:
        pickle.dump(payload, handle)
    with pytest.raises(ValueError, match="no predict method"):
        _oracle(broken)


def test_every_fold_holds_out_whole_groups(tmp_path):
    """
    The guarantee the scheme rests on. The trainer asserts it internally and
    exits if a group straddles a split; this checks the assertion is reached
    and that a clean run reports groups held out on every fold.
    """
    _, stdout = _fit_table(tmp_path, with_cv=True)
    folds = [line for line in stdout.splitlines() if line.strip().startswith("fold ")]
    assert len(folds) == 3
    for line in folds:
        assert "groups held out" in line
        held = int(line.split("(")[-1].split(" groups")[0])
        assert held >= 1, f"a fold that holds out nothing is not a fold: {line}"


# --- Added 2026-10-26, after a code review found four further silent failures.
# Each is mutation-tested the same way: break the thing, confirm the failure,
# revert.


def test_a_column_in_both_extra_and_optional_is_read_once(tmp_path):
    """
    The duplication bug this guards was introduced and caught in one session,
    and it is the worst kind: `read_table` appended a column named in both
    `extra` and `optional` twice per row, so every value after the first
    belonged to a different molecule than its index said. Nothing raised. The
    POI group count fell from 18 to 12 and the label-noise ceiling moved from
    0.755 to 0.418 -- numbers that look like a modeling result.
    """
    table = tmp_path / "t.tsv"
    table.write_text(
        "smiles\tpdc50\tpoi\nCCO\t7.0\tSMARCA2\nCCC\t8.0\tAR\nCCN\t9.0\tKRAS\n"
    )
    smiles, labels, extras = train_surrogate.read_table(
        table, "smiles", "pdc50", extra=("poi",), optional=("poi",)
    )
    assert len(smiles) == 3
    assert len(extras["poi"]) == 3, "the column was appended once per request"
    assert extras["poi"] == ["SMARCA2", "AR", "KRAS"], "row alignment survived"


def test_an_absent_optional_column_is_omitted_rather_than_fatal(tmp_path):
    """
    The noise floor wants a target column from the tables that have one. Making
    it mandatory would break every fit whose table has no target at all, which
    is how it came to be requested only for POI grouping -- and that silently
    degraded the replicate key to compound alone everywhere else.
    """
    table = tmp_path / "t.tsv"
    table.write_text("smiles\tpdc50\nCCO\t7.0\nCCC\t8.0\n")
    _, _, extras = train_surrogate.read_table(
        table, "smiles", "pdc50", optional=("poi",)
    )
    assert "poi" not in extras
    with pytest.raises(ValueError, match="poi"):
        train_surrogate.read_table(table, "smiles", "pdc50", extra=("poi",))


def test_a_pooled_poi_pickle_is_refused_as_an_oracle(tmp_path):
    """
    A pooled fit carries one one-hot column per target and an inference default
    of the training mode. Nothing in SklearnOracle can set it per campaign, so
    loading one as a reward would score every molecule of every campaign
    against that one target -- `ar`, in the committed pooled PROTAC fit, over
    an 18-target vocabulary -- with nothing raising and every number arriving
    in the right units.
    """
    from sklearn.ensemble import RandomForestRegressor

    model = RandomForestRegressor(n_estimators=2, random_state=0)
    model.fit(np.zeros((4, 3)), [1.0, 2.0, 3.0, 4.0])
    path = tmp_path / "pooled.pickle"
    with open(path, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "featurization": {
                    "radius": 2,
                    "n_bits": 3,
                    "categorical_vocab": {"poi": ["ar", "smarca2", "kras"]},
                    "categorical_defaults": {"poi": "ar"},
                },
            },
            f,
        )
    with pytest.raises(ValueError, match="pooled fit"):
        SklearnOracle(name="x", path=str(path), output="predict")


def test_a_single_target_pickle_is_still_accepted(tmp_path):
    """
    The guard above must not reject the per-target fits, whose `poi` vocabulary
    has exactly one entry and so cannot be pinned to the wrong target.
    """
    from sklearn.ensemble import RandomForestRegressor

    model = RandomForestRegressor(n_estimators=2, random_state=0)
    model.fit(np.zeros((4, 3)), [1.0, 2.0, 3.0, 4.0])
    path = tmp_path / "one.pickle"
    with open(path, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "featurization": {
                    "radius": 2,
                    "n_bits": 3,
                    "categorical_vocab": {"poi": ["smarca2"]},
                    "categorical_defaults": {"poi": "smarca2"},
                },
            },
            f,
        )
    oracle = SklearnOracle(
        name="x",
        path=str(path),
        output="predict",
        transform={"type": "clipped_linear", "low": 5.0, "high": 10.0},
    )
    assert oracle.uncertainty_source == "forest_trees"


def test_the_target_map_refuses_two_rows_for_one_string(tmp_path):
    """
    This file is the leakage guard. Two rows for one raw string with different
    symbol sets would change fold membership depending on which came last,
    with nothing printed -- against the fail-loudly rule the rest of the loader
    already follows.
    """
    labels = REPO / "scripts" / "tpddb-activity-labels.py"
    spec = importlib.util.spec_from_file_location("tpddb_labels", labels)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    good = tmp_path / "map.tsv"
    good.write_text("raw\tsymbols\tkind\tnote\nAR\tAR\tpoi\t\nAR-V7\tAR\tpoi\t\n")
    table = module.load_target_map(good)
    assert table["AR-V7"][0] == frozenset({"AR"})

    clashing = tmp_path / "clash.tsv"
    clashing.write_text("raw\tsymbols\tkind\tnote\nAR\tAR\tpoi\t\nAR\tESR1\tpoi\t\n")
    with pytest.raises(SystemExit, match="two canonical symbol sets"):
        module.load_target_map(clashing)


# --- The pooled-ensemble design: one surrogate per endpoint, the target set at
# scoring time by the POI one-hot. Mutation-tested like the rest.


def _pooled_pickle(tmp_path, with_unspecified=True):
    """A two-target fit whose POI column genuinely moves the prediction."""
    from sklearn.ensemble import RandomForestRegressor

    cells = ["lncap", "unspecified"] if with_unspecified else ["lncap"]
    vocab = {"poi": ["ar", "smarca2"], "cell_line": cells}
    width = 4 + len(vocab["poi"]) + len(cells)
    rng = np.random.default_rng(0)
    # Fingerprint columns are small counts, as a real Morgan count fingerprint
    # is, so a prediction for an actual molecule routes through the same part
    # of the tree the training rows did. Random floats in [0, 1) here made
    # every real molecule fall down one branch and the POI split unreachable,
    # which looked like the context being ignored.
    X = rng.integers(0, 3, (200, width)).astype(float)
    # The POI indicator is the only signal, so a model that ignores it cannot
    # fit at all: column 4 is poi=ar, column 5 is poi=smarca2.
    X[:, 4] = rng.integers(0, 2, 200)
    X[:, 5] = 1 - X[:, 4]
    y = 5.0 + 3.0 * X[:, 4]
    model = RandomForestRegressor(n_estimators=8, random_state=0).fit(X, y)
    path = tmp_path / "pooled.pickle"
    with open(path, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "featurization": {
                    "radius": 2,
                    "n_bits": 4,
                    "categorical_vocab": vocab,
                    "categorical_defaults": {"poi": "ar", "cell_line": "lncap"},
                },
            },
            f,
        )
    return path


def test_a_pooled_fit_must_be_told_which_target_it_is_scoring(tmp_path):
    """
    The fit's inference default is the modal training target. A campaign that
    did not name its target would score every molecule against that one and
    report the numbers under its own target's name, with nothing raising.
    """
    path = _pooled_pickle(tmp_path)
    with pytest.raises(ValueError, match="pooled fit"):
        SklearnOracle(
            name="x",
            path=str(path),
            output="predict",
            transform={"type": "clipped_linear", "low": 5.0, "high": 10.0},
        )


def test_the_assay_context_actually_selects_the_target(tmp_path):
    """
    One pooled ensemble serves every target, so changing `poi` must change the
    prediction. If the context were accepted and then dropped, every campaign
    would silently optimize the same target.
    """
    path = _pooled_pickle(tmp_path)
    transform = {"type": "clipped_linear", "low": 5.0, "high": 10.0}
    scores = {}
    for poi in ("ar", "smarca2"):
        oracle = SklearnOracle(
            name="x",
            path=str(path),
            output="predict",
            transform=transform,
            assay_context={"poi": poi, "cell_line": "unspecified"},
        )
        scores[poi] = oracle._raw_predict(_oracle_features(oracle, ["CCO"]))[0]
    assert abs(scores["ar"] - scores["smarca2"]) > 0.5, scores


def test_an_assay_context_value_the_fit_never_saw_is_refused(tmp_path):
    """
    An unknown value leaves its indicator all zeros, which is not "that
    target" but "no target at all" -- a silently different prediction.
    """
    path = _pooled_pickle(tmp_path)
    transform = {"type": "clipped_linear", "low": 5.0, "high": 10.0}
    with pytest.raises(ValueError, match="never saw"):
        SklearnOracle(
            name="x",
            path=str(path),
            output="predict",
            transform=transform,
            assay_context={"poi": "notaprotein"},
        )
    with pytest.raises(ValueError, match="does not encode"):
        SklearnOracle(
            name="x",
            path=str(path),
            output="predict",
            transform=transform,
            assay_context={"poi": "ar", "nosuchcolumn": "x"},
        )


def _oracle_features(oracle, smiles):
    from oracles._surrogate import _featurize

    features, _ = _featurize(
        smiles,
        oracle.radius,
        oracle.n_bits,
        use_counts=oracle.use_counts,
        descriptors=oracle._descriptors,
        categorical_vocab=oracle._categorical_vocab,
        categorical_values=oracle._categorical_values,
    )
    return features


def test_augmentation_adds_an_unspecified_reading_of_every_row(tmp_path):
    """
    A generated molecule has never been in an assay, so scoring it requires an
    `unspecified` cell line the model has actually been trained on. Without
    augmentation the only filler is the modal training value and every
    generated molecule is scored as though assayed in that one cell line.
    """
    table = tmp_path / "t.tsv"
    rows = ["smiles\tpdc50\tcell_line\tpoi"]
    for i in range(6):
        rows.append(f"{'C' * (i + 2)}\t{6.0 + i * 0.1}\tlncap\tar")
    table.write_text("\n".join(rows) + "\n")
    out = tmp_path / "m.pickle"
    result = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "train-surrogate.py"),
            "--input",
            str(table),
            "--smiles-column",
            "smiles",
            "--label-column",
            "pdc50",
            "--split",
            "random",
            "--test-fraction",
            "0.0001",
            "--seed",
            "1",
            "--categorical",
            "cell_line",
            "--augment-unspecified",
            "cell_line",
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert result.returncode == 0, result.stderr
    assert "6 rows duplicated" in result.stdout, result.stdout
    with open(out, "rb") as f:
        spec = pickle.load(f)["featurization"]
    assert "unspecified" in spec["categorical_vocab"]["cell_line"]


def test_augmenting_a_column_that_is_not_one_hot_encoded_is_refused(tmp_path):
    """
    Duplicating a column the model cannot see adds rows it cannot tell apart,
    which is pure label noise dressed as data.
    """
    table = tmp_path / "t.tsv"
    table.write_text("smiles\tpdc50\tcell_line\nCCO\t6.0\tlncap\nCCC\t7.0\tlncap\n")
    result = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "train-surrogate.py"),
            "--input",
            str(table),
            "--smiles-column",
            "smiles",
            "--label-column",
            "pdc50",
            "--split",
            "random",
            "--test-fraction",
            "0.0001",
            "--seed",
            "1",
            "--augment-unspecified",
            "cell_line",
            "--output",
            str(tmp_path / "m.pickle"),
        ],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert result.returncode == 1
    assert "not one of the --categorical columns" in result.stderr, result.stderr


def test_the_noise_floor_ignores_augmented_duplicates(tmp_path):
    """
    An augmented copy carries the label of the row it came from. Counting it
    as a replicate reads a duplication we performed as agreement between two
    measurements, driving the estimated assay noise to zero and the apparent
    R^2 ceiling to one.
    """
    table = tmp_path / "t.tsv"
    rows = ["smiles\tpdc50\tcell_line\tpoi"]
    # One compound measured twice against one target: a genuine replicate pair
    # that disagrees, plus filler so the fit runs.
    rows += ["CCO\t6.0\tlncap\tar", "CCO\t7.0\tsw620\tar"]
    for i in range(6):
        rows.append(f"{'C' * (i + 3)}\t{6.0 + i * 0.2}\tlncap\tar")
    table.write_text("\n".join(rows) + "\n")

    def ceiling(augment):
        cmd = [
            sys.executable,
            str(REPO / "scripts" / "train-surrogate.py"),
            "--input",
            str(table),
            "--smiles-column",
            "smiles",
            "--label-column",
            "pdc50",
            "--split",
            "random",
            "--test-fraction",
            "0.0001",
            "--seed",
            "1",
            "--categorical",
            "cell_line",
            "--output",
            str(tmp_path / f"m{augment}.pickle"),
        ]
        if augment:
            cmd += ["--augment-unspecified", "cell_line"]
        out = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
        assert out.returncode == 0, out.stderr
        line = [ln for ln in out.stdout.splitlines() if "capped at" in ln]
        return float(line[0].split("capped at")[1].split(",")[0]) if line else None

    assert ceiling(False) == ceiling(True), (
        "augmentation changed the label-noise ceiling, so the duplicates are "
        "being counted as replicate measurements"
    )


# --- The GSPT1 chemotype-selectivity classifier: composite target
# decomposition, series grouping, and the descriptors-only ablation. Each
# mutation-tested like the rest of this file.


def _labels_module():
    spec = importlib.util.spec_from_file_location(
        "tpddb_labels", REPO / "scripts" / "tpddb-activity-labels.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_an_exact_map_row_wins_over_decomposing_the_same_string(tmp_path):
    """
    Decomposition is a fall-back, and it has to stay one. Every string the
    activity tables carry is already an exact row, so if decomposition ran
    first a curated composite would be silently replaced by the union of its
    parts -- which is usually the same answer, and when it is not, it changes
    a committed table with nothing printed.
    """
    module = _labels_module()
    path = tmp_path / "map.tsv"
    path.write_text(
        "raw\tsymbols\tkind\tnote\nA;B\tMERGED\tpoi\t\nA\tAAA\tpoi\t\nB\tBBB\tpoi\t\n"
    )
    table = module.load_target_map(path)
    symbols, kind, dropped = module.resolve_target("A;B", table)
    assert symbols == frozenset({"MERGED"}), "the exact row must win"
    assert kind == "poi" and dropped == []


def test_an_unmapped_composite_decomposes_into_its_mapped_components(tmp_path):
    module = _labels_module()
    path = tmp_path / "map.tsv"
    path.write_text(
        "raw\tsymbols\tkind\tnote\nIKZF1\tIKZF1\tpoi\t\nGSPT1\tGSPT1\tpoi\t\n"
    )
    table = module.load_target_map(path)
    symbols, kind, dropped = module.resolve_target("IKZF1;GSPT1", table)
    assert symbols == frozenset({"IKZF1", "GSPT1"})
    assert kind == "poi" and dropped == []


def test_an_unmapped_component_of_a_composite_raises_and_names_itself(tmp_path):
    """
    The map is the leakage guard, so an unmapped component must fail rather
    than become its own group: a fold that holds out an unidentified string
    holds out nothing identifiable.
    """
    module = _labels_module()
    path = tmp_path / "map.tsv"
    path.write_text("raw\tsymbols\tkind\tnote\nGSPT1\tGSPT1\tpoi\t\n")
    table = module.load_target_map(path)
    with pytest.raises(SystemExit, match="WEE1"):
        module.resolve_target("GSPT1;WEE1", table)


def test_a_non_poi_component_contributes_no_symbols_and_is_reported(tmp_path):
    module = _labels_module()
    path = tmp_path / "map.tsv"
    path.write_text(
        "raw\tsymbols\tkind\tnote\n"
        "GSPT1\tGSPT1\tpoi\t\n"
        "GFP\tGFP\tnon_human\t\n"
        "Ubiquitin\t-\tambiguous\t\n"
    )
    table = module.load_target_map(path)
    symbols, kind, dropped = module.resolve_target("GSPT1;GFP;Ubiquitin", table)
    assert symbols == frozenset({"GSPT1"})
    assert kind == "poi"
    assert sorted(dropped) == ["ambiguous: Ubiquitin", "non_human: GFP"]
    # Nothing resolvable at all is the case the caller drops.
    symbols, kind, _ = module.resolve_target("GFP;Ubiquitin", table)
    assert symbols == frozenset() and kind == "excluded"


def test_series_grouping_holds_out_whole_publications():
    """
    A Murcko scaffold does not separate a congeneric series, so `series` is
    the only grouping that can hold one out. It must group on the column
    verbatim, with no union-find: two publications that happen to share a
    character are not one series.
    """
    smiles = ["CCO", "CCN", "CCC", "CCCl"]
    keys = train_surrogate.group_keys(
        smiles, "series", column=["WO-1", "WO-1", "WO-2", "WO-2;3"]
    )
    assert keys == ["WO-1", "WO-1", "WO-2", "WO-2;3"]
    assert len(set(keys)) == 3


def test_series_grouping_without_the_column_refuses_rather_than_inventing_one():
    with pytest.raises(SystemExit, match="group-column"):
        train_surrogate.group_keys(["CCO", "CCN"], "series")
    with pytest.raises(SystemExit, match="empty series column"):
        train_surrogate.group_keys(["CCO", "CCN"], "series", column=["WO-1", "  "])


def test_the_descriptors_ablation_drops_the_fingerprint_from_both_sides(tmp_path):
    """
    The ablation is the baseline a chemotype classifier has to clear, so it
    has to be a real fit the oracle can load, not a number printed once. The
    two featurizers differ by 2,048 columns; if only the trainer honored the
    flag, sklearn would raise on the width at scoring time rather than here,
    and the message would name the shape instead of the cause.
    """
    out, stdout = _fit_table(
        tmp_path, with_cv=False, extra_args=("--features", "descriptors")
    )
    assert "0 fingerprint" in stdout
    assert "THIS IS THE ABLATION" in stdout
    with out.open("rb") as handle:
        payload = pickle.load(handle)
    assert payload["featurization"]["use_fingerprint"] is False
    # 9 descriptors + the cell_line indicator, and no 2048-bit block.
    assert payload["n_features"] == len(train_surrogate.DESCRIPTORS) + 1
    # The oracle has to agree, or the pickle is unscoreable.
    assert _oracle(out).predict(["CCO", "c1ccccc1"]) == pytest.approx(
        _oracle(out).predict(["CCO", "c1ccccc1"])
    )
    assert len(_oracle(out).predict(["CCO"])) == 1


def test_the_threshold_table_reads_out_of_fold_not_the_shipped_model():
    """
    `success_threshold` is a claim about what a score means, and the shipped
    model is refitted on all rows, so a threshold read off it is a threshold
    on memorization. The table must therefore come from the out-of-fold
    predictions, and it must pick the LOWEST threshold clearing the target
    precision -- picking the highest would trade away most of the molecules
    for a precision gain the data does not support.
    """
    # 10 positives scored high, 10 negatives scored low, with four negatives
    # placed so that precision crosses 0.90 exactly between 0.60 and 0.70.
    out_of_fold = np.array(
        [0.95] * 10 + [0.65] * 4 + [0.1] * 6,
        dtype=float,
    )
    labels = np.array([1] * 10 + [0] * 4 + [0] * 6)
    # One cluster per molecule, so per-molecule and per-group precision
    # coincide and this case isolates the lowest-versus-highest pick. The
    # weighting itself is tested separately below.
    clusters = [f"c{i}" for i in range(len(labels))]
    table = train_surrogate._threshold_table(out_of_fold, labels, clusters)
    assert table["chosen"] == 0.70, table["chosen"]
    by_threshold = {row["threshold"]: row for row in table["rows"]}
    assert by_threshold[0.70]["n_called"] == 10
    assert by_threshold[0.70]["precision"] == pytest.approx(1.0)
    # 0.60 sweeps in the four negatives: 10/14 is below the 0.90 target.
    assert by_threshold[0.60]["n_called"] == 14
    assert by_threshold[0.60]["precision"] == pytest.approx(10 / 14)


def test_an_unscored_row_is_excluded_from_the_threshold_table():
    """
    A row no fold scored carries NaN, and NaN >= threshold is False in numpy,
    so it would silently count as a molecule the reward declined rather than
    one it never saw -- deflating recall with nothing printed.
    """
    out_of_fold = np.array([0.95, 0.95, np.nan, 0.05], dtype=float)
    labels = np.array([1, 1, 1, 0])
    clusters = ["a", "b", "c", "d"]
    table = train_surrogate._threshold_table(out_of_fold, labels, clusters)
    rows = {row["threshold"]: row for row in table["rows"]}
    # Three rows scored, two of them positive, and both are called at 0.90.
    assert rows[0.90]["recall"] == pytest.approx(1.0)
    # The unscored row's cluster must not be counted either.
    assert rows[0.90]["n_clusters_called"] == 2


def test_a_table_with_one_class_returns_nothing_rather_than_a_perfect_score():
    one = ["A", "B"]
    assert (
        train_surrogate._threshold_table(np.array([0.9, 0.8]), np.array([1, 1]), one)
        is None
    )
    assert (
        train_surrogate._threshold_table(np.array([0.9, 0.8]), np.array([0, 0]), one)
        is None
    )


def test_the_threshold_table_weights_by_cluster_not_by_molecule():
    """
    The defect this guards shipped. A classifier's out-of-fold precision was
    reported per molecule over a dataset whose independent unit is the source
    publication: on the GSPT1 label every one of 225 publications is
    single-class, 499 molecules called at 0.70 came from 17 publications, and
    one patent was 48% of the estimate. Molecule-weighted precision read
    0.926 and publication-weighted 0.706, with 5 of 17 publications entirely
    misclassified, so three configs claimed "nine in ten" on a number that
    was one patent repeated 240 times.

    The regression path already clustered its bootstrap for a far milder
    version of this; see `clustered_bootstrap_margin`.
    """
    # Cluster A is right and large, cluster B is wrong and small. Molecule
    # weighting hides B entirely; cluster weighting cannot.
    out_of_fold = np.array([0.95] * 10 + [0.95], dtype=float)
    labels = np.array([1] * 10 + [0])
    clusters = ["A"] * 10 + ["B"]
    table = train_surrogate._threshold_table(out_of_fold, labels, clusters)
    row = {r["threshold"]: r for r in table["rows"]}[0.90]
    assert row["precision"] == pytest.approx(10 / 11), "molecule-weighted"
    assert row["precision_clustered"] == pytest.approx(0.5), (
        "cluster-weighted precision must give each cluster one vote; got "
        f"{row['precision_clustered']}"
    )
    assert row["n_clusters_called"] == 2
    assert row["n_clusters_all_wrong"] == 1


def test_the_threshold_table_interval_is_clustered_and_wider():
    """
    A clustered interval on the real unit was 8.2x wider than the per-molecule
    one on the shipped fit ([0.658, 0.996] against [0.904, 0.948]). An
    interval computed over molecules is not a wider-or-narrower estimate of
    the same thing; it is an interval for a sample size the data does not
    have.
    """
    # Five clusters, one of them wrong, sizes skewed so molecule weighting
    # understates the spread.
    out_of_fold, labels, clusters = [], [], []
    for name, size, label in (
        ("A", 40, 1),
        ("B", 5, 1),
        ("C", 5, 1),
        ("D", 5, 1),
        ("E", 5, 0),
    ):
        out_of_fold += [0.95] * size
        labels += [label] * size
        clusters += [name] * size
    table = train_surrogate._threshold_table(
        np.array(out_of_fold), np.array(labels), clusters
    )
    row = {r["threshold"]: r for r in table["rows"]}[0.90]
    lo, hi = row["precision_ci"]
    assert lo < row["precision"], (
        "the clustered lower bound must fall below the molecule-weighted "
        f"point estimate {row['precision']:.3f}; got {lo:.3f}"
    )
    # Resampling 5 clusters has to admit the possibility of drawing the bad one
    # more than once, so the interval cannot be degenerate.
    assert hi - lo > 0.1, f"interval [{lo:.3f}, {hi:.3f}] is too tight to be clustered"


def test_no_threshold_meeting_the_target_is_said_rather_than_defaulted():
    """
    On the real fit no threshold reaches 90% cluster-weighted precision, so
    the function must report that and choose nothing. Returning a threshold
    anyway is how 0.7 came to be described as 'the lowest reaching 90%
    precision' when it reaches 0.706.
    """
    # The case has to DISCRIMINATE: per molecule this is 10/11 = 0.909, which
    # clears a 0.90 target, while per group it is mean(1.0, 0.0) = 0.5, which
    # does not. A target met on one weighting and missed on the other is the
    # only shape that catches the function choosing on the wrong one.
    out_of_fold = np.array([0.95] * 11, dtype=float)
    labels = np.array([1] * 10 + [0])
    clusters = ["A"] * 10 + ["B"]
    table = train_surrogate._threshold_table(
        out_of_fold, labels, clusters, target_precision=0.90
    )
    row = {r["threshold"]: r for r in table["rows"]}[0.90]
    assert row["precision"] >= 0.90, "per-molecule precision must clear the target"
    assert row["precision_clustered"] < 0.90, "per-group precision must miss it"
    assert table["chosen"] is None, (
        "nothing may be chosen when only the per-molecule figure clears the "
        f"target; chose {table['chosen']}"
    )


def test_the_clustered_interval_brackets_the_quantity_it_labels():
    """
    Caught by the ablation row printing a point estimate of 0.405 inside a
    stated interval of [0.455, 0.899]: the bootstrap resampled clusters but
    then pooled their rows and took one molecule-weighted mean, so the
    interval belonged to a different quantity than the column it sat beside.
    A resampled statistic has to be the same functional as the estimate.
    """
    # Clusters of wildly unequal size, so molecule- and cluster-weighted
    # precision are far apart: per molecule 40/50 = 0.80, per cluster
    # mean(1,0,0,0,0) = 0.20.
    out_of_fold, labels, clusters = [], [], []
    for name, size, label in (
        ("A", 40, 1),
        ("B", 2, 0),
        ("C", 2, 0),
        ("D", 3, 0),
        ("E", 3, 0),
    ):
        out_of_fold += [0.95] * size
        labels += [label] * size
        clusters += [name] * size
    table = train_surrogate._threshold_table(
        np.array(out_of_fold), np.array(labels), clusters
    )
    row = {r["threshold"]: r for r in table["rows"]}[0.90]
    low, high = row["precision_ci"]
    assert row["precision"] == pytest.approx(0.80), "per molecule"
    assert row["precision_clustered"] == pytest.approx(0.20), "per cluster"
    assert low <= row["precision_clustered"] <= high, (
        f"the interval [{low:.3f}, {high:.3f}] must bracket the per-group "
        f"estimate {row['precision_clustered']:.3f}, not the per-molecule one"
    )
    assert high < row["precision"], (
        "an interval that reaches the molecule-weighted figure is still the "
        "wrong quantity"
    )


# `spearman` was `nan` for two unrelated reasons: a held-out fold whose labels
# are constant, which makes rho undefined, and a failure inside `spearmanr`.
# KRAS Dmax fold 2 is the real instance of the first. Both printed as `nan`,
# so a committed fold report could not be read as either one. Mutation-tested:
# restoring the bare `except Exception: rho = float("nan")` fails the two
# undefined cases. The third passes under both, by design -- a defined rho was
# never the broken half, and it is here to pin that the reason stays None.


def test_a_constant_held_out_fold_reports_rho_undefined_with_its_reason():
    truth = [3.0, 3.0, 3.0, 3.0]
    report = train_surrogate.regression_report(truth, [1.0, 2.0, 3.0, 4.0], [2.0, 4.0])
    assert np.isnan(report["spearman"])
    assert report["spearman_undefined"] is not None, (
        "a constant held-out label vector makes rho undefined, and saying so "
        "is the whole difference from a failed computation"
    )
    assert "constant" in report["spearman_undefined"]
    assert train_surrogate.rho_text(report) == "rho undefined"


def test_constant_predictions_are_reported_against_the_predictions():
    report = train_surrogate.regression_report(
        [1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0], [2.0, 4.0]
    )
    assert np.isnan(report["spearman"])
    assert "predictions" in report["spearman_undefined"], (
        "a model that returns one value for every molecule is a different "
        "defect from a label column that does"
    )


def test_a_defined_rho_carries_no_reason_and_still_prints_as_a_number():
    report = train_surrogate.regression_report(
        [1.0, 2.0, 3.0, 4.0], [1.5, 1.9, 3.2, 4.4], [2.0, 4.0]
    )
    assert report["spearman"] == pytest.approx(1.0)
    assert report["spearman_undefined"] is None
    assert train_surrogate.rho_text(report) == "rho +1.000"
