"""
Every behavior-selecting guard, triggered on the path real jobs take.

Justification for a sixth test file: the guards these cover are correct code
that review passes and that does not run. Two shipped dead because the check
sat where a value is read from a config layer, and almost every parameter is
inherited rather than set, so the check ran on the rare path and skipped the
common one. A seventh guard raised only after the model was built, and an
eighth only after a preprocess job had scanned every molecule. None of those
is visible in the file; the only way to know a guard works is to construct the
input it rejects and watch it fire.

Every case below INHERITS the bad value from the experiment layer rather than
setting it in the job's own config, because that is the path that was dead.
"""

import shutil
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

_REPO = Path(__file__).resolve().parent.parent
for _p in (_REPO / "src/graphinvent", _REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from parameters import config

# A minimal preprocessing.yaml: a dataset's recorded feature vocabulary.
VOCABULARY = {
    "atom_types": ["C", "N", "O"],
    "formal_charge": [0],
    "imp_H": [0, 1, 2, 3],
    "chirality": ["None", "R", "S"],
    "max_n_nodes": 10,
    "use_aromatic_bonds": True,
    "use_canon": True,
    "use_chirality": False,
    "use_explicit_H": False,
    "ignore_H": False,
}


@pytest.fixture
def workspace():
    root = Path(tempfile.mkdtemp())
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _dataset(root, name="ds", split_type="scaffold", **overrides):
    """A dataset directory: the source corpus at its root, the splits and the
    recorded vocabulary in the per-strategy subdirectory every job reads."""
    directory = root / "data" / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "corpus.smi").write_text("SMILES\nCCO\n")
    split_dir = directory / f"split_{split_type}"
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "preprocessing.yaml").write_text(
        yaml.safe_dump({**VOCABULARY, **overrides})
    )
    for split in ("train.smi", "valid.smi", "test.smi"):
        (split_dir / split).write_text("SMILES\nCCO\n")
    return directory


def _job(root, job_config, experiment_config=None):
    job = root / "exp" / "jobs" / "j"
    job.mkdir(parents=True, exist_ok=True)
    (job / "config.yaml").write_text(yaml.safe_dump(job_config))
    if experiment_config:
        (root / "exp" / "experiment.yaml").write_text(yaml.safe_dump(experiment_config))
    return job


def _resolve(job):
    return config.derive(config.resolve(job))


@pytest.mark.parametrize(
    "key,bad,expected",
    [
        ("split_type", "butina", "split strategy"),
        ("sample_mode", "sampl", "sampling mode"),
        ("device", "tpu", "device"),
        ("condition_type", "film", "condition_type"),
        ("n_workers", 4, "n_workers"),
    ],
)
def test_a_behavior_selecting_key_is_rejected_when_inherited(
    workspace, key, bad, expected
):
    dataset = _dataset(workspace)
    job = _job(
        workspace,
        {
            "job_type": "preprocess",
            "dataset_dir": str(dataset),
            "smiles_file": str(dataset / "corpus.smi"),
        },
        {key: bad},
    )
    with pytest.raises((ValueError, NotImplementedError)) as caught:
        _resolve(job)
    message = " ".join(str(caught.value).split())
    assert expected.lower() in message.lower()
    assert str(bad) in message, "the message must name the value it rejected"


def test_the_custom_split_raises_before_any_molecule_is_read(workspace):
    """AGENTS.md: a hook with no implementation, and selecting it raises.

    It used to raise inside `split_smiles_file`, after a preprocess job had
    scanned the whole corpus to build the feature vocabulary.
    """
    dataset = _dataset(workspace)
    job = _job(
        workspace,
        {
            "job_type": "preprocess",
            "dataset_dir": str(dataset),
            "smiles_file": str(dataset / "corpus.smi"),
        },
        {"split_type": "custom"},
    )
    with pytest.raises(NotImplementedError) as caught:
        config.resolve(job)
    assert "custom" in str(caught.value)


def _checkpoint(root, **trained_with):
    checkpoints = root / "prior" / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    (checkpoints / "m.pth").write_text("not a real checkpoint")
    results = root / "prior" / "results"
    results.mkdir(parents=True, exist_ok=True)
    results.joinpath("config.resolved.yaml").write_text(
        yaml.safe_dump({**VOCABULARY, **trained_with})
    )
    return checkpoints / "m.pth"


def _generate_job(root, dataset, checkpoint, conditions=None):
    return _job(
        root,
        {
            "job_type": "generate",
            "sample_mode": "generate",
            "dataset_dir": str(dataset),
            "pretrained_model_path": str(checkpoint),
            **({"sample_conditions": conditions} if conditions else {}),
        },
    )


def test_a_transposed_property_order_is_refused(workspace):
    """The hazard that writes a byte-identical file.

    The order is positional in two places, so a transposed declaration
    conditions on one property and reports it as another. Nothing about the
    stored data differs.
    """
    conditioning = {"source": "smiles_file"}
    dataset = _dataset(
        workspace,
        condition_dim=2,
        conditioning={"properties": ["pLogS", "MW"], **conditioning},
    )
    checkpoint = _checkpoint(
        workspace,
        condition_dim=2,
        conditioning={"properties": ["MW", "pLogS"], **conditioning},
    )
    job = _generate_job(workspace, dataset, checkpoint, {"pLogS": 1.0, "MW": 300.0})
    with pytest.raises(ValueError) as caught:
        _resolve(job)
    message = " ".join(str(caught.value).split())
    assert "different order" in message
    assert "pLogS" in message and "MW" in message


def test_a_conditional_dataset_warm_starts_from_an_unconditional_checkpoint(
    workspace,
):
    """
    The case that blocked all three conditional experiments.

    Every one of them resumes from its program's unconditional prior, which the
    starting-convention table requires, while `condition_dim` is fixed by the
    dataset. The guard read that pair as an architecture conflict and raised,
    so no conditional model could be trained as configured. It is a warm start:
    the conditional model is a strict superset of the unconditional one.
    """
    conditioning = {"properties": ["is_ar", "is_btk"], "source": "smiles_file"}
    dataset = _dataset(workspace, condition_dim=2, conditioning=conditioning)
    checkpoint = _checkpoint(workspace, condition_dim=0)
    job = _generate_job(workspace, dataset, checkpoint, {"is_ar": 1.0, "is_btk": 0.0})

    resolved = _resolve(job)

    # The dataset's conditioning survives, and the warm start is recorded
    # rather than inferred downstream.
    assert resolved.condition_dim == 2
    assert resolved.conditioning["properties"] == ["is_ar", "is_btk"]
    assert resolved.conditional_warm_start is True


def test_two_disagreeing_conditionings_are_still_refused(workspace):
    """
    The direction that remains an error, and the reason it has to.

    Slot i of this dataset's condition vector is not slot i of the one the
    checkpoint was trained on, so the condition means something different on
    each side and no shape, count or checksum differs.
    """
    source = {"source": "smiles_file"}
    dataset = _dataset(
        workspace,
        condition_dim=2,
        conditioning={"properties": ["is_ar", "is_btk"], **source},
    )
    checkpoint = _checkpoint(
        workspace,
        condition_dim=2,
        conditioning={"properties": ["is_kras", "is_smarca2"], **source},
    )
    job = _generate_job(workspace, dataset, checkpoint, {"is_ar": 1.0, "is_btk": 0.0})
    # The property-order guard reaches it first, which is the sharper message.
    with pytest.raises(ValueError) as caught:
        _resolve(job)
    message = " ".join(str(caught.value).split())
    assert "is_ar" in message and "is_kras" in message


def test_a_conditional_checkpoint_is_not_a_warm_start_for_a_wider_dataset(workspace):
    """
    Three classes into a two-class checkpoint is not a warm start either: the
    existing condition columns already carry a meaning the new panel changes.
    """
    source = {"source": "smiles_file"}
    dataset = _dataset(
        workspace,
        condition_dim=3,
        conditioning={"properties": ["is_ar", "is_btk", "is_kras"], **source},
    )
    checkpoint = _checkpoint(
        workspace,
        condition_dim=2,
        conditioning={"properties": ["is_ar", "is_btk"], **source},
    )
    job = _generate_job(workspace, dataset, checkpoint)
    with pytest.raises(ValueError):
        _resolve(job)


def test_the_same_order_is_accepted(workspace):
    """The control. A guard that rejects everything is not a guard."""
    conditioning = {"properties": ["pLogS", "MW"], "source": "smiles_file"}
    dataset = _dataset(workspace, condition_dim=2, conditioning=conditioning)
    checkpoint = _checkpoint(workspace, condition_dim=2, conditioning=conditioning)
    job = _generate_job(workspace, dataset, checkpoint, {"pLogS": 1.0, "MW": 300.0})
    _resolve(job)


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({"atom_types": ["O", "N", "C"]}, "SAME VALUES, DIFFERENT ORDER"),
        ({"atom_types": ["C", "N", "O", "S"]}, "atom_types"),
        ({"use_chirality": True}, "use_chirality"),
    ],
)
def test_a_feature_vocabulary_mismatch_is_refused(workspace, overrides, expected):
    """These set the model's parameter shapes and come from the dataset.

    No config layer sets `atom_types`, so the checkpoint comparison that keys
    on explicitly-set values never saw them. A reordered vocabulary of the same
    size does not crash on load: the model reads every atom as a different
    element and the job completes.
    """
    dataset = _dataset(workspace)
    checkpoint = _checkpoint(workspace, **overrides)
    job = _generate_job(workspace, dataset, checkpoint)
    with pytest.raises(ValueError) as caught:
        _resolve(job)
    assert expected in " ".join(str(caught.value).split())


def test_different_max_n_nodes_is_allowed_across_checkpoint_transfer(workspace):
    """
    `ActionProbReadout` is node-equivariant, so no learned weight depends on
    `max_n_nodes` and a checkpoint trained at one cap can transfer directly to
    a dataset padded to a larger cap.
    """
    dataset = _dataset(workspace, max_n_nodes=54)
    checkpoint = _checkpoint(workspace, max_n_nodes=10)
    job = _generate_job(workspace, dataset, checkpoint)
    resolved = _resolve(job)
    assert resolved.max_n_nodes == 54


def test_a_requested_class_outside_the_panel_is_refused(workspace):
    """It was dropped silently, leaving that slot at zero."""
    conditioning = {"properties": ["is_a", "is_b"], "source": "smiles_file"}
    dataset = _dataset(workspace, condition_dim=2, conditioning=conditioning)
    checkpoint = _checkpoint(workspace, condition_dim=2, conditioning=conditioning)
    job = _generate_job(workspace, dataset, checkpoint, {"is_a": 1.0, "is_typo": 0.0})
    with pytest.raises(ValueError) as caught:
        _resolve(job)
    message = " ".join(str(caught.value).split())
    assert "is_typo" in message and "is_a" in message


def _preprocess_job(workspace, dataset, **overrides):
    return _job(
        workspace,
        {
            "job_type": "preprocess",
            "dataset_dir": str(dataset),
            "smiles_file": str(dataset / "corpus.smi"),
            "split_type": "scaffold",
            "train_frac": 0.8,
            "valid_frac": 0.1,
            "seed": 1,
            **overrides,
        },
    )


def _record_split_as_built(constants, split_dir):
    """Write the preprocessing.yaml a completed run would have written.

    Built from the resolved constants rather than a literal, so the recorded
    vocabulary is the one this corpus actually detects and the only thing a
    later job can differ on is what that job changed.
    """
    from Workflow import Workflow

    recorded = {key: getattr(constants, key) for key in Workflow.VOCABULARY_KEYS}
    recorded["max_n_nodes"] = constants.max_n_nodes
    recorded["use_chirality"] = constants.use_chirality
    recorded["seed"] = constants.seed
    recorded["split"] = {
        "strategy": constants.split_type,
        "train_frac": constants.train_frac,
        "valid_frac": constants.valid_frac,
    }
    (split_dir / "preprocessing.yaml").write_text(yaml.safe_dump(recorded))


def _guard(constants):
    from Workflow import Workflow

    workflow = Workflow.__new__(Workflow)
    workflow.constants = constants
    return workflow._guard_existing_split(constants.split_dir)


@pytest.mark.parametrize(
    "override, expected",
    [
        ({"seed": 99}, "seed"),
        ({"train_frac": 0.5}, "train_frac"),
        ({"valid_frac": 0.05}, "valid_frac"),
        ({"max_n_nodes": 2}, "max_n_nodes"),
        # FALSE, not True. This case compares a job against a split set recorded
        # from the RESOLVED constants, and the default became True on 2026-12-18 --
        # so overriding to True stopped being a change and the guard correctly did
        # not fire. What is under test is that a split set built at one chirality
        # setting is refused by a job at the other; the direction is incidental.
        # The identically-worded case at line ~274 stays True, because that test
        # builds its checkpoint from VOCABULARY, which pins use_chirality False.
        ({"use_chirality": False}, "use_chirality"),
    ],
)
def test_rebuilding_a_split_set_under_different_parameters_is_refused(
    workspace, override, expected
):
    """A split set is identified by split_type, seed, train_frac, valid_frac,
    max_n_nodes and use_chirality.

    Preprocessing a dataset a second time under different parameters used to
    move the existing splits into `_previous_run_<timestamp>/` and write new
    ones, so a model trained against one split was then evaluated against
    another's test split with nothing failing. The guard runs however the job
    was launched, not only under restart, because the harm is overwriting a
    split other jobs have already been evaluated against. `max_n_nodes` and
    `use_chirality` are in the fatal set because both act before the split:
    one drops oversized molecules, the other is the deduplication key.
    """
    dataset = _dataset(workspace)
    as_built = _resolve(_preprocess_job(workspace, dataset))
    _record_split_as_built(as_built, Path(as_built.split_dir))

    changed = _resolve(_preprocess_job(workspace, dataset, **override))
    with pytest.raises(ValueError) as caught:
        _guard(changed)
    message = " ".join(str(caught.value).split())
    assert expected in message and "new dataset_dir" in message


def test_rebuilding_a_split_set_under_the_same_parameters_is_allowed(workspace):
    """The legitimate re-run, which must not be caught by the guard above."""
    dataset = _dataset(workspace)
    as_built = _resolve(_preprocess_job(workspace, dataset))
    _record_split_as_built(as_built, Path(as_built.split_dir))

    assert _guard(_resolve(_preprocess_job(workspace, dataset))) is True


def test_a_changed_vocabulary_rebuilds_rather_than_raising(workspace):
    """A vocabulary change makes a half-built HDF5 unresumable but moves no
    molecule between splits, so it must not be fatal."""
    dataset = _dataset(workspace)
    as_built = _resolve(_preprocess_job(workspace, dataset))
    split_dir = Path(as_built.split_dir)
    _record_split_as_built(as_built, split_dir)

    recorded = yaml.safe_load((split_dir / "preprocessing.yaml").read_text())
    recorded["decoding_route"] = "dfs"
    (split_dir / "preprocessing.yaml").write_text(yaml.safe_dump(recorded))

    assert _guard(_resolve(_preprocess_job(workspace, dataset))) is False


# ---------------------------------------------------------------------------
# The reward is a product of components and every component must already be a
# desirability in [0, 1]. An oracle that declares no `transform` asserts it
# returns one; nothing used to check, and the value was clamped instead. A
# pDC50 oracle left without a transform therefore scored every molecule above
# 1.0 as exactly 1.0 -- the whole potency range flattened into one value, no
# gradient, nothing raised. Mutation-tested: restoring the old
# `lambda v: max(0.0, min(1.0, float(v)))` fails
# `test_an_undeclared_transform_refuses_a_value_outside_zero_one` and nothing
# else -- the other four pass under both, by design. They pin the behavior the
# change must not alter: a probability still goes through untouched, float
# noise is still tolerated, an explicit `identity` still clamps, and a
# declared transform still scales.


def _oracle(transform, values, name="pdc50_activity", direction="maximize"):
    """A BaseOracle subclass returning `values`, built through the real base."""
    from oracles._base import BaseOracle

    class _Fixed(BaseOracle):
        def predict(self, smiles):
            return list(values)

    return _Fixed(name=name, transform=transform, direction=direction)


def test_an_undeclared_transform_refuses_a_value_outside_zero_one():
    oracle = _oracle(None, [8.47])
    with pytest.raises(ValueError) as excinfo:
        oracle(["CCO"])
    message = str(excinfo.value)
    assert "pdc50_activity" in message, "the message must name the oracle"
    assert "8.47" in message, "and the value that gave it away"
    assert "transform" in message, "and what to declare to fix it"


def test_an_undeclared_transform_accepts_a_probability():
    # The legitimate no-transform case: a classifier already reports [0, 1].
    assert _oracle(None, [0.0, 0.73, 1.0])(["a", "b", "c"]) == [0.0, 0.73, 1.0]


def test_a_probability_a_hair_over_one_is_tolerated_not_refused():
    # Float noise out of predict_proba is not a scale error.
    (score,) = _oracle(None, [1.0 + 1e-9])(["CCO"])
    assert score == 1.0


def test_an_explicit_identity_still_clamps():
    # Declaring `identity` states that clamping is intended, so it is not the
    # forgotten-transform case and must keep its old behavior.
    assert _oracle({"type": "identity"}, [8.47])(["CCO"]) == [1.0]


def test_a_declared_transform_scales_rather_than_clamping():
    # The configured PROTAC path: pDC50 5.0 -> 0.0, 10.0 -> 1.0, 6.0 -> 0.2.
    oracle = _oracle({"type": "clipped_linear", "low": 5.0, "high": 10.0}, [6.0])
    assert oracle(["CCO"]) == [pytest.approx(0.2)]


def test_a_degenerate_clipped_linear_window_is_refused():
    # low == high used to return 1.0 at exactly `low` and 0.0 everywhere else,
    # so for a maximize objective every value ABOVE the target scored zero and a
    # better oracle value scored worse. `step` is the transform for a threshold.
    from oracles._transform import _clipped_linear

    with pytest.raises(ValueError) as error:
        _clipped_linear(7.0, 5.0, 5.0)
    message = str(error.value)
    assert "clipped_linear" in message, "names the transform"
    assert "step" in message, "and what to declare instead"


def test_success_threshold_is_not_inherited_from_a_default():
    # AGENTS.md sets `success_threshold` per experiment "because a number nobody
    # chose is worse than no number". It used to fall back to 0.0, and since
    # every score component is a desirability in [0, 1], that made
    # `success_rate` exactly 1.0 for every molecule: a perfect-looking number
    # out of an unset key.
    from metrics._core import MissingInput
    from metrics._run import _success_threshold

    class _NoThreshold:
        pass

    with pytest.raises(MissingInput) as error:
        _success_threshold(_NoThreshold())
    assert "success_threshold" in str(error.value)

    class _WithThreshold:
        success_threshold = 0.7

    assert _success_threshold(_WithThreshold()) == 0.7


# ---------------------------------------------------------------------------
# Environment expansion in config values
#
# Justification: `config/defaults.yaml` ships `account: ${NAISS_PROJECT}` and
# `container_gpu` / `container_cpu` as `${GI2_SIF_GPU}` / `${GI2_SIF_CPU}`, so
# that running on a cluster edits no tracked file -- this repository is public
# and a project name identifies a funded allocation. That makes the expansion
# load-bearing, and its dangerous failure is not the obvious one. An unset
# variable resolving to "" is caught, because `submit.py`'s
# `if not slurm["account"]` guard treats an empty string as falsy. An
# unexpanded LITERAL `${NAISS_PROJECT}` is truthy, so it walks straight past
# that guard and renders `#SBATCH -A ${NAISS_PROJECT}-gpu`, which sbatch
# rejects at submission -- on a preprocess-then-train chain, after the
# preprocess job has already run. Nothing else in the suite reads
# config/defaults.yaml's own values, so a regression here would be invisible on
# a laptop, where the variables are unset and null is the correct answer either
# way.
#
# The account-suffix and two-image cases below guard the Arrhenius contract
# added 2026-12-16: the account string must end in `-gpu` for the GPU partition
# and `-cpu` for the CPU one, and the two partitions are two ARCHITECTURES, so
# a GPU job must carry the aarch64 image and a CPU job the x86-64 one. Getting
# either backwards is not a crash: a mismatched account is rejected at
# submission, and a mismatched image fails as an exec format error inside a job
# that has already queued and waited.
# ---------------------------------------------------------------------------


class TestEnvironmentExpansion:
    # ONE resolvable job, rendered twice with `gpus` forced either way. What is
    # under test is `submit.py`'s derivation of the partition, the account
    # suffix and the image FROM `gpus` -- not any particular job's config -- and
    # since every job that reads a committed dev corpus declares `device: cpu`
    # and so `gpus: 0`, there is no resolvable GPU job to point at. Naming one
    # anyway is what broke these tests on 2026-12-16, when the 24 jobs that
    # declared `device: cpu` without `gpus: 0` were corrected and the fixture
    # became a CPU job.
    _JOB = "experiments/tutorial_preprocess/jobs/debug"

    def _defaults(self):
        from parameters.config import _read_yaml

        return _read_yaml(_REPO / "config/defaults.yaml")

    def _set_env(self, monkeypatch, accounts="base"):
        monkeypatch.delenv("ARR_GPU", raising=False)
        monkeypatch.delenv("ARR_CPU", raising=False)
        monkeypatch.delenv("NAISS_PROJECT", raising=False)
        if accounts in ("base", "both"):
            monkeypatch.setenv("NAISS_PROJECT", "naiss-test-1")
        if accounts in ("pair", "both"):
            monkeypatch.setenv("ARR_GPU", "naiss-pair-9-gpu")
            monkeypatch.setenv("ARR_CPU", "naiss-pair-9-cpu")
        monkeypatch.setenv("GI2_SIF_GPU", "/nobackup/x/me/gi2-aarch64.sif")
        monkeypatch.setenv("GI2_SIF_CPU", "/nobackup/x/me/gi2-x86_64.sif")

    def _render(self, gpus):
        """Render `_JOB` as a GPU job (`gpus=1`) or a CPU one (`gpus=0`)."""
        sys.path.insert(0, str(_REPO))
        import submit
        from parameters import config

        params = config.resolve(_REPO / self._JOB)
        params["slurm"]["gpus"] = gpus
        return submit.render_slurm_script(params)

    def _gpu(self):
        return self._render(gpus=1)

    def _cpu(self):
        return self._render(gpus=0)

    def test_unset_resolves_to_none_not_empty_and_not_literal(self, monkeypatch):
        for var in ("NAISS_PROJECT", "ARR_GPU", "ARR_CPU", "GI2_SIF_GPU", "GI2_SIF_CPU"):
            monkeypatch.delenv(var, raising=False)
        slurm = self._defaults()["slurm"]
        assert slurm["account"] is None
        assert slurm["account_gpu"] is None
        assert slurm["account_cpu"] is None
        assert slurm["container_gpu"] is None
        assert slurm["container_cpu"] is None

    def test_set_values_are_substituted(self, monkeypatch):
        self._set_env(monkeypatch)
        slurm = self._defaults()["slurm"]
        assert slurm["account"] == "naiss-test-1"
        assert slurm["container_gpu"] == "/nobackup/x/me/gi2-aarch64.sif"
        assert slurm["container_cpu"] == "/nobackup/x/me/gi2-x86_64.sif"

    def test_no_unexpanded_literal_ever_reaches_a_rendered_script(self, monkeypatch):
        """
        The failure this file exists for: a truthy value that is not a real
        account walks past `submit.py`'s emptiness guard and reaches sbatch.

        Asserted over THE NAMES `config/defaults.yaml` ITSELF DECLARES, read out
        of the file rather than listed here, so a `${NEW_THING}` added to a
        config value is covered without touching this test. A blanket
        `"${" not in script` was the original form and became wrong on
        2026-12-16, when the template gained
        `MPLCONFIGDIR="${TMPDIR:-/tmp}/..."`: shell variables belong in the
        rendered script and are expanded by the shell at run time, which is the
        opposite of the failure being guarded.
        """
        import re

        self._set_env(monkeypatch)
        script = self._gpu()

        declared = set(
            re.findall(
                r"\$\{(\w+)\}",
                (_REPO / "config/defaults.yaml").read_text(),
            )
        )
        assert declared, "no ${VAR} in config/defaults.yaml; this test is inert"
        leaked = sorted(n for n in declared if "${" + n + "}" in script)
        assert not leaked, f"config variables reached run.sbatch unexpanded: {leaked}"
        assert "#SBATCH -A naiss-test-1-gpu" in script

    def test_account_unset_still_raises_rather_than_rendering(self, monkeypatch):
        """
        A laptop sets none of the three account variables, so the guard has to
        fire there rather than rendering `#SBATCH -A ` and letting sbatch reject
        the job after the preprocess job in the chain has run.
        """
        for var in ("NAISS_PROJECT", "ARR_GPU", "ARR_CPU"):
            monkeypatch.delenv(var, raising=False)
        sys.path.insert(0, str(_REPO))
        import submit
        from parameters import config

        with pytest.raises(ValueError, match="No SLURM account for this job"):
            submit.render_slurm_script(config.resolve(_REPO / self._JOB))

    def test_the_account_suffix_follows_the_partition(self, monkeypatch):
        """
        Arrhenius charges the GPU nodes to `<project>-gpu` and the CPU and fat
        nodes to `<project>-cpu`, and rejects a submission whose account does
        not match the partition it asks for.
        """
        self._set_env(monkeypatch)
        gpu, cpu = self._gpu(), self._cpu()
        assert "#SBATCH -A naiss-test-1-gpu" in gpu
        assert "#SBATCH -p gpu" in gpu
        assert "#SBATCH -A naiss-test-1-cpu" in cpu
        assert "#SBATCH -p cpu" in cpu
        # And never both, in either direction.
        assert "-A naiss-test-1-cpu" not in gpu
        assert "-A naiss-test-1-gpu" not in cpu

    def test_an_account_that_already_carries_a_suffix_is_left_alone(
        self, monkeypatch
    ):
        """
        An explicit override, and the Berzelius variant, set the whole string.
        Appending a second suffix would produce `<project>-gpu-gpu`.
        """
        self._set_env(monkeypatch)
        monkeypatch.setenv("NAISS_PROJECT", "naiss-test-1-gpu")
        assert "#SBATCH -A naiss-test-1-gpu\n" in self._gpu()

    def test_each_partition_gets_its_own_architecture_image(self, monkeypatch):
        """
        The gpu partition is aarch64 and the cpu partition is x86-64, so an
        image built for one cannot run on the other.
        """
        self._set_env(monkeypatch)
        gpu, cpu = self._gpu(), self._cpu()
        assert "gi2-aarch64.sif" in gpu and "gi2-x86_64.sif" not in gpu
        assert "gi2-x86_64.sif" in cpu and "gi2-aarch64.sif" not in cpu
        # --nv binds the host NVIDIA driver and belongs only on the GPU job;
        # the cpu partition has no driver to bind.
        assert "apptainer exec --nv" in gpu
        assert "--nv" not in cpu

    def test_the_explicit_account_pair_wins_over_the_base(self, monkeypatch):
        """
        `ARR_GPU` and `ARR_CPU` hold the whole strings, which is what a user who
        keeps both accounts in their shell already has. Nothing is derived from
        them, so what reaches `#SBATCH -A` is what they maintain.
        """
        self._set_env(monkeypatch, accounts="both")
        gpu, cpu = self._gpu(), self._cpu()
        assert "#SBATCH -A naiss-pair-9-gpu" in gpu
        assert "#SBATCH -A naiss-pair-9-cpu" in cpu
        # The base is set too, and must not have been used.
        assert "naiss-test-1" not in gpu and "naiss-test-1" not in cpu

    def test_the_pair_alone_is_enough(self, monkeypatch):
        """A user may keep only the two whole strings and no base at all."""
        self._set_env(monkeypatch, accounts="pair")
        assert self._defaults()["slurm"]["account"] is None
        assert "#SBATCH -A naiss-pair-9-gpu" in self._gpu()
        assert "#SBATCH -A naiss-pair-9-cpu" in self._cpu()

    def test_no_account_at_all_names_the_variable_for_this_job_type(self, monkeypatch):
        """
        The error has to name the right one of the two accounts: a CPU job
        cannot be fixed by setting the GPU one.
        """
        self._set_env(monkeypatch, accounts="none")
        with pytest.raises(ValueError, match="ARR_CPU"):
            self._cpu()
        with pytest.raises(ValueError, match="ARR_GPU"):
            self._gpu()


# ---------------------------------------------------------------------------
# Justification, added 2026-12-18 against a defect that reached the cluster:
# nothing connected `device` to `slurm.gpus`, so all nineteen `gpus: 0` jobs --
# every preprocess job in the repository -- inherited `device: cuda` from
# config/defaults.yaml. This is the third leg of the Arrhenius contract above
# and fails the same way: not as a crash at submission, but as a job that
# queues, is allocated a CPU node by the very key it then ignores, and dies in
# `resolve()` before reading one molecule. It was invisible off the cluster
# because rendering happens on a login node where SLURM_JOB_ID is unset, so the
# interactive fallback silently downgraded the device and all 231 scripts
# rendered clean. Mutation-tested: removing the `slurm.gpus` branch from
# `_resolve_device` fails the first test below and no other.
# ---------------------------------------------------------------------------


def _resolved_device(monkeypatch, gpus, requested, job_id, cuda=False):
    monkeypatch.setattr(config.torch.cuda, "is_available", lambda: cuda)
    if job_id is None:
        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    else:
        monkeypatch.setenv("SLURM_JOB_ID", job_id)
    params = {"device": requested, "slurm": {"gpus": gpus}}
    config._resolve_device(params)
    return params["device"]


def test_a_job_that_asked_for_no_gpu_runs_on_cpu(monkeypatch):
    """
    `slurm.gpus: 0` sent this job to the CPU partition, so `cuda` is
    unsatisfiable by the job's own request rather than by a broken node.
    """
    assert _resolved_device(monkeypatch, 0, "cuda", "1") == "cpu"


def test_a_job_that_asked_for_a_gpu_and_has_none_still_raises(monkeypatch):
    """
    The refusal the branch above must not weaken. Here a GPU WAS allocated and
    cannot be seen, which means a bad image, driver or partition, and spending
    the allocation on CPU would write plausible metrics stamped with a device
    nobody reads.
    """
    with pytest.raises(RuntimeError, match="not available on this node"):
        _resolved_device(monkeypatch, 1, "cuda", "1")


def test_an_explicit_device_is_never_rewritten(monkeypatch):
    """
    Only `cuda` is derived. A job that names `cpu` or `mps` said what it meant,
    and `mps` is how the laptop runs.
    """
    assert _resolved_device(monkeypatch, 0, "cpu", "1") == "cpu"
    assert _resolved_device(monkeypatch, 1, "cpu", "1") == "cpu"


def test_transfer_and_unconditional_resume_guards(tmp_path):
    """
    `transfer` is a distinct job type that requires `resume_from`, while
    `unconditional` trains from scratch and refuses `resume_from`.
    """
    dataset_dir = tmp_path / "ds"
    split_dir = dataset_dir / "split_scaffold"
    split_dir.mkdir(parents=True)
    ckpt = tmp_path / "prior.pth"
    ckpt.write_bytes(b"")

    # unconditional must refuse resume_from
    job_u = tmp_path / "exp" / "jobs" / "u"
    job_u.mkdir(parents=True)
    (job_u / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "job_type": "unconditional",
                "dataset_dir": str(dataset_dir),
                "resume_from": str(ckpt),
            }
        )
    )
    with pytest.raises(ValueError, match="job_type: transfer"):
        config.resolve(job_u)

    # transfer must require resume_from
    job_t = tmp_path / "exp" / "jobs" / "t"
    job_t.mkdir(parents=True)
    (job_t / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "job_type": "transfer",
                "dataset_dir": str(dataset_dir),
            }
        )
    )
    with pytest.raises(ValueError, match="requires resume_from"):
        config.resolve(job_t)


def test_surfactant_amphiphilicity_and_calls_to_threshold():
    """
    Verify surfactant amphiphilicity triage accepts real anionic/cationic/
    nonionic surfactants while rejecting waxes and short polar molecules,
    and verify `compute_calls_to_threshold`.
    """
    from metrics._budget import compute_calls_to_threshold
    from metrics._filters import triage

    sds = "CCCCCCCCCCCCOS(=O)(=O)[O-]"
    ctab = "CCCCCCCCCCCCCCCC[N+](C)(C)C"
    c12e2 = "CCCCCCCCCCCCOCCOCCO"
    wax = "C" * 30
    ethanol = "CCO"

    kept, rates = triage([sds, ctab, c12e2, wax, ethanol], stack="surfactant")
    assert set(kept) == {sds, ctab, c12e2}
    assert rates["amphiphilicity_pass_rate"] == pytest.approx(3 / 5)

    log = [(i + 1, 0.1 if i < 15 else 0.8) for i in range(30)]
    assert compute_calls_to_threshold(log, 0.5) == 21
    assert compute_calls_to_threshold(log, 0.99) is None


def test_screen_library_supports_builtin_continuous_components():
    """
    `screen-library.py` must include built-in continuous components (`sa_score`,
    `logp_target=...`, `QED`) rather than silently dropping them and scoring a
    different objective than the RL agent.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_screen_library",
        Path(__file__).resolve().parent.parent / "scripts" / "screen-library.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    score_fn, cached = mod.build_oracle(
        {
            "score_components": ["sa_score", "logp_target=3.5"],
            "score_type": "continuous",
            "score_thresholds": [0.0, 0.0],
            "oracles": {},
        }
    )
    scores = score_fn(["CCCCCCCCCCCCO", "C" * 30])
    assert set(cached) == {"sa_score", "logp_target=3.5"}
    # C12OH sits near logP ~4.0 and has low SA, while a C30 wax sits far above
    # logP 8.5 and must be zeroed out by logp_target=3.5.
    assert scores[0] > 0.3
    assert scores[1] == pytest.approx(0.0)


def test_off_the_cluster_cuda_still_falls_back_rather_than_following_gpus(
    monkeypatch,
):
    """
    `slurm.gpus` describes an allocation, and outside one it describes nothing.
    With no SLURM_JOB_ID the interactive fallback runs exactly as before, so a
    laptop is unaffected by the branch above.
    """
    assert _resolved_device(monkeypatch, 0, "cuda", None) in ("mps", "cpu")
    assert _resolved_device(monkeypatch, 1, "cuda", None) in ("mps", "cpu")
