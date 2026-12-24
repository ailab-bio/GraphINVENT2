"""
One smoke test per job type.

A few steps on a tiny dataset, asserting the job finishes and writes what it
says it writes. These catch interface breakage: a renamed config key, a moved
output directory, a dispatch branch that no longer exists.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEV_SMILES = REPO_ROOT / "data/datasets/dev_zinc/dev_zinc.smi"
CONDITIONAL_SMILES = REPO_ROOT / "data/datasets/dev_zinc_props/dev_zinc_props.smi"


def write_sample(source: Path, destination: Path, n: int = 30) -> None:
    """Copy the first *n* molecules of *source*, keeping a header if present.

    The development corpora are 1,000 molecules; these tests only need enough
    to exercise the code path, and preprocessing cost grows with the corpus, so
    they take a prefix rather than the whole file.
    """
    lines = [line for line in source.read_text().splitlines() if line.strip()]
    header = lines[:1] if lines and lines[0].upper().startswith("SMILES") else []
    body = lines[len(header) : len(header) + n]
    destination.write_text("\n".join(header + body) + "\n")


TRAINING = {
    "epochs": 2,
    "batch_size": 50,
    "accumulation_steps": 1,
    "sample_every": 2,
    "n_samples": 20,
    "device": "cpu",
    "seed": 1,
}

# What a goal_directed job must declare on top of TRAINING. AGENTS.md names
# `success_threshold` and `success_definition` among the three values set per
# experiment and never inherited, and `config/defaults.yaml` supplies no
# default for the threshold, so a job that omits it raises rather than
# reporting a success rate against a number nobody chose. These smoke jobs
# score on QED alone, so 0.5 is that score's conventional drug-likeness cut.
SUCCESS = {
    "success_threshold": 0.5,
    "success_definition": (
        "Smoke test: the fraction of unique valid molecules with QED at or above 0.5."
    ),
}


def run_job(job_dir: Path, config: dict) -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "config.yaml").write_text(yaml.safe_dump(config))
    result = subprocess.run(
        [sys.executable, "submit.py", str(job_dir)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(scope="module")
def dataset(tmp_path_factory) -> Path:
    """An unconditional dataset, preprocessed once for the jobs that follow."""
    root = tmp_path_factory.mktemp("smoke")
    dataset_dir = root / "debug"
    dataset_dir.mkdir()
    write_sample(DEV_SMILES, dataset_dir / "molecules.smi")

    job_dir = root / "exp" / "jobs" / "preprocess"
    run_job(
        job_dir,
        {
            "job_type": "preprocess",
            "dataset_dir": str(dataset_dir),
            "smiles_file": str(dataset_dir / "molecules.smi"),
            "batch_size": 100,
            "seed": 1,
        },
    )
    return dataset_dir


@pytest.fixture(scope="module")
def checkpoint(dataset, tmp_path_factory) -> Path:
    """A trained model for the jobs that need one."""
    job_dir = dataset.parent / "exp" / "jobs" / "train"
    run_job(
        job_dir, {"job_type": "unconditional", "dataset_dir": str(dataset), **TRAINING}
    )
    return job_dir / "checkpoints" / "model_restart_2.pth"


def test_preprocess_writes_hdf5_and_splits(dataset):
    # The splits and the recorded vocabulary live in the per-strategy
    # subdirectory, not at the dataset root, so two split sets of one dataset
    # cannot overwrite each other.
    split_dir = dataset / "split_scaffold"
    for name in ("train", "valid", "test"):
        assert (split_dir / f"{name}.smi").exists()
        assert (split_dir / f"{name}.h5").exists()
    assert (split_dir / "preprocessing.yaml").exists()


def test_unconditional_writes_a_checkpoint(checkpoint):
    assert checkpoint.exists()
    job_dir = checkpoint.parent.parent
    assert (job_dir / "results" / "config.resolved.yaml").exists()
    assert (job_dir / "logs" / "convergence.log").exists()


def test_transfer_learning_resumes_from_a_checkpoint(dataset, checkpoint):
    job_dir = dataset.parent / "exp" / "jobs" / "transfer"
    run_job(
        job_dir,
        {
            "job_type": "transfer",
            "dataset_dir": str(dataset),
            "resume_from": str(checkpoint),
            # Exercise on-the-fly zero-padding upward from dataset max_n_nodes
            # (34) to a larger cap (48) with the node-equivariant readout.
            "max_n_nodes": 48,
            **TRAINING,
        },
    )
    assert (job_dir / "checkpoints" / "model_restart_2.pth").exists()


def test_a_killed_job_resumes_from_its_last_checkpoint(dataset):
    """
    The bug: `restart: true` resumed, started the next epoch, and raised
    "Tried to step N times. The specified number of total steps is M" from
    OneCycleLR, so no job could be resumed after a walltime kill and a
    48-hour prior was an all-or-nothing submission.

    The cause was reading `epochs` as a count of ADDITIONAL epochs on a
    restart, against a one-cycle schedule sized for the whole run. The
    learning rate on the resumed epochs is the assertion that matters: if the
    cycle had restarted rather than continued, it would come back to its
    opening value.
    """
    job_dir = dataset.parent / "exp" / "jobs" / "killable"
    config = {"job_type": "unconditional", "dataset_dir": str(dataset), **TRAINING}
    config["epochs"] = 4
    run_job(job_dir, config)

    log = (job_dir / "logs" / "convergence.log").read_text().splitlines()
    full = {
        int(r.split(",")[0].split()[1]): r.split(",")[1].strip()
        for r in log
        if r.startswith("Epoch")
    }
    assert set(full) == {1, 2, 3, 4}

    # Simulate the kill: keep only the epoch-2 checkpoint.
    for epoch in (3, 4):
        stale = job_dir / "checkpoints" / f"model_restart_{epoch}.pth"
        if stale.exists():
            stale.unlink()
    (job_dir / "logs" / "convergence.log").unlink()

    config["restart"] = True
    run_job(job_dir, config)

    assert (
        job_dir / "checkpoints" / "model_restart_4.pth"
    ).exists(), "the resumed run must reach the configured total of 4 epochs"
    resumed = {
        int(r.split(",")[0].split()[1]): r.split(",")[1].strip()
        for r in (job_dir / "logs" / "convergence.log").read_text().splitlines()
        if r.startswith("Epoch")
    }
    assert set(resumed) == {3, 4}, (
        f"epochs is the total for the run, so a restart at 2 of 4 runs 3 and 4; "
        f"got {sorted(resumed)}"
    )
    for epoch in (3, 4):
        assert resumed[epoch] == full[epoch], (
            f"epoch {epoch} learning rate is {resumed[epoch]} on the resumed run "
            f"against {full[epoch]} on the uninterrupted one, so the one-cycle "
            "schedule restarted instead of continuing"
        )


def test_conditional_trains_on_a_dataset_with_properties(tmp_path):
    dataset_dir = tmp_path / "logp"
    dataset_dir.mkdir()
    write_sample(CONDITIONAL_SMILES, dataset_dir / "molecules.smi")

    run_job(
        tmp_path / "exp" / "jobs" / "preprocess",
        {
            "job_type": "preprocess",
            "dataset_dir": str(dataset_dir),
            "smiles_file": str(dataset_dir / "molecules.smi"),
            "batch_size": 100,
            "condition_dim": 2,
            # Must name the file's property columns in the file's order: the
            # vector is built positionally and generation labels each slot from
            # here, so a transposed declaration is byte-identical on disk.
            "conditioning": {
                "properties": ["logp", "mol_weight"],
                "source": "smiles_file",
            },
            "seed": 1,
        },
    )

    job_dir = tmp_path / "exp" / "jobs" / "train"
    run_job(
        job_dir,
        {
            "job_type": "conditional",
            "dataset_dir": str(dataset_dir),
            "sample_conditions": {"logp": 1.0, "mol_weight": 300.0},
            **TRAINING,
        },
    )
    assert (job_dir / "checkpoints" / "model_restart_2.pth").exists()


def test_goal_directed_optimizes_against_an_oracle(dataset, checkpoint):
    job_dir = dataset.parent / "exp" / "jobs" / "rl"
    run_job(
        job_dir,
        {
            "job_type": "goal_directed",
            "dataset_dir": str(dataset),
            "pretrained_model_path": str(checkpoint),
            "score_components": ["QED"],
            "score_thresholds": [0.0],
            "score_type": "continuous",
            # The RL schedule has its own keys; a goal_directed job that sets
            # `epochs` or `sample_every` is rejected, so TRAINING's supervised
            # names are translated rather than reused.
            **{
                k: v for k, v in TRAINING.items() if k not in ("epochs", "sample_every")
            },
            **SUCCESS,
            "rl_steps": TRAINING["epochs"],
            "rl_eval_every": TRAINING["sample_every"],
            "batch_size": 20,
        },
    )
    score_log = job_dir / "logs" / "score.log"
    assert score_log.exists()
    # Not just existence: the initial pre-fine-tuning evaluation writes a row
    # before any learning step, so a file with one row means the training loop
    # recorded nothing.
    steps = [
        line for line in score_log.read_text().splitlines() if line.startswith("Step ")
    ]
    assert len(steps) > 1, f"score.log recorded no learning step: {steps}"

    # AGENTS.md names the best agent twice -- as what the experiment's final
    # sampling job draws from, and as the model the generation-quality metrics
    # are computed over. It used to exist only as a deepcopy in an attribute:
    # there was no torch.save of it anywhere, so a finished campaign left
    # nothing on disk for a generate job to point at.
    assert (
        job_dir / "checkpoints" / "final_agent.pth"
    ).exists(), "the campaign saved no final agent"
    best = job_dir / "checkpoints" / "best_agent.pth"
    if best.exists():
        import torch

        payload = torch.load(best, map_location="cpu", weights_only=False)
        assert "step" in payload and "score" in payload, (
            "the best agent is on disk without the step and score that say "
            "which model it is"
        )


def test_the_budget_capped_branch_runs_and_writes_its_metrics(dataset, checkpoint):
    """
    The branch every real optimization job takes, which had no smoke test.

    `oracle_budget` selects `constrained_rl_training_phase`; 13 of the 19
    goal_directed configs in `experiments/` set it, and the test above sets
    `rl_steps` and so exercised its sibling. Everything that was wrong in the
    budget-capped loop -- a discarded resume point, a truncated optimization
    log, and a post-budget checkpoint evaluation that crashed on
    `round(None, 5)` for a collapsed agent and took `metrics.json` down with
    it -- was invisible to the suite for that reason.
    """
    job_dir = dataset.parent / "exp" / "jobs" / "rl_budget"
    run_job(
        job_dir,
        {
            "job_type": "goal_directed",
            "dataset_dir": str(dataset),
            "pretrained_model_path": str(checkpoint),
            "score_components": ["QED"],
            "score_thresholds": [0.0],
            "score_type": "continuous",
            **{
                k: v for k, v in TRAINING.items() if k not in ("epochs", "sample_every")
            },
            **SUCCESS,
            "rl_eval_every": 2,
            "batch_size": 20,
            # Small enough to exhaust in a few steps on CPU.
            "oracle_budget": 60,
            "checkpoint_oracle_counts": [20],
            "eval_sample_size": 20,
        },
    )

    # The specified output exists. It is written after the loop, and the
    # deleted post-budget evaluation used to run first and could raise.
    assert (
        job_dir / "results" / "metrics.json"
    ).exists(), "the budget-capped branch spent its whole budget and wrote no metrics"
    assert (job_dir / "results" / "optimization_log.jsonl").exists()
    assert (job_dir / "checkpoints" / "final_agent.pth").exists()

    # And the file nothing read is gone rather than renamed.
    assert not (job_dir / "results" / "oracle_eval.csv").exists()


def test_generate_writes_molecules(dataset, checkpoint):
    job_dir = dataset.parent / "exp" / "jobs" / "generate"
    run_job(
        job_dir,
        {
            "job_type": "generate",
            "dataset_dir": str(dataset),
            "pretrained_model_path": str(checkpoint),
            "sample_mode": "generate",
            "n_samples": 40,
            "batch_size": 20,
            "device": "cpu",
            "seed": 1,
        },
    )
    # AGENTS.md's Job types table names this file molecules.smi.
    assert (job_dir / "results" / "molecules.smi").exists()

    # A batch can come back larger than batch_size, so the generated list is
    # truncated to n_samples before anything measures it. Without that,
    # validity divides by n_samples while counting more molecules than that and
    # exceeds 1.0 on a model with high validity. This is the only place that
    # check can live: it needs a real generation run.
    import json

    payload = json.loads((job_dir / "results" / "metrics.json").read_text())
    reported = payload["metrics"]
    assert reported["n_sampled"] == 40
    assert reported["validity"] <= 1.0, (
        f"validity {reported['validity']} exceeds 1.0, so the generated list "
        "was not truncated to n_samples before being measured"
    )
    assert reported["n_valid"] <= reported["n_sampled"]
    assert "validity_n_generated_raw" in reported, (
        "the pre-truncation count must be recorded, or the over-production is "
        "hidden rather than visible"
    )
    assert reported["validity_n_generated_raw"] >= reported["n_sampled"]

    # An open shell is not a molecule. RDKit sanitizes a radical without
    # complaint, so before the writer gated on it every molecule counted valid
    # in every run was a polyradical: 253 of 253 in the first toy runs,
    # methylidyne `[CH]` among them, and validity, novelty, diversity and the
    # synthesizability scores were all computed over them.
    from rdkit import Chem

    written = (job_dir / "results" / "molecules.smi").read_text().split()
    for smiles in written:
        mol = Chem.MolFromSmiles(smiles)
        assert mol is not None, f"{smiles} was written but does not parse"
        assert not any(
            a.GetNumRadicalElectrons() for a in mol.GetAtoms()
        ), f"{smiles} was written to molecules.smi and is an open shell"


def test_generate_in_evaluate_mode_scores_the_model(dataset, checkpoint):
    job_dir = dataset.parent / "exp" / "jobs" / "evaluate"
    run_job(
        job_dir,
        {
            "job_type": "generate",
            "dataset_dir": str(dataset),
            "pretrained_model_path": str(checkpoint),
            "sample_mode": "evaluate",
            "n_samples": 40,
            "batch_size": 20,
            "device": "cpu",
            "seed": 1,
        },
    )
    # `sample_mode: evaluate` exists to compute NLL and UC-JSD, and
    # metrics.json is where AGENTS.md puts them. It used to assert that
    # logs/generation.log existed, which the generate path no longer writes:
    # that file recorded the first generation batch only, so every rate in it
    # described `batch_size` molecules while the sample was `n_samples`.
    import json

    payload = json.loads((job_dir / "results" / "metrics.json").read_text())
    reported = payload["metrics"]
    for key in ("nll_train", "nll_validation", "nll_test", "uc_jsd"):
        assert key in reported, f"{key} missing from metrics.json"
    assert reported["nll_train"] is not None, (
        "evaluate mode computed no training-set NLL, which is the one thing "
        "this job type is for"
    )
