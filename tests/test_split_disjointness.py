"""
Split disjointness.

Preprocessing decomposes each molecule into many subgraphs. A split applied
after decomposition would scatter subgraphs of one molecule across train,
validation and test, and every reported number would be leakage, with nothing
visible in the training curves. These tests run a real preprocessing job and
check the splits at both the molecule and the subgraph level.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from rdkit import Chem, RDLogger

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_SMILES = REPO_ROOT / "data/datasets/dev_zinc/dev_zinc.smi"
SPLITS = ("train", "valid", "test")


def _write_sample(source: Path, destination: Path, n: int = 30) -> None:
    """The first *n* molecules of the development corpus: enough to split."""
    lines = [line for line in source.read_text().splitlines() if line.strip()]
    header = lines[:1] if lines and lines[0].upper().startswith("SMILES") else []
    body = lines[len(header) : len(header) + n]
    destination.write_text("\n".join(header + body) + "\n")


RDLogger.DisableLog("rdApp.*")


@pytest.fixture(scope="module")
def preprocessed(tmp_path_factory) -> Path:
    """Run one preprocessing job and return the split directory it wrote."""
    root = tmp_path_factory.mktemp("split")
    dataset_dir = root / "dataset"
    dataset_dir.mkdir()
    _write_sample(SOURCE_SMILES, dataset_dir / "molecules.smi")

    job_dir = root / "exp" / "jobs" / "preprocess"
    job_dir.mkdir(parents=True)
    (job_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "job_type": "preprocess",
                "dataset_dir": str(dataset_dir),
                "smiles_file": str(dataset_dir / "molecules.smi"),
                "split_type": "scaffold",
                "train_frac": 0.6,
                "valid_frac": 0.2,
                "batch_size": 100,
                "seed": 3,
            }
        )
    )
    subprocess.run(
        [sys.executable, "submit.py", str(job_dir)],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    return dataset_dir / "split_scaffold"


def _canonical(path: Path) -> list:
    lines = [line.split("\t")[0].strip() for line in path.read_text().splitlines()]
    return [Chem.CanonSmiles(s) for s in lines if s and not s.startswith("SMILES")]


def test_no_molecule_appears_in_two_splits(preprocessed):
    molecules = {s: set(_canonical(preprocessed / f"{s}.smi")) for s in SPLITS}
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        assert (
            not molecules[a] & molecules[b]
        ), f"{len(molecules[a] & molecules[b])} molecules are in both {a} and {b}"


def test_splits_cover_every_input_molecule(preprocessed):
    molecules = set()
    for split in SPLITS:
        molecules |= set(_canonical(preprocessed / f"{split}.smi"))
    # The source corpus stays at the dataset root; only the splits move into
    # the per-strategy subdirectory.
    assert molecules == set(_canonical(preprocessed.parent / "molecules.smi"))


def test_no_scaffold_is_shared_between_splits(preprocessed):
    """What a scaffold split buys over a random one: without this, close
    analogues sit on both sides and generalization is overstated."""
    from rdkit.Chem.Scaffolds import MurckoScaffold

    scaffolds = {
        split: {
            MurckoScaffold.MurckoScaffoldSmiles(smiles=s)
            for s in _canonical(preprocessed / f"{split}.smi")
        }
        for split in SPLITS
    }
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        assert not scaffolds[a] & scaffolds[b]


def test_no_subgraph_derives_from_another_splits_molecule(preprocessed):
    """
    Decompose each split's own SMILES and check that every row of that split's
    HDF5 is one of the resulting subgraphs. A split applied after decomposition
    would put rows in the file that its own molecules cannot account for.

    Containment rather than equality, because identical subgraphs are merged
    within a group, which removes rows but never adds any.
    """
    sys.path.insert(0, str(REPO_ROOT / "src/graphinvent"))
    import numpy as np
    from parameters import config

    recorded = yaml.safe_load((preprocessed / "preprocessing.yaml").read_text())
    constants = config.derive(
        {
            **yaml.safe_load((REPO_ROOT / "config/defaults.yaml").read_text()),
            **{k: v for k, v in recorded.items() if k not in ("split", "run_info")},
            "job_type": "generate",
            "dataset_dir": str(preprocessed.parent),
            "job_dir": str(preprocessed),
        }
    )
    from BlockDatasetLoader import HDFDataset
    from MolecularGraph import PreprocessingGraph

    def fingerprint(nodes, edges) -> bytes:
        return (
            np.asarray(nodes, dtype=np.float32).tobytes()
            + np.asarray(edges, dtype=np.float32).tobytes()
        )

    for split in SPLITS:
        own_subgraphs = set()
        for smiles in _canonical(preprocessed / f"{split}.smi"):
            graph = PreprocessingGraph(
                constants=constants, molecule=Chem.MolFromSmiles(smiles)
            )
            for (nodes, edges), _ in graph.get_decoding_route():
                own_subgraphs.add(fingerprint(nodes, edges))

        # Through `HDFDataset` rather than h5py: `edges` is stored sparsely, so
        # reading the dataset by name would compare a COO entry table against a
        # dense subgraph.
        dataset = HDFDataset(str(preprocessed / f"{split}.h5"))
        stored_nodes, stored_edges, _ = dataset[:]
        stored = [
            fingerprint(n, e)
            for n, e in zip(stored_nodes.numpy(), stored_edges.numpy())
        ]

        foreign = [row for row in stored if row not in own_subgraphs]
        assert not foreign, (
            f"{len(foreign)} of {len(stored)} subgraphs in {split}.h5 do not "
            f"come from any molecule in {split}.smi"
        )


def test_ring_free_molecules_do_not_all_land_in_one_split():
    """
    The bug: `MurckoScaffoldSmiles` returns the empty string for a molecule with
    no ring system, and `_scaffold_split_indices` collected all of them under
    that one key. One group means one split, and since `_assign_groups` fills
    train from the largest group first and the acyclic group is always the
    largest, every acyclic molecule landed in train.

    Measured on the committed 115,714-molecule Batt-SLM corpus, 62,737
    molecules (54.2%) are acyclic and validation and test contained NONE of
    them: `fcd` against a cyclic-only reference, `nll_test` not comparable to
    `nll_train`, and checkpoint selection against a validation set missing the
    acyclic acetals the solvent campaign searches for.

    `_warhead_scaffold_split_indices` already handled this case, so the two
    split strategies in one module disagreed.
    """
    for path in (REPO_ROOT / "src" / "graphinvent", REPO_ROOT / "src"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from DataProcessor import _scaffold_split_indices

    # Two thirds acyclic, like a solvent corpus, with distinct ring systems so
    # the cyclic molecules do not themselves form one group.
    acyclic = [f"CCOC(=O)O{'C' * (i % 5 + 1)}" for i in range(60)]
    acyclic += [f"{'C' * (i % 6 + 2)}OCCOC" for i in range(60)]
    cyclic = [
        f"c1ccccc1{'C' * (i % 7 + 1)}O" if i % 2 else f"C1CCCCC1{'C' * (i % 7 + 1)}O"
        for i in range(60)
    ]
    smiles = acyclic + cyclic
    # Ring-free by the same definition the splitter uses: an empty Murcko
    # scaffold.
    from rdkit.Chem.Scaffolds import MurckoScaffold

    ring_free = {
        i
        for i, s in enumerate(smiles)
        if MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)) == ""
    }
    assert len(ring_free) > len(smiles) // 2, "the fixture is mostly acyclic"

    train, valid, test = _scaffold_split_indices(smiles, 0.8, 0.1, 0)

    assert not (set(train) & set(valid)), "splits stay disjoint"
    assert not (set(train) & set(test))
    assert not (set(valid) & set(test))

    for name, split in (("validation", valid), ("test", test)):
        assert set(split) & ring_free, (
            f"the {name} split contains no ring-free molecule, so every acyclic "
            "molecule went to train -- the empty-scaffold group is back"
        )
