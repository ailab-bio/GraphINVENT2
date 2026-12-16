#!/usr/bin/env python
"""
Kekulize every molecule of every built corpus and report what cannot be.

Run this before submitting any preprocess job. The edge vocabulary has been
SINGLE / DOUBLE / TRIPLE / DATIVE since 2026-12-15 -- four features, no aromatic
channel -- so `PreprocessingGraph.__init__` kekulizes every molecule, and one
RDKit cannot kekulize raises and stops the whole run. Finding that out 40 hours
into a 1.3M-molecule job is the failure this script exists to prevent; it costs
minutes, because kekulization is 0.07 ms per drug-like molecule and 0.17 ms per
degrader-sized one (measured 2026-12-16, so the whole corpus set is about six
minutes).

ZINC250k was measured at 1500/1500 with zero failures. The other corpora were
queued when this was first needed and the measuring jobs were killed by memory
pressure before reporting, so they are genuinely unmeasured and this is the
script that measures them.

A corpus that reports failures: drop those molecules and rebuild. A molecule
RDKit cannot kekulize is almost always a valence-broken extraction artifact.
Setting `use_aromatic_bonds: true` for one dataset is the other option and it is
a bad one -- it widens `n_edge_features` to 5 and makes that dataset's
checkpoints incompatible with every other dataset's, which breaks the shared
prior structure entirely.

    python scripts/check-kekulization.py                 # every built corpus
    python scripts/check-kekulization.py --corpus a.smi  # just these

Exit status is 1 if any molecule failed, so a batch script can stop on it.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "src" / "graphinvent")]

import rdkit  # noqa: E402
from rdkit import RDLogger  # noqa: E402

from parameters import load  # noqa: E402

# Every corpus a committed experiment names as `smiles_file` or `sdf_file`. A
# dataset directory holds its corpus under its own name, so the directory is
# enough to find it: `--corpus` takes a path for anything outside this set.
CORPORA = (
    "zinc250k",
    "tpddb_glue",
    "tpddb_protac",
    "tpddb_protac_combined",
    "tpddb_glue_cond",
    "tpddb_protac_cond",
    "battslm",
    "battp30k",
    "cage_organic",
    "cage_moc",
    "surfactant",
)


def corpus_path(name: str, data_root: Path) -> Path:
    """The corpus file of a dataset directory, whichever format it is in."""
    directory = data_root / name
    for suffix in (".smi", ".sdf"):
        # battp30k writes battp30k_dipole.smi rather than battp30k.smi, so a
        # glob rather than an exact name -- but not a recursive one, since a
        # split directory underneath holds train/valid/test of the same stem.
        candidates = sorted(directory.glob(f"{name}*{suffix}"))
        candidates = [c for c in candidates if not c.name.endswith("_metadata.tsv")]
        if candidates:
            return candidates[0]
    return directory / f"{name}.smi"


def check(path: Path, report_every: int = 5000) -> tuple[int, list[str]]:
    """
    Parse and kekulize every molecule; return the count and the failures.

    It reports progress because one corpus is far slower than the rest and
    silence looks like a hang: a cage corpus is thousands of 180-heavy-atom
    structures carrying stereochemistry, and RDKit's parse of one costs orders
    of magnitude more than a drug-like molecule's.
    """
    n, bad = 0, []
    # A for-loop, never `list(...)`: RDKit's SmilesMolSupplier implements both
    # `__len__` and the iterator protocol, and `list()` on a fresh one comes
    # back EMPTY while iteration yields every molecule.
    for mol in load.molecules(path):
        if n and n % report_every == 0:
            print(f"    ... {n} so far", flush=True)
        if mol is None:
            # An unparseable line is counted by the dataset builder and is not
            # this check's business: a molecule that never parsed never reaches
            # kekulization either.
            continue
        n += 1
        try:
            rdkit.Chem.Kekulize(rdkit.Chem.Mol(mol), clearAromaticFlags=True)
        except Exception:
            bad.append(rdkit.Chem.MolToSmiles(mol))
    return n, bad


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        nargs="+",
        type=Path,
        help="corpus files to check instead of every built dataset",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "data" / "datasets",
        help="where the dataset directories live (default: data/datasets)",
    )
    parser.add_argument(
        "--max-shown",
        type=int,
        default=5,
        help="how many failing SMILES to print per corpus (default: 5)",
    )
    args = parser.parse_args()

    RDLogger.DisableLog("rdApp.*")

    if args.corpus:
        targets = [(p.stem, p) for p in args.corpus]
    else:
        targets = [(name, corpus_path(name, args.data_root)) for name in CORPORA]

    failed = 0
    for name, path in targets:
        if not path.exists():
            print(f"{name:<24} not built")
            continue
        n, bad = check(path)
        print(f"{name:<24} {n:>9} parsed, {len(bad):>5} cannot kekulize", flush=True)
        for smiles in bad[: args.max_shown]:
            print(f"    {smiles}")
        failed += len(bad)

    if failed:
        print(
            f"\nFAIL: {failed} molecules cannot be kekulized. Drop them and "
            "rebuild the corpus; a preprocess job raises on the first one."
        )
        return 1
    print("\nPASS: every molecule in every built corpus kekulizes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
