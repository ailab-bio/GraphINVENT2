#!/usr/bin/env python3
"""Report the heavy-atom distribution of every built corpus.

Why this exists: the manuscript's data table and AGENTS.md's `max_n_nodes`
table both quote a median and a maximum per corpus, and on 2026-12-16 those two
documents disagreed with the corpora on disk. AGENTS.md attributed the curated
degrader corpus's figures (median 63, max 141) to the combined corpus the model
actually trains on, which measures median 74 and reaches the cap of 150
exactly, because the enumerated recombinations extend above the largest real
degrader. A per-corpus builder prints its own counts, but nothing printed them
side by side, so the mismatch was invisible.

Each `*-create-dataset.py` records its own counts in `PROVENANCE.json`, and
those records are authoritative for the corpus they describe. This script is
the cross-corpus view: one table, computed from the `.smi` files themselves, so
a number quoted in either document can be rechecked in one command.

    python scripts/measure-corpus-sizes.py
    python scripts/measure-corpus-sizes.py --corpus zinc250k tpddb_glue

An SDF corpus is skipped with a note: parsing one costs orders of magnitude more
than a SMILES corpus of the same size, and the cage figures in both documents
come from the builder's own PROVENANCE record instead. `cage_organic` is a SMILES
corpus and is not skipped, but its 6,018 stereochemistry-bearing structures parse
far more slowly than the 1.3M small molecules of the degrader corpus, so name it
with `--corpus` deliberately rather than leaving it to the default sweep.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "data" / "datasets"


def heavy_atom_counts(path: Path) -> tuple[list[int], int]:
    """Heavy-atom count per parseable molecule, and the number that failed."""
    counts: list[int] = []
    failed = 0
    with path.open() as handle:
        for line in handle:
            fields = line.split()
            if not fields:
                continue
            mol = Chem.MolFromSmiles(fields[0])
            if mol is None:
                failed += 1  # the header line lands here too, which is correct
                continue
            counts.append(mol.GetNumHeavyAtoms())
    return counts, failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        nargs="*",
        help="corpus directory names under data/datasets/; default is all of them",
    )
    args = parser.parse_args()

    if not DATASETS.is_dir():
        print(f"no {DATASETS}", file=sys.stderr)
        return 1

    names = args.corpus or sorted(d.name for d in DATASETS.iterdir() if d.is_dir())
    print(f"{'corpus':34} {'n':>9} {'min':>5} {'median':>7} {'p99':>5} {'max':>5}")
    print("-" * 70)
    for name in names:
        directory = DATASETS / name
        smi = sorted(directory.glob("*.smi"))
        if not smi:
            note = "SDF only" if list(directory.glob("*.sdf")) else "no corpus file"
            print(f"{name:34} {note:>9}")
            continue
        counts, failed = heavy_atom_counts(smi[0])
        if not counts:
            print(f"{name:34} {'empty':>9}")
            continue
        counts.sort()
        p99 = counts[max(0, int(0.99 * len(counts)) - 1)]
        print(
            f"{name:34} {len(counts):>9,} {counts[0]:>5} "
            f"{statistics.median(counts):>7} {p99:>5} {counts[-1]:>5}"
            + (f"   ({failed} unparseable, header included)" if failed else "")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
