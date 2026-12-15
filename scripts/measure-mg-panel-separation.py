#!/usr/bin/env python
"""
Measure how separable the molecular glue conditional panel's classes are.

This is the evidence for a settled decision, which is why it is a committed
script rather than a number in a document. `mg_conditional`'s panel carries VAV1
at 204 molecules, below the 300-molecule floor CLAUDE.md states for a
conditional class, and the class is kept anyway on the grounds that it is the
panel's POSITIVE CONTROL: its job is to fail loudly if the conditioning
mechanism is broken, which needs chemical separability rather than molecule
count. That justification was asserted in `mg_conditional/instructions.md` from
2026-12-13 and unmeasured until 2026-12-15.

Two measures, because they fail differently. Median maximum ECFP4 Tanimoto from
each class to each other class says how close the nearest cross-class neighbour
of a typical molecule is. Murcko scaffold overlap says whether the classes
literally share ring systems, which a similarity threshold can hide.

Measured 2026-12-15 on the corpus rebuilt from TPDdb merged with AutoTPD+:

    median max ECFP4 Tanimoto, row to column
                   gspt1   csnk1a1     vav1
    gspt1          0.846     0.456    0.283
    csnk1a1        0.534     0.809    0.326
    vav1           0.356     0.329    0.780

    shared Murcko scaffolds: gspt1/csnk1a1 3; vav1 shares 0 of its 102 with
    either.

So GSPT1 against CK1-alpha is the hard contrast -- two overlapping glutarimide
series -- and VAV1, sharing no ring system with either, is the control. Rerun
this before reporting any per-class conditional number, and especially after the
corpus is rebuilt, since AutoTPD+ is a living monthly database.

Writes nothing. Prints a JSON object on stdout; redirect it if you want a file.

    python scripts/measure-mg-panel-separation.py
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

DEFAULT_CORPUS = Path("data/datasets/tpddb_glue_cond/tpddb_glue_cond.smi")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS,
        help=(
            "The conditional corpus to measure: a tab-separated SMILES file whose "
            "remaining columns are one-hot class indicators named is_<class>. "
            "Built by tpddb-create-dataset.py --conditioning-classes."
        ),
    )
    args = parser.parse_args()

    if not args.corpus.exists():
        print(
            f"{args.corpus} does not exist.\n"
            "Build it first; the command is in RUN.md step B2.",
            file=sys.stderr,
        )
        return 1

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    classes: dict = {}
    with args.corpus.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        columns = [c for c in (reader.fieldnames or []) if c.startswith("is_")]
        if not columns:
            print(
                f"{args.corpus} has no is_<class> columns, so it is not a "
                "conditional corpus.",
                file=sys.stderr,
            )
            return 1
        for row in reader:
            mol = Chem.MolFromSmiles(row["SMILES"].strip())
            if mol is None:
                continue
            for column in columns:
                if row[column].strip() in ("1", "1.0"):
                    classes.setdefault(column, []).append(mol)

    fingerprints = {k: [generator.GetFingerprint(m) for m in v] for k, v in classes.items()}
    names = list(fingerprints)

    similarity: dict = {}
    for a in names:
        similarity[a] = {}
        for b in names:
            best = []
            for fp in fingerprints[a]:
                sims = DataStructs.BulkTanimotoSimilarity(fp, fingerprints[b])
                if a == b:
                    # Drop the self-match, which is 1.0 by construction.
                    sims = sorted(sims)[:-1]
                if sims:
                    best.append(max(sims))
            similarity[a][b] = round(statistics.median(best), 4) if best else None

    scaffolds = {
        k: {MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in v}
        for k, v in classes.items()
    }

    print(
        json.dumps(
            {
                "corpus": str(args.corpus),
                "class_sizes": {k: len(v) for k, v in classes.items()},
                "fingerprint": "Morgan radius 2, 2048 bits",
                "median_max_tanimoto_row_to_column": similarity,
                "distinct_murcko_scaffolds": {k: len(v) for k, v in scaffolds.items()},
                "shared_murcko_scaffolds": {
                    a: {b: len(scaffolds[a] & scaffolds[b]) for b in names if b != a}
                    for a in names
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
