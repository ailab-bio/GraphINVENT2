"""
Scans one or more corpus files -- SMILES or SDF -- and reports the molecular
feature vocabulary
needed for GraphINVENT2 preprocessing:

  - Unique atom types (element symbols)
  - Unique formal charges
  - Unique implicit hydrogen counts
  - Maximum number of heavy atoms per molecule

These values are automatically detected during a preprocessing run.  Use this
script to inspect them ahead of time, or to verify that two datasets share the
same vocabulary before transfer learning.

Usage:
    python scan_features.py --corpus path/to/file.smi [more ...]
    python scan_features.py --corpus train.smi valid.smi test.smi
    python scan_features.py --corpus data/datasets/cage_organic/cage_organic.sdf
"""

import argparse
import math
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdmolfiles import SmilesMolSupplier


def load_molecules(path: str):
    """
    Molecules from a .smi/.tsv or a .sdf, dispatching on the suffix.

    An SDF is parsed with sanitization off and then sanitized without
    kekulization, which is what lets a metal survive: the default path applies
    organic valence rules on read and an Fe with six nitrogen contacts comes
    back as None. Mirrors `src/graphinvent/parameters/load.py`, which is what
    preprocessing uses; this script is deliberately standalone so it can be run
    against a corpus before any job directory exists.
    """
    if path.lower().endswith((".sdf", ".mol")):
        flags = Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
        molecules = []
        for mol in Chem.SDMolSupplier(path, sanitize=False, removeHs=False):
            if mol is None:
                continue
            if Chem.SanitizeMol(mol, sanitizeOps=flags, catchErrors=True) == (
                Chem.SanitizeFlags.SANITIZE_NONE
            ):
                molecules.append(mol)
        return molecules

    with open(path) as f:
        first_line = f.readline()
    has_header = "SMILES" in first_line
    return SmilesMolSupplier(
        path,
        sanitize=True,
        nameColumn=-1,
        titleLine=has_header,
        delimiter="\t" if "\t" in first_line else " \t",
    )


def scan_features(
    smi_paths: list,
    use_explicit_H: bool = False,
    ignore_H: bool = False,
) -> dict:
    """
    Scans SMILES files and returns a dict with the detected feature vocabulary.

    Args:
        smi_paths     : Paths to one or more .smi files.
        use_explicit_H: If True, Hs are added explicitly before atom scanning.
        ignore_H      : If True, implicit H counts are not collected.

    Returns:
        A dict with keys: atom_types, formal_charge, imp_H, max_n_nodes,
        n_nodes_observed_max.

        `max_n_nodes` is the 99th-percentile heavy-atom count, which is what
        preprocessing pads to; the observed maximum is reported beside it so
        the size of the tail is visible. Reporting the maximum as
        `max_n_nodes`, as this tool used to, disagreed with the number the
        code actually uses.
    """
    atom_types_set = set()
    formal_charge_set = set()
    imp_H_set = set()
    n_nodes = []

    for path in smi_paths:
        supplier = load_molecules(path)
        for mol in supplier:
            if mol is None:
                continue
            if use_explicit_H and not ignore_H:
                mol = Chem.AddHs(mol)
            n_nodes.append(mol.GetNumAtoms())
            for atom in mol.GetAtoms():
                atom_types_set.add(atom.GetSymbol())
                formal_charge_set.add(atom.GetFormalCharge())
                if not use_explicit_H and not ignore_H:
                    imp_H_set.add(atom.GetTotalNumHs())

    return {
        "atom_types": sorted(atom_types_set),
        "formal_charge": sorted(formal_charge_set),
        "imp_H": sorted(imp_H_set),
        "max_n_nodes": (
            int(math.ceil(float(np.percentile(n_nodes, 99)))) if n_nodes else 0
        ),
        "n_nodes_observed_max": max(n_nodes) if n_nodes else 0,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--corpus",
        nargs="+",
        required=True,
        metavar="FILE",
        help="One or more corpus files to scan (.smi, .tsv or .sdf).",
    )
    parser.add_argument(
        "--use_explicit_H",
        action="store_true",
        default=False,
        help="Add explicit Hs before scanning atoms (match use_explicit_H=true in params).",
    )
    parser.add_argument(
        "--ignore_H",
        action="store_true",
        default=False,
        help="Omit implicit H counts from the report (match ignore_H=true in params).",
    )
    args = parser.parse_args()

    if args.use_explicit_H and args.ignore_H:
        print(
            "Error: --use_explicit_H and --ignore_H are mutually exclusive.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Scanning {len(args.corpus)} file(s):", flush=True)
    for path in args.corpus:
        print(f"  {path}", flush=True)

    features = scan_features(
        smi_paths=args.corpus,
        use_explicit_H=args.use_explicit_H,
        ignore_H=args.ignore_H,
    )

    print()
    print(f"atom_types    : {features['atom_types']}")
    print(f"formal_charge : {features['formal_charge']}")
    if not args.ignore_H:
        print(f"imp_H         : {features['imp_H']}")
    print(f"max_n_nodes   : {features['max_n_nodes']}  (99th percentile)")
    print(
        f"observed max  : {features['n_nodes_observed_max']}  "
        "(molecules above max_n_nodes are dropped at splitting)"
    )
    print()
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
