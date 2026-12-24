#!/usr/bin/env python
"""
Report the stereochemistry every corpus carries and what the graph discards.

WHY THIS EXISTS. The corpora keep stereochemistry and the model cannot represent
it. `Chem.MolToSmiles` writes isomeric SMILES, so every builder's canonical form
retains stereocenters and double-bond geometry; `use_chirality` is **false** by
default, so `n_chirality` is 0, the node feature vector has no chirality block,
and `MolecularGraph` drops all of it at graph construction. Nothing warns.
Measured 2026-12-18: **63.1% of ZINC250k molecules carry stereochemistry**, with
222,217 defined centers and 17,447 stereo bonds, and every prior trains on it.

TWO CONSEQUENCES, AND THEY ARE DIFFERENT PROBLEMS.

1. The model is stereo-blind. Generated molecules are flat, and a flat molecule
   is not the same compound as either of its enantiomers. That is a modeling
   decision -- `use_chirality` is a SHAPE_KEY, so turning it on widens every
   stored tensor and invalidates every checkpoint -- and it belongs to the
   maintainer, not to this script. What this script refuses to let happen is for
   the decision to be taken by default and never noticed.

2. Stereoisomers are DUPLICATE TRAINING EXAMPLES. Deduplication in every builder
   is on the isomeric canonical SMILES, which is correct -- two enantiomers are
   two compounds and neither should be deleted -- but they decode to one graph,
   so the model sees the same training example two or more times and weights that
   scaffold accordingly. Measured: 0.66% of ZINC250k rows, 7.04% of
   `tpddb_protac` and 5.49% of `tpddb_glue`, the largest group being six rows of
   one graph. Turning `use_chirality` on removes this at the same time as (1),
   because the isomers then differ as graphs.

WHAT IS NOT A PROBLEM, measured so it is not re-litigated: the splits are safe.
`DataProcessor` computes Bemis-Murcko scaffolds with `includeChirality=False`, so
every stereoisomer of one molecule lands in one scaffold group and therefore one
split -- checked over all 1,223 collapsing groups of `tpddb_protac`, none of
which straddles. An identical graph cannot appear in both train and test.

    python scripts/check-stereochemistry.py                 # every built corpus
    python scripts/check-stereochemistry.py --corpus a.smi  # just these

Exit status is 0 always: this reports, it does not gate. There is nothing here a
corpus can get WRONG -- stereochemistry in a corpus is information, and the
number that matters is how much of it the current configuration throws away.
"""

import argparse
import collections
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "src" / "graphinvent")]

from rdkit import Chem, RDLogger  # noqa: E402

# The same set, in the same order, as scripts/check-kekulization.py. Kept as its
# own list rather than imported from there: a hyphenated filename is not an
# importable module name, and the alternative is a shared helper module for one
# tuple.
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


def corpus_path(name: str, data_root: Path) -> Path | None:
    """The corpus file of a dataset directory, whichever format and name."""
    directory = data_root / name
    if not directory.is_dir():
        return None
    for suffix in (".smi", ".sdf"):
        for candidate in sorted(directory.glob(f"*{suffix}")):
            return candidate
    return None


def survey(path: Path, limit: int | None):
    """Molecules, how many carry stereochemistry, and how many graphs collide."""
    if path.suffix == ".sdf":
        supplier = Chem.SDMolSupplier(str(path), sanitize=True, removeHs=False)
        mols = (m for m in supplier if m is not None)
    else:
        lines = [
            line.split()[0]
            for line in path.read_text().splitlines()
            if line.strip() and not line.lower().startswith("smiles")
        ]
        mols = (m for m in (Chem.MolFromSmiles(s) for s in lines) if m is not None)

    n = centers = stereo_bonds = with_stereo = 0
    flat: collections.Counter = collections.Counter()
    for mol in mols:
        if limit is not None and n >= limit:
            break
        n += 1
        a = sum(
            1
            for at in mol.GetAtoms()
            if at.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        )
        b = sum(
            1
            for bd in mol.GetBonds()
            if bd.GetStereo() != Chem.BondStereo.STEREONONE
        )
        centers += a
        stereo_bonds += b
        with_stereo += bool(a or b)
        # The graph the model sees: the same canonicalization with the
        # stereochemistry removed, which is what `use_chirality: false` leaves.
        flat[Chem.MolToSmiles(mol, isomericSmiles=False)] += 1
    collapsed = sum(v - 1 for v in flat.values() if v > 1)
    return n, with_stereo, centers, stereo_bonds, len(flat), collapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", nargs="+", type=Path)
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data" / "datasets")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="stop after this many molecules per corpus (for a quick look; the "
        "percentages are then over the first N, and the corpora are sorted by "
        "heavy-atom count, so a limit measures the SMALL molecules)",
    )
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")

    if args.corpus:
        targets = [(p.stem, p) for p in args.corpus]
    else:
        targets = [(name, corpus_path(name, args.data_root)) for name in CORPORA]

    print(f"{'corpus':24} {'molecules':>10} {'with stereo':>18} "
          f"{'centers':>9} {'st.bonds':>9} {'graphs':>9} {'collapsed':>12}")
    for name, path in targets:
        if path is None or not path.exists():
            print(f"{name:24} {'not built':>10}")
            continue
        n, with_stereo, centers, bonds, graphs, collapsed = survey(path, args.limit)
        pct = 100.0 * with_stereo / n if n else 0.0
        drop = 100.0 * collapsed / n if n else 0.0
        print(
            f"{name:24} {n:>10} {with_stereo:>10} ({pct:5.1f}%) "
            f"{centers:>9} {bonds:>9} {graphs:>9} "
            f"{collapsed:>7} ({drop:4.2f}%)",
            flush=True,
        )

    print()
    print("`with stereo` is what the corpus carries. `graphs` is how many distinct")
    print("molecules a STEREO-BLIND model would see, and `collapsed` the rows that")
    print("would then be the same training example twice.")
    print()
    print("`use_chirality` is TRUE since 2026-12-18, so the collapse column is now")
    print("a property of the corpus rather than a defect in the run: those rows are")
    print("distinct graphs to the model and each is trained on once. Read it as how")
    print("much stereochemistry the corpus carries where it matters -- and as what")
    print("would be lost if the key were ever turned back off. See AGENTS.md,")
    print("'The edge vocabulary', and RUN.md section B5.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
