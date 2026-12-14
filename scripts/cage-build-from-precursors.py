#!/usr/bin/env python
"""
Build an organic-cage corpus by assembling precursors, with no crystal database.

    python scripts/cage-build-from-precursors.py \
        --output data/datasets/cage_organic/cage_organic.smi

The precursor library is VENDORED at `tools/data/jelfs_cage_precursors.smi` and
is the default, so this runs with no external directory. That file carries the
citation in its own header; `tools/README.md` carries the full record.

WHY THIS EXISTS. **Do not add MCD or CSD-derived structures: we have no licence
for them.** Precursors are different in kind: a ligand drawn in a paper's scheme
is a chemical fact, and a cage assembled from two of them is this repository's
own construction.

THE PRECURSOR LIBRARY IS NOT OURS AND MUST BE CITED.

    Turcani, L.; Greenaway, R. L.; Jelfs, K. E.
    "Machine Learning for Organic Cage Property Prediction"
    Chem. Mater. 2019, 31 (3), 714-727.  doi:10.1021/acs.chemmater.8b03572

The precursor set is from that paper's Supporting Information
(`cm8b03572_si_002.zip`, member `database.smi`), vendored verbatim to
`tools/data/jelfs_cage_precursors.smi`. 191 precursors, each marking its
reactive sites with `[AsH2]` as a placeholder -- arsenic because it does not
otherwise occur in this chemistry. Cite the paper for the precursor library in
any manuscript that uses this corpus; see `tools/README.md` for the full record.

WHAT THIS SCRIPT DOES AND DOES NOT TAKE FROM THAT PAPER. It uses the precursor
SMILES. It does NOT use their 63,472-cage database, which is not in this SI;
their shape-persistence, cavity-size and symmetry models; or their
`create_structs.py`, which targets the 2018 `stk` API (`stk.StructUnit`,
`stk.CACHE_SETTINGS`) that no longer exists. The assembly below is ours.

GRAPHS, NOT GEOMETRY. GraphINVENT trains on molecular graphs, so this writes
connectivity and no coordinates: the topology fixes the connectivity exactly, so
no conformer search is needed to know what the molecule IS. That is also the
limitation -- see THE SHAPE-PERSISTENCE CAVEAT below. When the cage program
needs 3D, for `enclosed_cavity` or for docking, `stk` is the tool and this
corpus is the input to it rather than a substitute for it.

THE SHAPE-PERSISTENCE CAVEAT, WHICH MUST REACH THE MANUSCRIPT. The paper's
central finding is that **most hypothetical organic cages are not shape
persistent**: they collapse, and a collapsed cage has no intrinsic porosity.
Shape persistence is a property of the 3D structure and cannot be read off the
graph, so **this corpus is a corpus of constructible cage GRAPHS, a majority of
which would collapse if built.** For a generative prior over topology that is
arguably the right training signal, and it is NOT a set of usable cages. Do not
describe it as one. The paper's own models predict shape persistence from the
precursors alone at up to 93% accuracy; running them to filter this corpus is
the obvious next step and is not done here.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The placeholder the SI uses for a reactive site.
DUMMY = "As"

#: Functional groups the placeholder is replaced with, as the SI script does.
#: Only the imine pair is used by the topology below; the rest are recorded
#: because the precursor library is shared across all of them and a later
#: topology may want them.
FUNCTIONAL_GROUPS = {
    "amine": "N",
    "aldehyde": "C=O",
    "carboxylic_acid": "C(=O)O",
    "boronic_acid": "B(O)O",
    "thiol": "S",
    "terminal_alkene": "C=C",
    "alkyne": "C#C",
}

#: Tri4Di6: a tetrahedron. Four tritopic vertices, six ditopic edges, each edge
#: joining two vertices and each vertex meeting three edges. 4x3 = 6x2 = 12
#: bonds, so the stoichiometry closes exactly and the connectivity is fully
#: determined -- which is what makes a graph-level assembly possible at all.
#: This is the [4+6] imine condensation the paper identifies as the chemistry
#: most likely to give shape-persistent cages.
TETRAHEDRON_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def substitute(smiles: str, group: str) -> Chem.Mol:
    """The precursor with every `[AsH2]` placeholder replaced by `group`."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("precursor does not parse")
    edit = Chem.RWMol(mol)
    replacement = Chem.MolFromSmiles(group)
    if replacement is None:
        raise ValueError(f"functional group {group!r} does not parse")

    for atom in [a for a in edit.GetAtoms() if a.GetSymbol() == DUMMY]:
        neighbors = atom.GetNeighbors()
        if len(neighbors) != 1:
            raise ValueError(
                f"placeholder has {len(neighbors)} neighbors, expected 1"
            )
        anchor = neighbors[0].GetIdx()
        offset = edit.GetNumAtoms()
        edit.InsertMol(replacement)
        edit.AddBond(anchor, offset, Chem.BondType.SINGLE)
        edit.GetAtomWithIdx(atom.GetIdx()).SetAtomicNum(0)

    edit.BeginBatchEdit()
    for atom in edit.GetAtoms():
        if atom.GetAtomicNum() == 0:
            edit.RemoveAtom(atom.GetIdx())
    edit.CommitBatchEdit()

    out = edit.GetMol()
    Chem.SanitizeMol(out)
    return Chem.RemoveHs(out)


def reactive_sites(mol: Chem.Mol, pattern: str) -> list:
    """Indices of the matching atom in each functional group, in order."""
    query = Chem.MolFromSmarts(pattern)
    return [match[0] for match in mol.GetSubstructMatches(query)]


def build_tri4di6(tri: Chem.Mol, di: Chem.Mol) -> Chem.Mol:
    """
    One [4+6] imine cage from a trialdehyde and a diamine.

    Four copies of the trialdehyde sit on the tetrahedron's vertices and six
    copies of the diamine on its edges. Each of the twelve incidences condenses
    one aldehyde with one amine: the carbonyl oxygen is deleted and a C=N bond
    replaces it, which is exactly an imine condensation minus the water.
    """
    cage = Chem.RWMol()
    vertex_sites, edge_sites = [], []

    for _ in range(4):
        offset = cage.GetNumAtoms()
        cage.InsertMol(tri)
        vertex_sites.append([offset + i for i in reactive_sites(tri, "[CX3H1]=O")])
    for _ in range(6):
        offset = cage.GetNumAtoms()
        cage.InsertMol(di)
        edge_sites.append([offset + i for i in reactive_sites(di, "[NX3;H2]")])

    if any(len(s) != 3 for s in vertex_sites):
        raise ValueError("a vertex precursor does not carry exactly 3 aldehydes")
    if any(len(s) != 2 for s in edge_sites):
        raise ValueError("an edge precursor does not carry exactly 2 amines")

    used = {v: 0 for v in range(4)}
    doomed = []
    for edge_index, (left, right) in enumerate(TETRAHEDRON_EDGES):
        for vertex, nitrogen in ((left, edge_sites[edge_index][0]),
                                 (right, edge_sites[edge_index][1])):
            carbon = vertex_sites[vertex][used[vertex]]
            used[vertex] += 1
            oxygen = next(
                n.GetIdx() for n in cage.GetAtomWithIdx(carbon).GetNeighbors()
                if n.GetSymbol() == "O"
            )
            doomed.append(oxygen)
            cage.AddBond(carbon, nitrogen, Chem.BondType.DOUBLE)

    cage.BeginBatchEdit()
    for index in doomed:
        cage.RemoveAtom(index)
    cage.CommitBatchEdit()

    out = cage.GetMol()
    Chem.SanitizeMol(out)
    if len(Chem.GetMolFrags(out)) != 1:
        raise ValueError("assembled cage is not a single connected component")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--precursors", type=Path,
        default=REPO_ROOT / "tools/data/jelfs_cage_precursors.smi",
        help="the precursor library; defaults to the vendored copy",
    )
    parser.add_argument("--output", type=Path, required=True,
                        help="path of the .smi corpus to write")
    parser.add_argument("--limit", type=int, default=None,
                        help="stop after this many cages, for a trial run")
    args = parser.parse_args()

    raw = [line.strip() for line in args.precursors.read_text().splitlines()
           if line.strip() and not line.startswith("#")]
    print(f"* {len(raw)} precursors from {args.precursors}", flush=True)

    trialdehydes, diamines, skipped = [], [], 0
    for smiles in raw:
        try:
            n_sites = sum(
                1 for a in Chem.MolFromSmiles(smiles).GetAtoms()
                if a.GetSymbol() == DUMMY
            )
            if n_sites == 3:
                trialdehydes.append(substitute(smiles, FUNCTIONAL_GROUPS["aldehyde"]))
            elif n_sites == 2:
                diamines.append(substitute(smiles, FUNCTIONAL_GROUPS["amine"]))
        except (ValueError, AttributeError, RuntimeError):
            skipped += 1

    print(f"  {len(trialdehydes)} tritopic -> trialdehydes, "
          f"{len(diamines)} ditopic -> diamines, {skipped} unusable", flush=True)
    print(f"* Assembling up to {len(trialdehydes) * len(diamines)} "
          f"[4+6] imine cages.", flush=True)

    seen, rows, failed = set(), [], {}
    pairs = itertools.product(enumerate(trialdehydes), enumerate(diamines))
    for (tri_index, tri), (di_index, di) in pairs:
        if args.limit and len(rows) >= args.limit:
            break
        try:
            cage = build_tri4di6(tri, di)
            smiles = Chem.MolToSmiles(cage)
            if smiles in seen:
                continue
            seen.add(smiles)
            rows.append((smiles, f"tri{tri_index:03d}_di{di_index:03d}"))
        except (ValueError, RuntimeError, Chem.KekulizeException) as error:
            failed.setdefault(str(error).splitlines()[0][:70], []).append(
                f"tri{tri_index}_di{di_index}"
            )

    if not rows:
        raise SystemExit("No cage was assembled; check the precursor file.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as handle:
        handle.write("smiles\tname\n")
        for smiles, name in rows:
            handle.write(f"{smiles}\t{name}\n")

    heavy = sorted(Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s, _ in rows)
    n = len(heavy)
    print(f"\n* Wrote {n} unique cages to {args.output}", flush=True)
    if failed:
        print(f"* {sum(len(v) for v in failed.values())} pairs failed:", flush=True)
        for reason, names in sorted(failed.items(), key=lambda kv: -len(kv[1]))[:5]:
            print(f"    {len(names):5d}  {reason}", flush=True)
    print(f"\n  heavy atoms: min {heavy[0]}, median {heavy[n // 2]}, "
          f"99th pct {heavy[min(n - 1, int(0.99 * n))]}, max {heavy[-1]}", flush=True)
    print(f"  SET max_n_nodes: {heavy[min(n - 1, int(0.99 * n))]}", flush=True)
    print("\n  REMINDER: these are constructible cage GRAPHS. Most hypothetical\n"
          "  organic cages are not shape persistent and would collapse; that is\n"
          "  the finding of the paper the precursors come from, and it cannot be\n"
          "  read off a graph. Cite doi:10.1021/acs.chemmater.8b03572.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
