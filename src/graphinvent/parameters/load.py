"""
Loading molecules from a corpus file: SMILES for organic corpora, SDF for
metal-organic ones.

That split is a chemical requirement. A coordination cage's metal-ligand bonds
are dative and directional, SMILES has no standard syntax for one, RDKit's `->`
extension is read by nothing else, and `MolToSmiles` on a metal complex drops or
re-interprets the coordination without failing. Serializing a cage through
SMILES is what reduced Ahmad (2024)'s 23 cages to disconnected ligands beside
isolated metal atoms, so the cage corpora stay connection tables. See
`scripts/cage-create-dataset.py`.
"""

# load general packages and functions
from pathlib import Path
from typing import List, Union

import rdkit
from rdkit.Chem.rdmolfiles import SDMolSupplier, SmilesMolSupplier

# A corpus file is one of these, and anything else is rejected by name rather
# than guessed at.
SMILES_SUFFIXES = (".smi", ".tsv", ".csv", ".txt")
SDF_SUFFIXES = (".sdf", ".mol")


def is_sdf(path: Union[str, Path]) -> bool:
    """Whether `path` names a connection-table corpus rather than a SMILES one."""
    return Path(path).suffix.lower() in SDF_SUFFIXES


def _sanitize_flags() -> int:
    """
    Everything except kekulization.

    Kekulizing a metal complex fails on the aromatic rings bound to metals, and
    the failure is not chemically meaningful: the ring is aromatic and the metal
    is not part of it. Valence checking stays on, so a genuinely broken
    structure is still rejected.
    """
    return (
        rdkit.Chem.SanitizeFlags.SANITIZE_ALL
        ^ rdkit.Chem.SanitizeFlags.SANITIZE_KEKULIZE
    )


def sdf_molecules(path: Union[str, Path]) -> List[rdkit.Chem.Mol]:
    """
    Read an SDF into a list of molecules, tolerating metals and dative bonds.

    Parsed with sanitization off and then sanitized without kekulization: the
    default path applies organic valence rules on read, an Fe with six nitrogen
    contacts violates them, and every cage comes back as None.

    A list and not a supplier. A SMILES corpus here reaches 1.3
    million molecules and is read as a lazy supplier for that reason, but an SDF
    corpus is derived from crystal structures and is bounded by how many of
    those exist -- 7,395 for MCD and 23 for the cages. Holding them is a few
    hundred megabytes at most, and the alternative is re-parsing the file once
    per group.

    A record that will not parse or will not sanitize is skipped, exactly as an
    unparseable SMILES line is, and the caller counts what it got.
    """
    supplier = SDMolSupplier(str(path), sanitize=False, removeHs=False)
    molecules: List[rdkit.Chem.Mol] = []
    for mol in supplier:
        if mol is None:
            continue
        problems = rdkit.Chem.SanitizeMol(
            mol, sanitizeOps=_sanitize_flags(), catchErrors=True
        )
        if problems != rdkit.Chem.SanitizeFlags.SANITIZE_NONE:
            continue
        # Hydrogens are removed because GraphINVENT builds a heavy-atom graph
        # but counts its nodes with `Mol.GetNumAtoms()`, which counts explicit
        # hydrogens too: a 220-heavy-atom cage that keeps its crystallographic
        # hydrogens becomes a 420-node graph, `H` enters `atom_types`, and
        # preprocessing succeeds with hydrogens as vertices. A CCDC MOL2 or SDF
        # export carries them, and `removeHs=True` on the supplier above cannot
        # do this: it is a no-op under `sanitize=False`, which these files need
        # so their metals survive.
        mol = rdkit.Chem.RemoveHs(mol, sanitize=False)
        if any(atom.GetSymbol() == "H" for atom in mol.GetAtoms()):
            raise ValueError(
                f"A structure in {path} keeps explicit hydrogens after "
                "`RemoveHs`, so it would become a graph with one node per "
                "hydrogen.\n"
                "A hydrogen RDKit will not remove is usually one bonded to "
                "nothing, or one carrying an isotope or charge label."
            )
        molecules.append(mol)
    return molecules


def molecules(path: Union[str, Path]) -> Union[SmilesMolSupplier, List]:
    """
    Read a corpus file and return its molecules.

    Dispatches on the file's suffix: a SMILES corpus comes back as a lazy
    `SmilesMolSupplier` and an SDF corpus as a list. Both support `len()` and
    iteration, which is all any caller uses.
    """
    suffix = Path(path).suffix.lower()
    if suffix in SDF_SUFFIXES:
        return sdf_molecules(path)
    if suffix not in SMILES_SUFFIXES:
        raise ValueError(
            f"{path} has suffix {suffix!r}, which is not a corpus format.\n"
            f"SMILES: {', '.join(SMILES_SUFFIXES)}. "
            f"Connection table: {', '.join(SDF_SUFFIXES)}."
        )

    # check first line of SMILES file to see if contains header
    with open(path) as smi_file:
        first_line = smi_file.readline()
        has_header = bool("SMILES" in first_line)

    # Property columns are tab-separated, so RDKit must be told the delimiter;
    # with the default it hands the whole "SMILES\tvalue" line to the parser and
    # every molecule comes back None.
    molecule_set = SmilesMolSupplier(
        str(path),
        sanitize=True,
        nameColumn=-1,
        titleLine=has_header,
        delimiter="\t" if "\t" in first_line else " \t",
    )
    return molecule_set
