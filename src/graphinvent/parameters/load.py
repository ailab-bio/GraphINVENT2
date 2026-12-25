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
from typing import List, Optional, Union

import rdkit
from rdkit.Chem.rdmolfiles import SDMolSupplier

# A corpus file is one of these, and anything else is rejected by name rather
# than guessed at.
SMILES_SUFFIXES = (".smi", ".tsv", ".csv", ".txt")
SDF_SUFFIXES = (".sdf", ".mol")


def is_sdf(path: Union[str, Path]) -> bool:
    """Whether `path` names a connection-table corpus rather than a SMILES one."""
    return Path(path).suffix.lower() in SDF_SUFFIXES


def sanitize_flags() -> int:
    """
    Everything except kekulization and aromaticity perception.

    Kekulization is skipped because kekulizing a metal complex can fail on the
    aromatic rings bound to metals, and the failure is not chemically
    meaningful: the ring is aromatic and the metal is not part of it.

    AROMATICITY PERCEPTION IS SKIPPED SO THE FILE'S OWN BOND ORDERS SURVIVE,
    and that is the point of reading a connection table in the first place. With
    it on, RDKit discards the single/double pattern the file states and replaces
    it with aromatic flags, which `SDWriter` then re-emits as MDL bond type 4 --
    a bond order that says "aromatic" and no longer says which bonds were single
    and which double. Reading that back needs a Kekule structure to be
    re-derived, and for a ring carrying an exocyclic =O or =S there may be none.
    So the round trip corpus -> split file -> graph was LOSSY: measured
    2026-12-16 on 60 dev_zinc molecules, the corpus kekulized 0/60 failures
    while the split files written from it failed 3/60, and preprocessing died
    partway through the test split on a molecule that had entered as valid
    SMILES.
    
    With both flags off the molecules carry whatever the file says: a kekulized
    file gives single and double bonds, a type-4 file gives aromatic ones, and
    nothing is re-derived. Valence checking stays on, so a genuinely broken
    structure is still rejected.
    """
    return (
        rdkit.Chem.SanitizeFlags.SANITIZE_ALL
        ^ rdkit.Chem.SanitizeFlags.SANITIZE_KEKULIZE
        ^ rdkit.Chem.SanitizeFlags.SANITIZE_SETAROMATICITY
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
            mol, sanitizeOps=sanitize_flags(), catchErrors=True
        )
        if problems != rdkit.Chem.SanitizeFlags.SANITIZE_NONE:
            continue
        # Hydrogens are removed because GraphINVENT builds a heavy-atom graph
        # but counts its nodes with `Mol.GetNumAtoms()`, which counts explicit
        # hydrogens too: a 220-heavy-atom cage that keeps its crystallographic
        # hydrogens becomes a 420-node graph, `H` enters `atom_types`, and
        # preprocessing succeeds with hydrogens as vertices. A MOL2 or SDF
        # export carries them, and `removeHs=True` on the supplier above cannot
        # do this: it is a no-op under `sanitize=False`, which these files need
        # so their metals survive.
        mol = rdkit.Chem.RemoveHs(mol, sanitize=False)
        # RECOMPUTE IMPLICIT VALENCE, or every hydrogen count is zero.
        #
        # `RemoveHs(sanitize=False)` deletes the explicit hydrogen ATOMS and
        # leaves each heavy atom's implicit-hydrogen count at whatever it was
        # when the file said "these hydrogens are explicit", which is zero. The
        # count is not recomputed, because recomputing it is part of
        # sanitization and sanitization is off here on purpose.
        #
        # Nothing failed. `GetTotalNumHs()` simply returned 0, and that number
        # is a NODE FEATURE: `imp_H` is one of the four fields
        # `PreprocessingGraph.atom_features` encodes, and `scan_corpus_features`
        # builds the `imp_H` vocabulary from it. Measured 2026-12-16 against the
        # SMILES reader on the same five molecules: benzene came back as six
        # carbons with no hydrogens, ethanol's hydroxyl as an oxygen with none,
        # and all five disagreed. Every graph built from an SDF carried wrong
        # node features, and a model trained on one would have learned a
        # hydrogen-free chemistry.
        #
        # `strict=False` is the metal tolerance this whole function exists for:
        # it recomputes the valences it can and leaves an atom whose valence has
        # no organic rule alone, rather than raising on the Fe.
        mol.UpdatePropertyCache(strict=False)
        # Populate atomic chiral tags and `_CIPCode` on SDF structures so
        # `PreprocessingGraph` with `use_chirality: true` sees the same
        # tetrahedral stereochemistry as the SMILES reader.
        if mol.GetNumConformers() > 0:
            rdkit.Chem.AssignStereochemistryFrom3D(mol)
        rdkit.Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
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


_SMILES_SANITIZE_OPS = (
    rdkit.Chem.SanitizeFlags.SANITIZE_ALL
    ^ rdkit.Chem.SanitizeFlags.SANITIZE_SYMMRINGS
)


_LARGE_MOLECULE_SYMMRING_CUTOFF = 150


def mol_from_smiles(
    smiles: str, *, fast_scan: bool = False
) -> Optional[rdkit.Chem.Mol]:
    """
    Parse a SMILES string safely across both drug/PROTAC and cage size regimes.

    When `fast_scan=True` (used by `scan_corpus_features` for vocabulary
    detection only), skips full sanitization and ring-finding, calling only
    `UpdatePropertyCache(strict=False)` so element, formal-charge, implicit-H,
    and atom-count scanning runs at ~100,000 molecules/s without triggering
    RDKit's exponential `SymmetrizeSSSR` blow-up on polycyclic cages.

    When `fast_scan=False`:
      * Molecules up to 150 heavy atoms (all ZINC, glue, battery, surfactant,
        and PROTAC corpora) use standard `MolFromSmiles(smiles, sanitize=True)`,
        preserving exact RDKit stereochemistry and `_CIPCode` assignment.
      * Larger molecules (>150 heavy atoms, e.g. bridged cages) sanitize with
        `SANITIZE_ALL ^ SANITIZE_SYMMRINGS` followed by `FastFindRings` so
        RDKit's symmetric ring finder never OOMs.
    """
    if not smiles:
        return None
    mol = rdkit.Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None
    if fast_scan:
        try:
            mol.UpdatePropertyCache(strict=False)
        except (ValueError, RuntimeError):
            return None
        return mol
    if mol.GetNumAtoms() <= _LARGE_MOLECULE_SYMMRING_CUTOFF:
        return rdkit.Chem.MolFromSmiles(smiles, sanitize=True)
    problems = rdkit.Chem.SanitizeMol(
        mol, sanitizeOps=_SMILES_SANITIZE_OPS, catchErrors=True
    )
    if problems != rdkit.Chem.SanitizeFlags.SANITIZE_NONE:
        return None
    rdkit.Chem.FastFindRings(mol)
    return mol


class _SmilesCorpus:
    """Lazy iterable over a SMILES or tab-separated corpus file."""

    def __init__(self, path: Union[str, Path], *, fast_scan: bool = False) -> None:
        self.path = Path(path)
        self.fast_scan = fast_scan
        with open(self.path) as handle:
            first_line = handle.readline()
            self.has_header = "smiles" in first_line.lower()

    def _raw_smiles(self):
        with open(self.path) as handle:
            if self.has_header:
                next(handle, None)
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                yield stripped.split("\t")[0].split()[0]

    def __iter__(self):
        for smi in self._raw_smiles():
            yield mol_from_smiles(smi, fast_scan=self.fast_scan)

    def __len__(self) -> int:
        return sum(1 for _ in self._raw_smiles())


def molecules(
    path: Union[str, Path], *, fast_scan: bool = False
) -> Union[_SmilesCorpus, List]:
    """
    Read a corpus file and return its molecules.

    Dispatches on the file's suffix: a SMILES corpus comes back as a lazy
    `_SmilesCorpus` (parsed without `SANITIZE_SYMMRINGS`) and an SDF corpus as
    a list. Both support `len()` and iteration, which is all any caller uses.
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
    return _SmilesCorpus(path, fast_scan=fast_scan)
