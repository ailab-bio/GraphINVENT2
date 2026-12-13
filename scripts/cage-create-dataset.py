"""
Build the two coordination-cage corpora.

`--source mcd` writes the prior corpus: the metal-free macrocycles and organic
cages of the Macrocycles and Cages Database, which are already solvent-stripped,
disorder-free and geometry-optimized, so nothing here re-does that curation.

`--source moc` writes the task corpus: metal-organic cages, read from a
directory of CIF or MOL2 files the user supplies. There is no download for this
one. The 1,839-structure MOC set of Li et al. (Chem. Sci. 2022, 13, 13507,
10.1039/d2sc03171j) is a CSD subset distributed as refcodes, and CCDC's Access
Structures permits retrieving depositions individually but not in bulk, so the
structures are obtained outside this script and pointed at with `--input-dir`.

The metal-ligand bonds are inferred here, from coordinates, and that is the
whole point of this script. No CIF-to-SDF converter writes them: Open Babel's
`-icif -osdf` emits the organic connectivity and leaves every metal as an
unbonded atom. A cage converted that way is not a cage but a pile of
disconnected ligands beside some isolated metal atoms, and GraphINVENT builds
one connected graph by breadth-first search, so such a corpus cannot train
anything. Ahmad (2024) reports `avg_n_edges` 2.477 over her 23 cages with an
edges-per-node histogram that is zero at six, where a tris-bidentate Fe(II)
vertex must be, and a bond-type histogram with only two populated entries. That
is the signature of exactly this failure, and it explains a result the thesis
attributed to action-space size.
"""

import argparse
import io
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDetermineBonds, rdMolDescriptors
from rdkit.Chem.rdchem import BondType
from rdkit.Geometry import Point3D

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[1]

# Recorded for provenance only; `scripts/download_data.py` is what fetches it,
# and it pins this same commit.
MCD_COMMIT = "e1612989a86ad14d16b58a537e256e7a015c7994"
MCD_URL = f"https://github.com/siyuanyang11/MCD/raw/{MCD_COMMIT}/MCD_240611.zip"

# Elements treated as cage vertices. Restricted to the metals that actually
# appear in coordination-cage chemistry rather than to every metal, because the
# cutoff table below is only defensible for these.
CAGE_METALS = frozenset({"Fe", "Co", "Ni", "Zn", "Cu", "Mn", "Ru", "Pd", "Pt", "Ga"})

# Donor atoms a cage ligand binds through.
DONOR_ELEMENTS = frozenset({"N", "O", "S", "P"})

# Maximum metal-donor separation, in angstroms, for a contact to be called a
# bond. One number per donor element rather than per metal-donor pair: the
# spread across the first-row metals above is a few hundredths of an angstrom,
# well inside the margin these cutoffs already carry, and a per-pair table would
# imply a precision the inference does not have. Values bracket the ranges
# tabulated for first-row transition metals in Harding, Acta Cryst. D62:678
# (2006), widened by 0.15 A to admit the strained geometries a cage vertex is
# under. A contact shorter than 1.2 A is not a bond but a structure error and
# raises.
MAX_BOND_DISTANCE = {"N": 2.45, "O": 2.40, "S": 2.75, "P": 2.60}
MIN_BOND_DISTANCE = 1.2

# Coordination numbers each metal is allowed to show. A vertex outside its range
# means the cutoffs admitted a non-bonded contact or the structure is wrong, and
# either way the cage is dropped with its reason recorded rather than silently
# carried into training.
ALLOWED_COORDINATION = {
    "Fe": (4, 6),
    "Co": (4, 6),
    "Ni": (4, 6),
    "Zn": (4, 6),
    "Cu": (2, 6),
    "Mn": (4, 6),
    "Ru": (6, 6),
    "Pd": (4, 4),
    "Pt": (4, 4),
    "Ga": (4, 6),
}


# --- crystallographic CIF reading ------------------------------------------
#
# MCD ships 7,939 small-molecule CIFs and nothing in the dependency set reads
# one: RDKit's `MolFromMmcifFile` is for macromolecular mmCIF, and Open Babel is
# not a dependency here. They are Open Babel 2.4.1 output in space group P 1
# with a single `x,y,z` symmetry operation, so the asymmetric unit is already
# the full cell contents and no symmetry expansion is needed -- which is what
# makes reading them directly tractable.
#
# Two things still have to be handled and both are easy to get silently wrong.
# The cell holds Z > 1 copies of the molecule plus any counterions, so the
# molecule is one connected component of the cell and not the cell; and a
# molecule may be wrapped across the periodic boundary, so distances have to be
# taken under the minimum-image convention and the chosen component unwrapped
# before its geometry means anything.

# Single-bond covalent radii, Cordero et al., Dalton Trans. 2008, 2832.
COVALENT_RADII = {
    "H": 0.31,
    "B": 0.84,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "Na": 1.66,
    "Mg": 1.41,
    "Al": 1.21,
    "Si": 1.11,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "K": 2.03,
    "Ca": 1.76,
    "Ti": 1.60,
    "V": 1.53,
    "Cr": 1.39,
    "Mn": 1.39,
    "Fe": 1.32,
    "Co": 1.26,
    "Ni": 1.24,
    "Cu": 1.32,
    "Zn": 1.22,
    "Ga": 1.22,
    "Ge": 1.20,
    "As": 1.19,
    "Se": 1.20,
    "Br": 1.20,
    "Ru": 1.46,
    "Pd": 1.39,
    "Ag": 1.45,
    "Cd": 1.44,
    "In": 1.42,
    "Sn": 1.39,
    "Sb": 1.39,
    "Te": 1.38,
    "I": 1.39,
    "Pt": 1.36,
    "Au": 1.36,
    "Hg": 1.32,
    "Pb": 1.46,
}
# Added to the sum of two covalent radii to call a contact a bond. 0.45 A is the
# usual slack for crystallographic coordinates.
BOND_TOLERANCE = 0.45

# A component smaller than this is a counterion or a stray atom, not a
# macrocycle. MCD's smallest listed species is a 12-crown-4 at 12 heavy atoms.
MIN_COMPONENT_ATOMS = 12

# Bond ORDERS are perceived by RDKit's xyz2mol implementation, which searches
# over bond orders and formal charges. Two knobs matter:
#
#   `maxIterations=0`, its default, means unlimited, and on a few hundred-atom
#   macrocycles that search does not terminate in any useful time -- a 150
#   structure sample ran over ten minutes and was killed. A finite cap turns
#   those into a recorded rejection instead of a hang. Measured on a seeded
#   400-structure sample: 20 iterations resolves 86%, and a second pass at 400
#   brings it to 91.5% in 5.7 s total.
#
#   The charge is an input to that search and 1,965 of the 7,939 cells hold more
#   than one species, so a selected component is sometimes a genuine ion. Trying
#   neutral first and then +/-1, +/-2 is what admits those; the formula check
#   below is what keeps it from being a license to fit anything.
PERCEPTION_CAPS = (20, 400)
PERCEPTION_CHARGES = (0, -1, 1, -2, 2)


def parse_cif(text: str) -> tuple:
    """
    Read cell parameters, fractional coordinates and element symbols from a
    small-molecule CIF.

    Returns `(cell, fractional, symbols, symmetry_operations)`. Deliberately not
    a general CIF reader: it handles the `loop_` blocks these files contain and
    raises on anything whose space group is not P 1, rather than quietly reading
    an asymmetric unit as though it were a molecule.
    """
    cell: dict = {}
    fractional: list = []
    symbols: list = []
    operations: list = []
    keys = (
        "_cell_length_a",
        "_cell_length_b",
        "_cell_length_c",
        "_cell_angle_alpha",
        "_cell_angle_beta",
        "_cell_angle_gamma",
    )
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        for key in keys:
            if line.startswith(key + " "):
                cell[key] = float(line.split()[1])
        if line == "loop_":
            headers: list = []
            cursor = index + 1
            while cursor < len(lines) and lines[cursor].strip().startswith("_"):
                headers.append(lines[cursor].strip())
                cursor += 1
            is_symmetry = any(
                h.startswith(("_symmetry_equiv_pos", "_space_group_symop"))
                for h in headers
            )
            if is_symmetry:
                while cursor < len(lines):
                    row = lines[cursor].strip()
                    if not row or row.startswith(("_", "loop_", "#", "data_")):
                        break
                    operations.append(row.strip("'\""))
                    cursor += 1
            elif "_atom_site_type_symbol" in headers:
                column = {name: headers.index(name) for name in headers}
                while cursor < len(lines):
                    row = lines[cursor].strip()
                    if not row or row.startswith(("_", "loop_", "#", "data_")):
                        break
                    parts = row.split()
                    if len(parts) < len(headers):
                        break
                    symbols.append(parts[column["_atom_site_type_symbol"]])
                    fractional.append(
                        [
                            float(parts[column[f"_atom_site_fract_{axis}"]])
                            for axis in ("x", "y", "z")
                        ]
                    )
                    cursor += 1
            index = cursor
            continue
        index += 1

    missing = [key for key in keys if key not in cell]
    if missing:
        raise ValueError(f"CIF is missing cell parameters {missing}.")
    if not symbols:
        raise ValueError("CIF holds no atom site loop.")
    return cell, np.array(fractional), symbols, operations


def cell_to_matrix(cell: dict) -> np.ndarray:
    """
    The 3x3 matrix whose ROWS are the lattice vectors, so that
    `fractional @ matrix` is Cartesian. Standard crystallographic setting: a
    along x, b in the xy plane.
    """
    length_a = cell["_cell_length_a"]
    length_b = cell["_cell_length_b"]
    length_c = cell["_cell_length_c"]
    alpha = math.radians(cell["_cell_angle_alpha"])
    beta = math.radians(cell["_cell_angle_beta"])
    gamma = math.radians(cell["_cell_angle_gamma"])
    c_x = length_c * math.cos(beta)
    c_y = length_c * (math.cos(alpha) - math.cos(beta) * math.cos(gamma))
    c_y /= math.sin(gamma)
    c_z = math.sqrt(max(0.0, length_c**2 - c_x**2 - c_y**2))
    return np.array(
        [
            [length_a, 0.0, 0.0],
            [length_b * math.cos(gamma), length_b * math.sin(gamma), 0.0],
            [c_x, c_y, c_z],
        ]
    )


def periodic_components(
    fractional: np.ndarray, symbols: list, matrix: np.ndarray
) -> list:
    """
    Connected components of the cell's contact graph under the minimum-image
    convention, each one unwrapped.

    Each component is returned as `(atom_indices, unwrapped_fractional)`, where
    the coordinates are shifted by whole lattice vectors so the component is
    contiguous in space. Without that unwrapping a molecule straddling a cell
    face comes out as two half-molecules several angstroms apart, which perceives
    as two fragments and is the failure this function exists to prevent.
    """
    n_atoms = len(symbols)
    missing = sorted({s for s in symbols if s not in COVALENT_RADII})
    if missing:
        # Indexed rather than defaulted. A fabricated radius changes which
        # contacts count as bonds, and `periodic_components` is what picks the
        # connected component that becomes the molecule, so a wrong radius
        # changes the corpus in silence. Every other lookup in this file
        # indexes directly and therefore raises; this one defaulted to 1.5 A.
        raise ValueError(
            f"No covalent radius for {missing}, so their bonds cannot be "
            "perceived.\n"
            "Add them to COVALENT_RADII with a source (Cordero et al., Dalton "
            "Trans. 2008, 2832, is what the rest of the table uses)."
        )
    radii = np.array([COVALENT_RADII[symbol] for symbol in symbols])
    component_of = np.full(n_atoms, -1)
    components: list = []

    for seed in range(n_atoms):
        if component_of[seed] >= 0:
            continue
        shift = {seed: np.zeros(3)}
        order = [seed]
        component_of[seed] = len(components)
        stack = [seed]
        while stack:
            atom = stack.pop()
            delta = fractional - (fractional[atom] + shift[atom])
            image = np.round(delta)
            distance = np.linalg.norm((delta - image) @ matrix, axis=1)
            cutoff = radii + radii[atom] + BOND_TOLERANCE
            # The 0.4 A floor drops an atom against itself and any duplicate
            # site; a real bond is never that short.
            for other in np.nonzero((distance < cutoff) & (distance > 0.4))[0]:
                other = int(other)
                if component_of[other] >= 0:
                    continue
                component_of[other] = len(components)
                shift[other] = (
                    fractional[atom]
                    + shift[atom]
                    + (delta - image)[other]
                    - fractional[other]
                )
                order.append(other)
                stack.append(other)
        unwrapped = np.array([fractional[i] + shift[i] for i in order])
        components.append((order, unwrapped))

    components.sort(key=lambda item: -len(item[0]))
    return components


def formula_counts(formula: str) -> dict:
    """
    Element counts of a formula string, ignoring any trailing charge.

    `CalcMolFormula` writes a charge as a `+2` or `-` suffix and MCD's metadata
    writes neutral formulas, so the suffix is stripped before comparison. It has
    to be stripped as a unit: deleting the sign alone turns `...S2+2` into
    `...S22` and the comparison then fails on a molecule that was right.
    """
    formula = re.sub(r"[+-]\d*$", "", formula.strip())
    counts: dict = {}
    for element, number in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        if element:
            counts[element] = counts.get(element, 0) + (int(number) if number else 1)
    return counts


def perceive_bonds(mol: Chem.Mol) -> Chem.Mol:
    """
    Assign connectivity and bond orders from coordinates, trying each charge in
    turn and raising the iteration cap once before giving up.

    See `PERCEPTION_CAPS` for why the cap is finite and why the charge is swept.
    """
    failure: Exception = ValueError("no perception attempt was made")
    for cap in PERCEPTION_CAPS:
        for charge in PERCEPTION_CHARGES:
            candidate = Chem.Mol(mol)
            try:
                rdDetermineBonds.DetermineBonds(
                    candidate, charge=charge, maxIterations=cap, embedChiral=False
                )
                Chem.SanitizeMol(candidate)
                return candidate
            except (RuntimeError, ValueError) as error:
                failure = error
    raise failure


def read_cif_molecule(text: str, expected_formulas: list) -> Chem.Mol:
    """
    One molecule from one small-molecule CIF: the largest connected component of
    the cell, unwrapped, with bond orders perceived.

    `expected_formulas` is the species list the dataset's own metadata records
    for this structure. It is the quality gate on everything above -- component
    selection, unwrapping, charge sweep -- because a formula that matches one of
    the deposited species cannot have been reached by bonding the wrong atoms
    together. Pass an empty list only when no metadata exists.
    """
    cell, fractional, symbols, operations = parse_cif(text)
    if len(operations) > 1:
        raise ValueError(
            f"{len(operations)} symmetry operations; this reader handles P 1 only, "
            "where the listed sites are already the whole cell."
        )
    matrix = cell_to_matrix(cell)
    components = periodic_components(fractional, symbols, matrix)
    indices, unwrapped = components[0]
    if len(indices) < MIN_COMPONENT_ATOMS:
        raise ValueError(
            f"largest component has {len(indices)} atoms, below the "
            f"{MIN_COMPONENT_ATOMS} a macrocycle needs; the cell is probably all "
            "counterions."
        )

    cartesian = unwrapped @ matrix
    editable = Chem.RWMol()
    for index in indices:
        editable.AddAtom(Chem.Atom(symbols[index]))
    conformer = Chem.Conformer(len(indices))
    for position, coordinate in enumerate(cartesian):
        conformer.SetAtomPosition(
            position, Point3D(*[float(value) for value in coordinate])
        )
    editable.AddConformer(conformer)

    mol = perceive_bonds(editable.GetMol())
    if expected_formulas:
        formula = rdMolDescriptors.CalcMolFormula(mol)
        if formula_counts(formula) not in expected_formulas:
            raise ValueError(
                f"perceived formula {formula} is none of the "
                f"{len(expected_formulas)} species the metadata records for this "
                "structure, so the component or its bond orders are wrong."
            )
    return mol


def read_mcd_metadata(archive: zipfile.ZipFile) -> dict:
    """
    The species list per structure, out of the `data.xlsx` the archive ships.

    Parsed with the standard library because `openpyxl` is not a dependency and
    adding one to read a single sheet of 7,939 rows is not worth it: an .xlsx is
    a zip of XML, the sheet holds only inline numbers and shared-string indices,
    and the two columns needed are `Structure` and `molecules`.
    """
    with archive.open("data.xlsx") as handle:
        book = zipfile.ZipFile(io.BytesIO(handle.read()))
    shared = [
        "".join(re.findall(r"<t[^>]*>(.*?)</t>", chunk, re.S))
        for chunk in re.findall(
            r"<si>(.*?)</si>",
            book.read("xl/sharedStrings.xml").decode("utf-8", "replace"),
            re.S,
        )
    ]
    sheet = book.read("xl/worksheets/sheet1.xml").decode("utf-8", "replace")

    def row_values(row: str) -> list:
        values = []
        for cell in re.finditer(r"<c\b([^>]*)(?:/>|>(.*?)</c>)", row, re.S):
            attributes, body = cell.group(1), cell.group(2) or ""
            value = re.search(r"<v>(.*?)</v>", body, re.S)
            text = value.group(1) if value else ""
            if 't="s"' in attributes and text:
                text = shared[int(text)]
            values.append(text)
        return values

    rows = re.findall(r"<row[^>]*>(.*?)</row>", sheet, re.S)
    header = row_values(rows[0])
    structure_at = header.index("Structure")
    molecules_at = header.index("molecules")
    metadata = {}
    for row in rows[1:]:
        values = row_values(row)
        if len(values) > molecules_at and values[structure_at]:
            metadata[values[structure_at]] = [
                formula_counts(part) for part in values[molecules_at].split()
            ]
    return metadata


# The two tables above are indexed by the same metals and are edited by hand,
# so a desync is a silent miscount of coordination numbers.
assert set(CAGE_METALS) == set(ALLOWED_COORDINATION), (
    "CAGE_METALS and ALLOWED_COORDINATION must name the same metals; "
    f"mismatch: {set(CAGE_METALS) ^ set(ALLOWED_COORDINATION)}"
)
# `DATIVE_ACCEPTORS` in src/graphinvent/parameters/config.py has to agree with
# CAGE_METALS too, and cannot be asserted here because this script is
# deliberately standalone. A metal this script bonds and that list omits raises
# in `MolecularGraph._orient_dative` at reconstruction, naming both.


def read_structure(path: Path) -> Chem.Mol:
    """
    Parse one CIF or MOL2 without sanitization, so the metals survive.

    Sanitizing on read is what discards them: RDKit applies organic valence
    rules, an Fe with six nitrogen contacts violates them, and the molecule
    comes back as None.
    """
    suffix = path.suffix.lower()
    # `removeHs` is deliberately false here even though the corpus is a
    # heavy-atom graph. With `sanitize=False` it is a no-op anyway -- measured:
    # a molblock of ethanol with six explicit hydrogens comes back with all six
    # still present -- so asking for it only hides the fact that the hydrogens
    # are still there. They are removed by `strip_hydrogens` after sanitization,
    # which is the only point at which RDKit can do it.
    if suffix == ".mol2":
        mol = Chem.MolFromMol2File(str(path), sanitize=False, removeHs=False)
    elif suffix in (".sdf", ".mol"):
        mol = Chem.MolFromMolFile(str(path), sanitize=False, removeHs=False)
    elif suffix in (".cif", ".mmcif"):
        raise ValueError(
            f"{path} is a CIF, and this script cannot read a metal-organic one.\n"
            "A crystallographic CIF carries coordinates and no bonds, so the "
            "organic bond ORDERS have to be perceived before the metal-ligand "
            "bonds can be added, and `rdDetermineBonds` -- the only perception "
            "available here -- cannot run on a structure containing metals. "
            "(The `mcd` path parses CIFs because those structures are "
            "metal-free.)\n"
            "Export the cleaned structure as MOL2 or SDF instead: both carry an "
            "explicit connection table, PyMOL and Mercury both write them, and "
            "MOL2 is what Ahmad (2024) downloaded from the CCDC in the first "
            "place. See data/datasets/cage_moc/SOURCES.md."
        )
    else:
        raise ValueError(
            f"{path} has extension {suffix!r}, which this script does not read.\n"
            "Supported for --source moc: .mol2, .sdf, .mol."
        )
    if mol is None:
        raise ValueError(
            f"RDKit could not parse {path} even with sanitization off.\n"
            "The file is malformed rather than merely chemically unusual."
        )
    if mol.GetNumConformers() == 0:
        raise ValueError(
            f"{path} carries no coordinates.\n"
            "Metal-ligand bonds are inferred from interatomic distances, so a "
            "connectivity-only file cannot be used here."
        )
    return mol


def add_dative_bonds(mol: Chem.Mol, path: Path) -> tuple:
    """
    Add a dative bond from every donor atom to every metal it coordinates.

    Direction is donor -> metal, which is RDKit's convention for `BondType.DATIVE`
    and the one that leaves the donor's own valence accounting untouched. The
    metal therefore contributes no implicit hydrogens and needs no formal charge
    adjustment for the graph to be consistent.

    Returns the edited molecule and the number of bonds added.
    """
    conformer = mol.GetConformer()
    editable = Chem.RWMol(mol)
    metals = [
        atom.GetIdx() for atom in mol.GetAtoms() if atom.GetSymbol() in CAGE_METALS
    ]
    if not metals:
        raise ValueError(
            f"{path} contains none of the cage metals {sorted(CAGE_METALS)}.\n"
            "A metal-organic cage must have metal vertices; this is either an "
            "organic cage, which belongs in the `mcd` corpus, or the wrong file."
        )

    added = 0
    for metal_idx in metals:
        metal_position = conformer.GetAtomPosition(metal_idx)
        metal_symbol = mol.GetAtomWithIdx(metal_idx).GetSymbol()
        contacts = 0
        for atom in mol.GetAtoms():
            symbol = atom.GetSymbol()
            if symbol not in DONOR_ELEMENTS:
                continue
            distance = metal_position.Distance(conformer.GetAtomPosition(atom.GetIdx()))
            if distance < MIN_BOND_DISTANCE:
                raise ValueError(
                    f"{path}: {metal_symbol}{metal_idx} and {symbol}"
                    f"{atom.GetIdx()} are {distance:.2f} A apart.\n"
                    "No bond is that short. The structure is corrupt, or its "
                    "disorder was never resolved."
                )
            if distance > MAX_BOND_DISTANCE[symbol]:
                continue
            if editable.GetBondBetweenAtoms(atom.GetIdx(), metal_idx) is None:
                editable.AddBond(atom.GetIdx(), metal_idx, BondType.DATIVE)
                added += 1
            contacts += 1

        low, high = ALLOWED_COORDINATION[metal_symbol]
        if not low <= contacts <= high:
            raise ValueError(
                f"{path}: {metal_symbol}{metal_idx} came out {contacts}-coordinate, "
                f"outside the {low}-{high} this element supports.\n"
                "Either the distance cutoffs admitted a contact that is not a "
                "bond, or this vertex is not what it appears to be. It is not "
                "safe to guess which, so the cage is dropped."
            )

    return editable.GetMol(), added


def strip_hydrogens(mol: Chem.Mol, label: str) -> Chem.Mol:
    """
    Remove explicit hydrogens, and insist they are gone.

    This has to happen, and it has to happen after sanitization. GraphINVENT
    builds a heavy-atom graph but counts its nodes with `Mol.GetNumAtoms()`,
    which counts explicit hydrogens too, so a structure that keeps them becomes
    a graph with one node per hydrogen: a 220-heavy-atom cage with its
    crystallographic hydrogens is a 420-node graph. `max_n_nodes` would then
    either reject it or train on hydrogens as vertices, while
    `GetNumHeavyAtoms()` -- what the size report prints -- would still say 220,
    so the recommended `max_n_nodes` would be wrong by nearly a factor of two.

    `removeHs=True` on the readers above cannot do this, because it is a no-op
    when parsing with `sanitize=False`, which these files need so their metals
    survive.
    """
    stripped = Chem.RemoveHs(mol, sanitize=False)
    remaining = [a.GetIdx() for a in stripped.GetAtoms() if a.GetSymbol() == "H"]
    if remaining:
        raise ValueError(
            f"{label} still carries {len(remaining)} explicit hydrogens after "
            "`RemoveHs`.\n"
            "They would each become a node in the molecular graph. A hydrogen "
            "RDKit will not remove is usually one bonded to nothing, or one "
            "carrying an isotope or charge label."
        )
    return stripped


def sanitize_metal_complex(mol: Chem.Mol, label: str) -> Chem.Mol:
    """
    Sanitize a molecule carrying dative bonds, and insist it is one piece.

    Valence checking stays on and kekulization is turned off. Kekulizing a cage
    fails on the aromatic rings bound to metals and the failure is not
    chemically meaningful: the ring is aromatic and the metal is not part of it.

    The connectivity assertion is the one that matters. A cage is one connected
    graph, and GraphINVENT decodes one connected graph by breadth-first search,
    so a structure that comes out as several fragments cannot train anything.
    This is the check whose absence produced Ahmad (2024)'s result.
    """
    flags = Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
    problems = Chem.SanitizeMol(mol, sanitizeOps=flags, catchErrors=True)
    if problems != Chem.SanitizeFlags.SANITIZE_NONE:
        raise ValueError(
            f"{label} failed sanitization at {problems!r} even with dative bonds "
            "added and kekulization disabled.\n"
            "A cage that will not sanitize cannot be decomposed into subgraphs, "
            "so it is dropped rather than repaired."
        )
    fragments = Chem.GetMolFrags(mol)
    if len(fragments) != 1:
        raise ValueError(
            f"{label} is {len(fragments)} disconnected components after metal-"
            "ligand bond inference, not one.\n"
            "A cage is one connected graph. Either a ligand is not reaching any "
            "metal, or counter-ions and solvent were never stripped."
        )
    return mol


def write_sdf(rows: list, output: Path, extra_columns: tuple) -> list:
    """
    Write the corpus as an SDF, plus a TSV sidecar of its per-molecule metadata.

    SDF and not SMILES, and that is a requirement rather than a preference. A
    dative bond has a direction; SMILES has no standard syntax for one, RDKit's
    `->` extension is not read by anything else, and `MolToSmiles` on a metal
    complex silently drops or re-interprets the coordination. Writing the corpus
    through SMILES is precisely the step that destroyed the structures in
    Ahmad (2024), so this writes a connection table and the SMILES column does
    not exist. `preprocess` reads SDF directly; see
    `parameters.load.molecules`.

    Hydrogens are not written: GraphINVENT builds heavy-atom graphs, and the
    coordinates are kept because the encapsulation oracle will want them.

    Args:
    ----
        rows           : (mol, name, *extra) per molecule.
        output         : Path of the .sdf to write; the sidecar replaces its
                         suffix with .tsv.
        extra_columns  : Column names for the extra fields, in order.

    Returns:
    -------
        The rows actually written, which is `rows` minus anything that failed to
        round-trip. The caller reports its size distribution over this, not over
        what it hoped to write.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(output))
    # Aromatic bonds are written as MDL type 4 rather than kekulized. Insisting
    # on kekulization loses structures for no chemical reason: a perceived
    # aromatic N-H whose hydrogen has been removed has no kekule form, and
    # `SDWriter` aborts the whole file on the first one. Type 4 is read back by
    # RDKit, which is what reads this corpus; it is not portable to software
    # that demands a kekulized molfile, and neither is the dative bond below,
    # so this file is ours rather than an interchange format.
    writer.SetKekulize(False)
    written, failed = [], []
    try:
        for mol, name, *extra in rows:
            mol.SetProp("_Name", name)
            for column, value in zip(extra_columns, extra):
                mol.SetProp(column, str(value))
            # Round-tripped before it is kept. A molecule that will not survive
            # being written and read back cannot be preprocessed, and finding
            # that out here names the structure instead of failing later on a
            # corpus nobody can trace it to.
            try:
                block = Chem.MolToMolBlock(mol, kekulize=False)
                reread = Chem.MolFromMolBlock(block, sanitize=False, removeHs=False)
                if reread is None:
                    raise ValueError("re-read as None")
                if reread.GetNumAtoms() != mol.GetNumAtoms():
                    raise ValueError(
                        f"{mol.GetNumAtoms()} atoms written, "
                        f"{reread.GetNumAtoms()} read back"
                    )
                writer.write(mol)
                written.append((mol, name, *extra))
            # KekulizeException derives from ValueError, so it is covered.
            except (ValueError, RuntimeError) as error:
                failed.append((name, f"{type(error).__name__}: {error}"))
    finally:
        writer.close()

    if failed:
        print(f"* {len(failed)} structures would not round-trip through SDF:")
        for name, why in failed[:10]:
            print(f"    {name}: {why}")
        if len(failed) > 10:
            print(f"    ... and {len(failed) - 10} more")
    rows = written

    sidecar = output.with_suffix(".tsv")
    with open(sidecar, "w") as handle:
        handle.write("\t".join(("name", "n_heavy_atoms") + extra_columns) + "\n")
        for mol, name, *extra in rows:
            fields = [name, str(mol.GetNumHeavyAtoms())] + [str(v) for v in extra]
            handle.write("\t".join(fields) + "\n")
    print(f"* Wrote {len(rows)} structures to {output}")
    print(f"  metadata sidecar: {sidecar}")
    return rows


def report_sizes(rows: list) -> None:
    """Print the heavy-atom distribution, which is what sets `max_n_nodes`."""
    heavy = sorted(mol.GetNumHeavyAtoms() for mol, *_ in rows)
    if not heavy:
        # `write_sdf` drops anything that will not round-trip, so `rows` can
        # arrive empty even though the caller checked it was not.
        raise ValueError(
            "No structure survived writing, so there is no size distribution "
            "to report and the corpus is empty. The round-trip failures printed "
            "above are the reason."
        )
    percentile = heavy[min(len(heavy) - 1, int(0.99 * len(heavy)))]
    print(
        f"  heavy atoms: min {heavy[0]}, median {heavy[len(heavy) // 2]}, "
        f"99th percentile {percentile}, max {heavy[-1]}"
    )
    print(f"  -> max_n_nodes must be at least {heavy[-1]} for this corpus")


def build_moc(input_dir: Path, output: Path) -> None:
    """Convert a directory of metal-organic cage structures into an SDF."""
    paths = sorted(
        p
        for p in input_dir.iterdir()
        if p.suffix.lower() in (".cif", ".mmcif", ".mol2", ".sdf", ".mol")
    )
    if not paths:
        raise ValueError(
            f"{input_dir} holds no .cif, .mmcif, .mol2, .sdf or .mol file.\n"
            "This is the directory the cage structures go in. See "
            "data/datasets/cage_moc/SOURCES.md for where they come from."
        )

    rows, rejected = [], []
    for path in paths:
        try:
            mol = read_structure(path)
            mol, n_dative = add_dative_bonds(mol, path)
            mol = sanitize_metal_complex(mol, str(path))
            mol = strip_hydrogens(mol, str(path))
        except ValueError as exc:
            rejected.append((path.name, str(exc).splitlines()[0]))
            continue
        rows.append((mol, path.stem, n_dative))

    if not rows:
        raise ValueError(
            f"All {len(paths)} structures in {input_dir} were rejected.\n"
            + "\n".join(f"    {name}: {why}" for name, why in rejected)
        )

    rows = write_sdf(rows, output, ("n_dative_bonds",))
    report_sizes(rows)
    print(f"  dative bonds added: {sum(row[2] for row in rows)}")
    if rejected:
        print(f"* Rejected {len(rejected)} of {len(paths)}:")
        for name, why in rejected:
            print(f"    {name}: {why}")


def build_mcd(archive: Path, output: Path) -> None:
    """
    Convert the MCD archive into the metal-free prior corpus.

    MCD is 7,939 small-molecule CIFs of macrocycles and organic cages. It is
    Not counterion-free, contrary to what this repository assumed before the
    archive was read: 1,965 of the cells hold two to five distinct species, and
    `read_cif_molecule` takes the largest connected component and checks its
    formula against the species the archive's own metadata lists.
    """
    if not archive.exists():
        raise ValueError(
            f"{archive} does not exist.\n"
            "Fetch it first:  python scripts/download_data.py --source mcd"
        )

    with zipfile.ZipFile(archive) as handle:
        metadata = read_mcd_metadata(handle)
        names = sorted(n for n in handle.namelist() if n.lower().endswith(".cif"))
        if not names:
            raise ValueError(
                f"{archive} holds no .cif entries.\n"
                "Either the archive layout changed or this is the wrong file."
            )
        print(f"* Reading {len(names)} CIFs from {archive.name}.", flush=True)

        rows, rejected = [], {}
        for name in names:
            stem = Path(name).stem
            try:
                text = handle.read(name).decode("utf-8", "replace")
                mol = read_cif_molecule(text, metadata.get(stem, []))
                if any(a.GetSymbol() in CAGE_METALS for a in mol.GetAtoms()):
                    # MCD is a metal-free resource and this corpus is the
                    # metal-free prior; a metal here means the archive is not
                    # what it claims.
                    raise ValueError(
                        f"{stem} carries a cage metal; MCD is the metal-free prior."
                    )
                rows.append((strip_hydrogens(mol, stem), stem))
            except (ValueError, RuntimeError, KeyError) as exc:
                reason = str(exc).splitlines()[0]
                rejected.setdefault(reason[:70], []).append(stem)

    if not rows:
        raise ValueError(f"Every structure in {archive} was rejected.")

    rows = write_sdf(rows, output, ())
    report_sizes(rows)
    n_rejected = sum(len(v) for v in rejected.values())
    print(f"* Rejected {n_rejected} of {len(names)}:")
    for reason, stems in sorted(rejected.items(), key=lambda kv: -len(kv[1])):
        print(f"    {len(stems):5d}  {reason}  (e.g. {', '.join(stems[:3])})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("mcd", "moc"), required=True)
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="Directory of cage structure files. Required for --source moc.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=REPO_ROOT / "data/raw/mcd/MCD_240611.zip",
        help="The downloaded MCD archive. Used by --source mcd.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path of the .sdf to write; a .tsv metadata sidecar goes beside it.",
    )
    args = parser.parse_args()

    if args.source == "moc":
        if args.input_dir is None:
            parser.error("--source moc requires --input-dir")
        build_moc(args.input_dir, args.output)
    else:
        build_mcd(args.archive, args.output)


if __name__ == "__main__":
    sys.exit(main())
