"""
The `DataProcessor` class contains functions for pre-processing training data,
including dataset splitting (random, Butina, or custom) and HDF5 conversion.
"""

# load general packages and functions
import os
import random
import sys
from pathlib import Path
from typing import List, Tuple

import h5py
import numpy as np
import parameters.load as load
import rdkit
import util

# load GraphINVENT-specific functions
from Analyzer import Analyzer
from MolecularGraph import PreprocessingGraph
from parameters.config import constants

# ---------------------------------------------------------------------------
# Dataset splitting — module-level functions
# ---------------------------------------------------------------------------


def _write_smiles(smiles: List[str], path: Path) -> None:
    """Write a list of SMILES strings, one per line, to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for smi in smiles:
            f.write(smi + "\n")


def _read_smiles_with_conditions(
    path: Path,
) -> Tuple[List[str], List[np.ndarray], List[str]]:
    """
    Read a tab-separated file with a SMILES column and optional property columns.

    Expected format (header required when properties are present)::

        SMILES\\tprop1\\tprop2
        CC(=O)O\\t-0.5\\t4.75

    If the file contains only SMILES (no tabs), returns empty condition lists.

    Returns:
        smiles_list:      SMILES strings, one per molecule.
        condition_vectors: Float32 arrays of shape (n_properties,), one per
                           molecule.  Empty list when no properties are present.
        condition_names:  Names of the property columns.  Empty list when none.

    Raises:
        ValueError: If any property value is non-numeric or a row has a wrong
                    number of columns.
    """
    smiles_list: List[str] = []
    condition_vectors: List[np.ndarray] = []
    condition_names: List[str] = []

    with open(path, "r") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip() and not ln.startswith("#")]

    if not lines:
        return smiles_list, condition_vectors, condition_names

    # Detect TSV: first line has tabs
    has_tabs = "\t" in lines[0]
    if not has_tabs:
        # Plain SMILES file — no conditions.  Skip a header line, matching the
        # detection `parameters.load.molecules` uses; otherwise the literal
        # string "SMILES" is split into the dataset as if it were a molecule.
        if "SMILES" in lines[0].upper().split()[0]:
            lines = lines[1:]
        for ln in lines:
            smiles_list.append(ln.split()[0])
        return smiles_list, condition_vectors, condition_names

    # Parse header
    header = lines[0].split("\t")
    if header[0].upper() != "SMILES":
        raise ValueError(
            f"Expected first column header to be 'SMILES', got '{header[0]}'. "
            "Conditioning TSV files must start with a 'SMILES' column."
        )
    condition_names = header[1:]
    n_props = len(condition_names)

    for line_no, ln in enumerate(lines[1:], start=2):
        parts = ln.split("\t")
        if len(parts) != len(header):
            raise ValueError(
                f"Line {line_no}: expected {len(header)} tab-separated fields, "
                f"got {len(parts)}."
            )
        smiles_list.append(parts[0])
        try:
            cond = np.array([float(v) for v in parts[1:]], dtype=np.float32)
        except ValueError as exc:
            raise ValueError(
                f"Line {line_no}: non-numeric property value — {exc}"
            ) from exc
        condition_vectors.append(cond)

    if n_props == 0:
        condition_vectors = []

    return smiles_list, condition_vectors, condition_names


def _write_smiles_with_conditions(
    smiles: List[str],
    condition_vectors: List[np.ndarray],
    condition_names: List[str],
    path: Path,
) -> None:
    """
    Write SMILES (and optional properties) to a tab-separated file.

    If ``condition_vectors`` is empty, writes plain SMILES (one per line).
    Otherwise writes a TSV with a header row.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        if condition_vectors:
            f.write("SMILES\t" + "\t".join(condition_names) + "\n")
            for smi, cond in zip(smiles, condition_vectors):
                vals = "\t".join(str(v) for v in cond.tolist())
                f.write(f"{smi}\t{vals}\n")
        else:
            for smi in smiles:
                f.write(smi + "\n")


def _random_split_indices(
    n: int,
    train_frac: float,
    valid_frac: float,
    seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Return shuffled integer indices split into train / valid / test."""
    indices = list(range(n))
    random.Random(seed).shuffle(indices)

    n_train = int(round(n * train_frac))
    n_valid = int(round(n * valid_frac))

    train_idx = indices[:n_train]
    valid_idx = indices[n_train : n_train + n_valid]
    test_idx = indices[n_train + n_valid :]

    # `random` groups nothing, so every molecule is its own group.
    _require_nonempty_splits(
        train_idx, valid_idx, test_idx, n, n, "random", train_frac, valid_frac
    )
    return train_idx, valid_idx, test_idx


def _scaffold_split_indices(
    smiles: List[str],
    train_frac: float,
    valid_frac: float,
    seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Group molecules by Bemis-Murcko scaffold and assign whole groups to splits.

    Largest group first, so the small tail lands in validation and test and the
    three splits share no scaffold. A random split would put close analogues on
    both sides and overstate generalization.

    Groups of equal size are ordered by `seed`, not by their scaffold SMILES.
    Alphabetical tie-breaking looks harmless and is not: for a bifunctional
    corpus most scaffolds are singletons, so once the large groups are consumed
    the walk proceeds in alphabetical order of the scaffold string. Every CRBN
    degrader's Murcko scaffold starts with the same glutarimide-phthalimide
    prefix, so they formed one contiguous alphabetical block that landed
    entirely in the tail: measured on the 21,429-molecule TPD-DB PROTAC set,
    train came out 64.5% CRBN while validation and test came out 99.6% and
    99.4% CRBN. That made `fcd` and `nll_test` a measurement against one E3
    chemistry, and checkpoint selection likewise.
    """

    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    groups: dict = {}
    n_ungrouped = 0
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit cannot parse SMILES on line {i + 1}: {smi}")
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        if not scaffold:
            # A molecule with no ring system has no Murcko scaffold, and RDKit
            # returns the empty string for it rather than failing. Collecting
            # those under one key made every acyclic molecule in the corpus a
            # single group, which is always the largest, and `_assign_groups`
            # fills train from the largest group first -- so the whole of it
            # landed in train. Measured on the 115,714-molecule Batt-SLM corpus,
            # 62,737 molecules (54.2%) are acyclic, and validation and test came
            # out with none of them at all: `fcd` against a cyclic-only
            # reference, `nll_test` not comparable to `nll_train`, and
            # checkpoint selection against a split missing the acyclic acetals
            # the solvent campaign is searching for. Its own group, keyed on the
            # molecule, so it cannot silently join another molecule's.
            n_ungrouped += 1
            groups.setdefault(f"__no_scaffold__{smi}", []).append(i)
        else:
            groups.setdefault(scaffold, []).append(i)

    print(
        f"  {len(groups)} distinct Bemis-Murcko scaffolds "
        f"({n_ungrouped} molecules with no ring system, each its own group).",
        flush=True,
    )
    return _assign_groups(
        groups, len(smiles), train_frac, valid_frac, seed, split_type="scaffold"
    )


def _require_nonempty_splits(
    train_idx: List[int],
    valid_idx: List[int],
    test_idx: List[int],
    n: int,
    n_groups: int,
    split_type: str,
    train_frac: float,
    valid_frac: float,
) -> None:
    """
    Raise if the assignment left train, validation or test with no molecules.

    An empty split was written as a zero-length .smi file, and the job then died
    where the loader opened it, with `OSError: File error: Invalid input file
    .../valid.smi` and nothing about splitting -- which sends the reader looking
    for a corrupt file instead of for a fraction that could not be met. Groups
    are assigned whole and largest first, so a corpus with few groups, or one
    whose largest group holds most of it, exhausts the molecules before
    validation or test is reached.
    """
    if train_idx and valid_idx and test_idx:
        return
    raise ValueError(
        f"The {split_type} split left a split empty: {len(train_idx)} train / "
        f"{len(valid_idx)} valid / {len(test_idx)} test, from {n} molecules in "
        f"{n_groups} group(s), at train_frac {train_frac} and valid_frac "
        f"{valid_frac} (test_frac {1.0 - train_frac - valid_frac:.3g}).\n"
        "Every split has a job that reads it, so none of the three may be "
        "empty. Use more molecules, change the fractions, or choose a "
        "split_type whose groups are smaller than the split they have to fill."
    )


def _assign_groups(
    groups: dict,
    n: int,
    train_frac: float,
    valid_frac: float,
    seed: int,
    split_type: str,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Assign whole groups to train, validation and test, largest group first.

    Shuffle first, then sort by descending group size. Python's sort is stable,
    so equal-sized groups keep the shuffled order and the tail is a random
    sample of singletons rather than an alphabetical sweep.

    `split_type` names the strategy in the empty-split message only; it is the
    caller's name for the grouping, which this function cannot infer from the
    group keys.
    """
    import random as _random

    ordered = sorted(groups.items(), key=lambda kv: kv[0])
    _random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda kv: -len(kv[1]))

    n_train_target = int(round(n * train_frac))
    n_valid_target = int(round(n * valid_frac))

    train_idx: List[int] = []
    valid_idx: List[int] = []
    test_idx: List[int] = []
    for _, members in ordered:
        if len(train_idx) < n_train_target:
            train_idx.extend(members)
        elif len(valid_idx) < n_valid_target:
            valid_idx.extend(members)
        else:
            test_idx.extend(members)

    _require_nonempty_splits(
        train_idx,
        valid_idx,
        test_idx,
        n,
        len(groups),
        split_type,
        train_frac,
        valid_frac,
    )
    return train_idx, valid_idx, test_idx


# Set by _warhead_scaffold_split_indices and read by util._record_preprocessing,
# so the split record carries the size of the guarantee rather than only the
# strategy name. The no-shared-warhead guarantee covers the molecules that
# yielded a warhead scaffold, and that count belongs beside the seed and the
# fractions.
LAST_SPLIT_NOTES: dict = {}


def _warhead_scaffold_split_indices(
    smiles: List[str],
    train_frac: float,
    valid_frac: float,
    seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Group bifunctional molecules by the Bemis-Murcko scaffold of their
    target-binding component, and assign whole groups to splits.

    A whole-molecule scaffold of a PROTAC contains every ring system in the
    molecule and so is nearly unique per compound: measured on 476 decomposed
    TPD-DB degraders, 95.4% of them have a scaffold of their own. Grouping by
    it therefore cannot hold analogues together, and the split degenerates into
    a random one. On that same sample, a whole-molecule scaffold split left
    44.7% of test molecules sharing a warhead scaffold with training, against
    0% under this strategy.

    Decomposition comes from PROTAC-Splitter and costs about 2 s per molecule,
    cached on disk by `metrics._components.decompose`. A molecule with no
    usable warhead scaffold, because the decomposition failed or because the
    warhead has no ring system, has nothing to group by, so it forms its own
    group and is counted. The no-shared-warhead guarantee therefore holds over
    the molecules that yielded a warhead scaffold, and the count of those that
    did not is printed.
    """
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from metrics._components import decompose, warhead_of

    print(
        f"* Decomposing {len(smiles)} molecules for a warhead_scaffold split. "
        "This is the expensive step; results are cached under "
        "tools/splitter-cache/.",
        flush=True,
    )
    fragments = decompose(list(smiles))

    groups: dict = {}
    n_ungrouped = 0
    for i, (smi, frag) in enumerate(zip(smiles, fragments)):
        warhead = warhead_of(frag["poi"])[0] if frag else None
        mol = Chem.MolFromSmiles(warhead) if warhead else None
        scaffold = (
            MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if mol is not None
            else None
        )
        if not scaffold:
            # Its own group, keyed on the molecule, so it cannot silently join
            # another warhead's group.
            n_ungrouped += 1
            groups.setdefault(f"__no_warhead_scaffold__{smi}", []).append(i)
        else:
            groups.setdefault(scaffold, []).append(i)

    global LAST_SPLIT_NOTES
    LAST_SPLIT_NOTES = {"n_without_warhead_scaffold": n_ungrouped}
    n_grouped = len(smiles) - n_ungrouped
    print(
        f"  {len(groups) - n_ungrouped} distinct warhead scaffolds over "
        f"{n_grouped} molecules; {n_ungrouped} yielded no warhead scaffold and "
        "were grouped alone, so the no-shared-warhead guarantee covers "
        f"{n_grouped} of {len(smiles)}.",
        flush=True,
    )
    if n_grouped == 0:
        raise ValueError(
            "split_type: warhead_scaffold, but PROTAC-Splitter decomposed none "
            "of the molecules, so there are no warheads to group by. Check that "
            "this dataset is bifunctional."
        )
    return _assign_groups(
        groups,
        len(smiles),
        train_frac,
        valid_frac,
        seed,
        split_type="warhead_scaffold",
    )


def _check_conditioning(
    file_columns: List[str],
    declared: List[str],
    condition_dim: int,
    smiles_file: Path,
) -> None:
    """
    Require the property columns in the file to be exactly what the config
    declares, in the same order.

    The condition vector is built positionally from the file's columns, while
    `conditioning.properties` is what generation later uses to label each slot
    and to look up the property function that scores it. Nothing connected the
    two. A config that listed the same properties in the other order trained on
    one property and reported it under the name of another, and every
    `condition_success_rate_<property>` and `condition_mae_<property>` it
    produced described the wrong column. There was no error and no warning:
    both orderings wrote a byte-identical HDF5.

    The same silence dropped property columns entirely when `conditioning` was
    left unset, which is how a conditional dataset came to be preprocessed as
    an unconditional one with `condition_dim: 0` as the only evidence.
    """
    declared = list(declared or [])

    if file_columns and condition_dim == 0:
        raise ValueError(
            f"{smiles_file} carries property columns {file_columns}, but "
            "condition_dim is 0, so they would be dropped and the dataset "
            "preprocessed as unconditional.\n"
            f"Set condition_dim: {len(file_columns)} and conditioning: "
            f"{{properties: {file_columns}, source: smiles_file}}, or remove "
            "the columns from the file."
        )

    if condition_dim == 0:
        return

    if not file_columns:
        raise ValueError(
            f"condition_dim is {condition_dim}, but {smiles_file} has no "
            "property columns. Provide a tab-separated file whose first column "
            "header is 'SMILES' followed by one column per property."
        )

    if len(file_columns) != condition_dim:
        raise ValueError(
            f"condition_dim is {condition_dim}, but {smiles_file} has "
            f"{len(file_columns)} property columns: {file_columns}."
        )

    if not declared:
        raise ValueError(
            f"{smiles_file} has property columns {file_columns} and "
            f"condition_dim is {condition_dim}, but conditioning.properties is "
            "unset, so nothing names the slots of the condition vector.\n"
            f"Set conditioning: {{properties: {file_columns}, source: "
            "smiles_file}}."
        )

    if declared != file_columns:
        raise ValueError(
            "conditioning.properties does not match the property columns of "
            f"{smiles_file}, and the two have to agree in order.\n"
            f"    config declares: {declared}\n"
            f"    file provides:   {file_columns}\n"
            "The condition vector is built from the file's columns in file "
            "order, while generation labels each slot from "
            "conditioning.properties, so a mismatch conditions on one property "
            "and reports it as another."
        )


def split_sdf_file(
    sdf_file: str,
    split_dir: str,
    split_type: str,
    train_frac: float,
    valid_frac: float,
    seed: int,
    max_n_nodes: int,
    condition_dim: int = 0,
) -> int:
    """
    Read `sdf_file`, split it, and write train.sdf / valid.sdf / test.sdf into
    `split_dir`.

    The connection-table counterpart of `split_smiles_file`. It exists because a
    metal-organic corpus cannot go through SMILES at all -- see
    `parameters.load` -- so the molecules are carried as `Mol` objects from the
    file to the splits and never serialized to a string.

    Grouping reuses `_assign_groups`, which only wants a dict of key to member
    indices and does not care where the keys came from.

    Returns:
        The number of molecules dropped for exceeding `max_n_nodes`, and the
        molecule count per split.
    """
    sdf_file = Path(sdf_file)
    split_dir = Path(split_dir)
    test_frac = 1.0 - train_frac - valid_frac

    if test_frac < 0:
        raise ValueError(f"train_frac ({train_frac}) + valid_frac ({valid_frac}) > 1.0")
    if not sdf_file.exists():
        raise FileNotFoundError(f"sdf_file not found: {sdf_file}")
    if condition_dim > 0:
        raise ValueError(
            f"condition_dim is {condition_dim} and the corpus is an SDF "
            f"({sdf_file}).\n"
            "Conditional training reads its condition vector from the property "
            "columns of a tab-separated SMILES file; there is no SDF property "
            "convention for it in this repository. Use a SMILES corpus for a "
            "conditional job, or add one and say so here."
        )

    print(f"* Reading structures from {sdf_file} ...", flush=True)
    molecules = load.sdf_molecules(sdf_file)
    print(f"  {len(molecules)} structures read.", flush=True)
    if not molecules:
        raise ValueError(f"{sdf_file} yielded no usable structures.")

    # Deduplicate and drop anything too large, in one pass.
    #
    # Structural deduplication uses canonical RDKit SMILES (including RDKit's
    # dative `->`/`<-` dialect for metal complexes, which round-trips cleanly
    # within RDKit), AND also checks `_Name` so duplicate depositions with the
    # same structure OR the same identifier are collapsed. Falls back to `_Name`
    # alone only if `MolToSmiles` fails.
    seen_smiles: dict = {}
    seen_names: dict = {}
    keep: list = []
    n_oversized = 0
    n_untitled = 0
    for index, mol in enumerate(molecules):
        # `GetNumAtoms`, matching `PreprocessingGraph.__init__`,
        # `split_smiles_file` and `scan_corpus_features`.
        if mol.GetNumAtoms() > max_n_nodes:
            n_oversized += 1
            continue
        smi_key = None
        try:
            smi_key = rdkit.Chem.MolToSmiles(mol, canonical=True) or None
        except (ValueError, RuntimeError):
            smi_key = None
        name_key = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
        if smi_key is None and not name_key:
            n_untitled += 1
        if smi_key is not None and smi_key in seen_smiles:
            continue
        if name_key and name_key in seen_names:
            continue
        if smi_key is not None:
            seen_smiles[smi_key] = index
        if name_key:
            seen_names[name_key] = index
        keep.append(index)

    if n_untitled:
        print(
            f"  {n_untitled} structures have neither a usable SMILES nor a "
            "title, so they could not be deduplicated against anything.",
            flush=True,
        )
    kept = [molecules[i] for i in keep]
    print(
        f"  {len(kept)} unique structures, {n_oversized} dropped above "
        f"max_n_nodes {max_n_nodes}.",
        flush=True,
    )

    if split_type == "random":
        train_idx, valid_idx, test_idx = _random_split_indices(
            len(kept), train_frac, valid_frac, seed
        )
    elif split_type == "scaffold":
        from rdkit.Chem.Scaffolds import MurckoScaffold

        def _organic_ligand_scaffold_key(mol) -> str:
            """
            For a metal-organic complex, disconnect dative/metal bonds and
            strip metal acceptors so cages sharing the same organic ligand or
            vertex scaffold group together rather than degenerating to random.
            """
            metal_idxs = [
                atom.GetIdx()
                for atom in mol.GetAtoms()
                if atom.GetSymbol() in constants.dative_acceptors
            ]
            if not metal_idxs:
                return MurckoScaffold.MurckoScaffoldSmiles(
                    mol=mol, includeChirality=False
                )
            rw = rdkit.Chem.RWMol(mol)
            for idx in sorted(metal_idxs, reverse=True):
                rw.RemoveAtom(idx)
            organic = rw.GetMol()
            scaffolds = set()
            for frag in rdkit.Chem.GetMolFrags(organic, asMols=True, sanitizeFrags=False):
                try:
                    rdkit.Chem.SanitizeMol(frag)
                    scaf = MurckoScaffold.MurckoScaffoldSmiles(
                        mol=frag, includeChirality=False
                    )
                    if not scaf:
                        scaf = rdkit.Chem.MolToSmiles(frag, canonical=True)
                except (ValueError, RuntimeError):
                    try:
                        scaf = rdkit.Chem.MolToSmiles(frag, canonical=True)
                    except (ValueError, RuntimeError):
                        scaf = ""
                if scaf:
                    scaffolds.add(scaf)
            return ".".join(sorted(scaffolds))

        groups: dict = {}
        for position, mol in enumerate(kept):
            try:
                scaffold = _organic_ligand_scaffold_key(mol)
            except (ValueError, RuntimeError):
                scaffold = ""
            key = scaffold if scaffold else f"__ungrouped_{position}"
            groups.setdefault(key, []).append(position)
        train_idx, valid_idx, test_idx = _assign_groups(
            groups, len(kept), train_frac, valid_frac, seed, split_type
        )
    else:
        raise ValueError(
            f"split_type: {split_type} is not implemented for an SDF corpus. "
            "Implemented: random, scaffold.\n"
            "`warhead_scaffold` decomposes with PROTAC-Splitter, which is a "
            "bifunctional-degrader model and has no meaning for a cage; "
            "`custom` is a hook with no implementation."
        )

    split_dir.mkdir(parents=True, exist_ok=True)
    for name, indices in (
        ("train", train_idx),
        ("valid", valid_idx),
        ("test", test_idx),
    ):
        path = split_dir / f"{name}.sdf"
        writer = rdkit.Chem.SDWriter(str(path))
        # KEKULE FORM, which is what the split files must carry: the default
        # edge vocabulary is SINGLE, DOUBLE, TRIPLE, DATIVE and has no aromatic
        # channel, so `PreprocessingGraph` kekulizes every molecule anyway.
        #
        # This wrote MDL bond type 4 until 2026-12-16, and that was lossy. Type
        # 4 records "aromatic" and discards which bonds were single and which
        # double, so reading it back needs a Kekule structure to be re-derived
        # and for a ring carrying an exocyclic =O there may be none. Measured on
        # 60 dev_zinc molecules: the corpus kekulized with no failures while the
        # split files written from it failed on three, and preprocessing died
        # partway through the test split -- after the splits had been written.
        #
        # `kekulize=True` is the writer default, so the call that turned it off
        # is simply gone. `load.sdf_molecules` no longer perceives aromaticity,
        # so these molecules already carry explicit bond orders and the writer
        # has nothing to do; the molecules kekulized below are the ones that
        # came from a type-4 file, and a structure with no Kekule form is named
        # here rather than aborting the whole file inside `SDWriter`.
        try:
            for position in indices:
                molecule = kept[position]
                if any(
                    bond.GetBondType() == rdkit.Chem.rdchem.BondType.AROMATIC
                    for bond in molecule.GetBonds()
                ):
                    editable = rdkit.Chem.RWMol(molecule)
                    try:
                        rdkit.Chem.Kekulize(editable, clearAromaticFlags=True)
                    except rdkit.Chem.rdchem.KekulizeException as error:
                        raise ValueError(
                            f"Structure {position} of {sdf_file} carries "
                            f"aromatic bonds RDKit cannot kekulize: {error}\n"
                            "The split files are written in Kekule form "
                            "because the edge vocabulary has no aromatic "
                            "channel. Drop this structure from the corpus."
                        ) from None
                    molecule = editable.GetMol()
                writer.write(molecule)
        finally:
            writer.close()

    print(
        f"  Wrote {len(train_idx)} train / {len(valid_idx)} valid / "
        f"{len(test_idx)} test structures to {split_dir}/",
        flush=True,
    )
    return n_oversized, {
        "train": len(train_idx),
        "valid": len(valid_idx),
        "test": len(test_idx),
    }


def split_smiles_file(
    smiles_file: str,
    split_dir: str,
    split_type: str,
    train_frac: float,
    valid_frac: float,
    seed: int,
    max_n_nodes: int,
    condition_dim: int = 0,
    conditioning: dict | None = None,
    use_chirality: bool = False,
) -> int:
    """
    Read `smiles_file`, split it, and write train.smi / valid.smi / test.smi
    into `split_dir`, the dataset's subdirectory for this split strategy.

    When the input file is a tab-separated TSV with property columns, the split
    files preserve the TSV format (including the header).

    Args:
        smiles_file : Path to the input SMILES file (plain or TSV).
        split_dir   : Directory where the split .smi files will be written.
        split_type  : One of "scaffold", "warhead_scaffold" or "random"; "custom"
                      is a hook with no implementation.
        train_frac  : Fraction of molecules for the training set.
        valid_frac  : Fraction for the validation set.
        seed        : Seed for the random split.
        max_n_nodes : Heavy-atom cap. Larger molecules cannot be represented at
                      this padding width and are dropped before splitting.
        condition_dim : Width of the condition vector, 0 for unconditional.
        conditioning  : The job's `conditioning` block, whose `properties` must
                      name the file's property columns in the file's order.
        use_chirality : Whether the graph representation carries a chiral tag.
                      Deduplication is keyed on the representation the model
                      sees, so that two stereoisomers the model cannot tell
                      apart cannot land in two different splits.

    Returns:
        The number of molecules dropped for exceeding `max_n_nodes`, and the
        molecule count per split.
    """
    smiles_file = Path(smiles_file)
    split_dir = Path(split_dir)
    test_frac = 1.0 - train_frac - valid_frac

    if test_frac < 0:
        raise ValueError(f"train_frac ({train_frac}) + valid_frac ({valid_frac}) > 1.0")
    if not smiles_file.exists():
        raise FileNotFoundError(f"smiles_file not found: {smiles_file}")

    print(f"* Reading SMILES from {smiles_file} …", flush=True)
    smiles, condition_vectors, condition_names = _read_smiles_with_conditions(
        smiles_file
    )
    has_conditions = bool(condition_vectors)
    print(f"  {len(smiles)} molecules read.", flush=True)

    # Before anything is written: the file's columns and the config's
    # declaration have to be the same list in the same order.
    _check_conditioning(
        list(condition_names),
        (conditioning or {}).get("properties") or [],
        int(condition_dim),
        smiles_file,
    )

    # Deduplicate on canonical SMILES before splitting.  A molecule present
    # twice in the input would otherwise land in two different splits, leaking
    # test molecules into training and inflating every novelty number.
    from rdkit import Chem

    seen: dict = {}
    keep: list = []
    n_oversized = 0
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        # Dropped here, in the same pass, because every stored tensor is padded
        # to `max_n_nodes` and a larger molecule has nowhere to go. Dropping
        # before the split keeps the three splits consistent with each other,
        # and the count is recorded in preprocessing.yaml.
        if mol is not None and mol.GetNumAtoms() > max_n_nodes:
            n_oversized += 1
            continue
        # Keyed on the representation the MODEL sees: tetrahedral R/S when
        # `use_chirality` is true, and flat otherwise. Double-bond E/Z geometry
        # is not encoded in the graph representation, so bond stereo is cleared
        # before canonicalizing so E/Z diastereomers that map to identical
        # graphs cannot straddle train/valid/test splits.
        if mol is not None:
            if use_chirality:
                mol_copy = Chem.Mol(mol)
                for bond in mol_copy.GetBonds():
                    if bond.GetStereo() != Chem.BondStereo.STEREONONE:
                        bond.SetStereo(Chem.BondStereo.STEREONONE)
                key = Chem.MolToSmiles(mol_copy, isomericSmiles=True)
            else:
                key = Chem.MolToSmiles(mol, isomericSmiles=False)
        else:
            key = smi
        if key in seen:
            continue
        seen[key] = i
        keep.append(i)
    n_dupes = len(smiles) - len(keep) - n_oversized
    if n_oversized:
        print(
            f"  Removed {n_oversized} molecule(s) larger than max_n_nodes "
            f"({max_n_nodes}) before splitting.",
            flush=True,
        )
    if n_dupes:
        print(
            f"  Removed {n_dupes} duplicate molecule(s) before splitting.",
            flush=True,
        )
    if n_dupes or n_oversized:
        smiles = [smiles[i] for i in keep]
        if has_conditions:
            condition_vectors = [condition_vectors[i] for i in keep]
    if has_conditions:
        print(f"  Condition properties: {condition_names}", flush=True)
    print(
        f"* Splitting ({split_type}): "
        f"{train_frac:.0%} train / {valid_frac:.0%} valid / {test_frac:.0%} test",
        flush=True,
    )

    if split_type == "scaffold":
        train_idx, valid_idx, test_idx = _scaffold_split_indices(
            smiles, train_frac, valid_frac, seed
        )
    elif split_type == "warhead_scaffold":
        train_idx, valid_idx, test_idx = _warhead_scaffold_split_indices(
            smiles, train_frac, valid_frac, seed
        )
    elif split_type == "random":
        train_idx, valid_idx, test_idx = _random_split_indices(
            len(smiles), train_frac, valid_frac, seed
        )
    else:
        raise NotImplementedError(
            "split_type: custom selected, but no custom split is implemented. "
            "Add your splitting logic to split_smiles_file() in "
            "graphinvent/DataProcessor.py."
        )

    train_smi = [smiles[i] for i in train_idx]
    valid_smi = [smiles[i] for i in valid_idx]
    test_smi = [smiles[i] for i in test_idx]

    split_dir.mkdir(parents=True, exist_ok=True)

    if has_conditions:
        train_cond = [condition_vectors[i] for i in train_idx]
        valid_cond = [condition_vectors[i] for i in valid_idx]
        test_cond = [condition_vectors[i] for i in test_idx]
        _write_smiles_with_conditions(
            train_smi, train_cond, condition_names, split_dir / "train.smi"
        )
        _write_smiles_with_conditions(
            valid_smi, valid_cond, condition_names, split_dir / "valid.smi"
        )
        _write_smiles_with_conditions(
            test_smi, test_cond, condition_names, split_dir / "test.smi"
        )
    else:
        _write_smiles(train_smi, split_dir / "train.smi")
        _write_smiles(valid_smi, split_dir / "valid.smi")
        _write_smiles(test_smi, split_dir / "test.smi")

    print(
        f"  Wrote {len(train_smi)} train / {len(valid_smi)} valid / {len(test_smi)} test "
        f"molecules to {split_dir}/",
        flush=True,
    )
    # The counts go back to the caller rather than being recounted from the
    # files later. `write_preprocessing_parameters` used to count LINES of
    # `<split>.smi`, which is one too many whenever the split carries a
    # property header and zero for a corpus that is not SMILES at all.
    return n_oversized, {
        "train": len(train_smi),
        "valid": len(valid_smi),
        "test": len(test_smi),
    }


# The HDF5 layout. `nodes` is dense, one row per subgraph; `edges` and the
# action probabilities are ragged, stored as a flat table of entries plus one
# int64 offset per row, so a row's cost follows its real bond count instead of
# `max_n_nodes`.
#
# Dense storage did not reach the sizes this project needs. A subgraph's
# adjacency is `max_n_nodes^2 x n_edge_features` whatever the molecule, so cost
# grows with the DECLARED maximum and occupancy falls as the square: a 300-node
# graph with 460 bonds fills 0.3% of its adjacency tensor, and its
# action-probability vector is one-hot. One row went from about 604 KB to about
# 10 KB, which is the difference between a 60 GB loader block and a 1 GB one.
#
# `nodes` stays dense because it is `max_n_nodes x n_node_features` bytes -- 4.5 KB
# at 300 nodes, under 1% of the old row -- and the model's readout wants it
# dense anyway, so sparsifying it would buy a rounding error and cost a
# scatter.
DENSE_DATASETS = ("nodes", "condition_vector")
RAGGED_DATASETS = ("edges", "action_probs")

# Dataset name -> storage dtype.
#
# `nodes` is one-hot, so int8 suffices. An `edges` entry is (node_i, node_j,
# bond_type), and the node indices are bounded by `max_n_nodes`, which
# `config.MAX_N_NODES_LIMIT` holds inside int16. An `action_probs` index runs up
# to `dim_action_probs`, past int16 at any useful size, so it is int32; its
# count accumulates once per deduplicated subgraph and is bounded by
# `batch_size`, which `save_group` checks against int16.
DATASET_DTYPES = {
    "nodes": np.dtype("int8"),
    "condition_vector": np.dtype("float32"),
    "edges_entries": np.dtype("int16"),
    "edges_offset": np.dtype("int64"),
    "action_probs_index": np.dtype("int32"),
    "action_probs_count": np.dtype("int16"),
    "action_probs_offset": np.dtype("int64"),
}

# Target size of one compressed chunk. A chunk has to be a few hundred kilobytes
# for gzip to find anything, and these arrays are mostly zeros or small
# integers.
CHUNK_TARGET_BYTES = 1 << 20


def _chunk_shape(shape: tuple, dtype: np.dtype) -> tuple:
    """
    Chunk shape for a compressed dataset: whole rows, about 1 MB per chunk.

    Chunks are whole rows so that reading row i decompresses only chunks that
    are entirely wanted; the loader reads long contiguous spans, so there is no
    read amplification.
    """
    row_bytes = max(1, int(np.prod(shape[1:])) * dtype.itemsize)
    rows = max(1, CHUNK_TARGET_BYTES // row_bytes)
    return (max(1, min(rows, shape[0])) if shape[0] else rows, *shape[1:])


class DataProcessor:
    """
    A class for preprocessing molecular sets and writing them to HDF files.
    """

    def __init__(self, path: str, is_training_set: bool = False) -> None:
        """
        Args:
        ----
            path (string)          : Full path/filename to SMILES file containing
                                     molecules.
            is_training_set (bool) : Indicates if this is the training set, as we
                                     calculate a few additional things for the training
                                     set.
        """
        # define some variables for later use
        self.path = path
        self.is_training_set = is_training_set
        self.condition_dim = getattr(constants, "condition_dim", 0)

        # When conditioning is enabled, store condition_vector in HDF5.
        self.dense_names = ["nodes"]
        if self.condition_dim > 0:
            self.dense_names.append("condition_vector")

        # Running entry counts for the two ragged datasets, so a group knows
        # where to append. Recovered from the offset arrays on restart.
        self.n_entries = {name: 0 for name in RAGGED_DATASETS}

        self.get_dataset_dims()  # creates `self.dims`

        # The SMILES strings and their property columns, read once. The molecule
        # window each group needs is parsed out of this list in
        # `get_molecule_subset`, which used to take it by enumerating an
        # `rdkit.SmilesMolSupplier`: enumeration restarts the supplier at the top
        # of the file, so every group re-parsed every line before the window it
        # wanted and the total parse count grew as the square of the corpus. A
        # group covers `batch_size` subgraphs, which at the default 1,000 and a
        # mean TPDdb route length of 58.5 is about 17 molecules, so the degrader
        # corpus took roughly 1,250 whole-file parses to walk once. At a measured
        # 299 us per molecule that is near an hour of pure re-parsing on 21,407
        # molecules, and months on the 1,298,401-molecule synthetic library,
        # which is to say the function could not preprocess it at all.
        #
        # An SDF corpus is held as molecules instead, because it is bounded by
        # how many crystal structures exist. See `parameters.load`.
        self.is_sdf = load.is_sdf(self.path)
        self.molecule_list: List = []

        if self.is_sdf:
            if self.condition_dim > 0:
                raise ValueError(
                    f"condition_dim is {self.condition_dim} and {self.path} is "
                    "an SDF.\n"
                    "Condition vectors come from the property columns of a "
                    "tab-separated SMILES file; there is no SDF convention for "
                    "them here."
                )
            self.molecule_list = load.sdf_molecules(self.path)
            self.smiles = []
            raw_cond, cond_names = [], []
        else:
            self.smiles, raw_cond, cond_names = _read_smiles_with_conditions(
                Path(self.path)
            )

        # Two readers see this file and they have to agree row for row:
        # `parameters.load.molecules`, which hands RDKit the lines and is what
        # the rest of the pipeline reads a split with, and
        # `_read_smiles_with_conditions` above, which supplies the SMILES and
        # the condition vectors paired by position. They detect the header
        # differently -- `"SMILES" in first_line` against a case-insensitive
        # comparison of the first column -- so a file headed `smiles` is one row
        # longer to one of them than to the other. Nothing downstream would
        # notice: the condition vectors come out the right shape and merely
        # belong to the next molecule each, all the way to the end of the file.
        # Only the SMILES path has two readers to disagree; an SDF is read once.
        n_rows_rdkit = (
            len(self.smiles) if self.is_sdf else len(load.molecules(self.path))
        )
        if n_rows_rdkit != len(self.smiles):
            raise ValueError(
                f"The two readers of {self.path} disagree on how many molecules "
                f"it holds: parameters.load.molecules sees {n_rows_rdkit} and "
                f"_read_smiles_with_conditions sees {len(self.smiles)}.\n"
                "They differ over the header line or over blank and commented "
                "lines, and the condition vectors are paired with the molecules "
                "by position, so each molecule would carry another molecule's "
                "property values. Write the header as 'SMILES' and remove blank "
                "and commented lines."
            )

        # Load condition vectors when conditioning is enabled.
        # condition_vectors[i] is a float32 array of shape (condition_dim,) for
        # the molecule on row i of the file.
        self.condition_vectors: List[np.ndarray] = []
        if self.condition_dim > 0:
            if not raw_cond:
                raise ValueError(
                    f"condition_dim={self.condition_dim} but no property columns "
                    f"found in {self.path}. Provide a tab-separated file with a "
                    "'SMILES' header and property columns."
                )
            if len(raw_cond[0]) != self.condition_dim:
                raise ValueError(
                    f"condition_dim={self.condition_dim} but the file has "
                    f"{len(raw_cond[0])} property columns: {cond_names}."
                )
            self.condition_vectors = raw_cond

        # placeholders
        self.molecule_subset = None
        self.condition_subset: List[np.ndarray] = []
        self.dataset = None
        self.skip_collection = None
        self.resume_idx = None
        self.training_set_properties = None
        self.restart_index_file = None
        self.hdf_file = None
        self.dataset_size = None
        self.parseable_rows: List[int] = []

        # get total number of molecules, and total number of subgraphs in their
        # decoding routes. `get_n_subgraphs` sets `self.n_molecules` to the
        # number RDKit can parse, which is what every index into the set counts.
        self.total_n_subgraphs = self.get_n_subgraphs()
        print(f"-- {self.n_molecules} molecules in set.", flush=True)
        print(f"-- {self.total_n_subgraphs} total subgraphs in set.", flush=True)

    def preprocess(self) -> None:
        """
        Prepares an HDF file holding the node features, the edges and the action
        probabilities, and slowly fills it in by looping over all the molecules
        in the data in groups (or "mini-batches").

        The file is written compressed in one pass. `nodes` is dense; `edges`
        and the action probabilities are ragged entry tables with one offset per
        row, so a row costs what its bond count costs rather than what
        `max_n_nodes` costs. See the layout note above `DENSE_DATASETS`.
        """
        # `train.smi` -> `train.h5`, `train.sdf` -> `train.h5`, written through
        # a `.partial` and moved into place at the end.
        #
        # The move is what makes the write atomic, and it replaces the
        # atomicity the deleted `.h5.chunked` intermediate provided by
        # accident: writing the final name in place with mode "w" truncates the
        # file every downstream job reads, and `resize_datasets` only runs after
        # the loop breaks, so an interrupted run left a file at its
        # over-allocated shape with an unwritten zero tail. Nothing detects
        # that -- `preprocessing.yaml` from the earlier successful run is still
        # there, `HDFDataset` reads the attributes and `nodes.shape[0]`
        # happily -- so training would resume on empty graphs with all-zero
        # targets, which is the same corruption the `init_idx` fix was about.
        # `util.save_checkpoint` already uses this pattern for checkpoints.
        final_path = Path(self.path).with_suffix(".h5")
        hdf_path = f"{final_path}.partial"
        restart_index_file = constants.split_dir + "index.restart"
        resuming = constants.restart and os.path.exists(restart_index_file)

        # "a" would reopen a half-written file from a crashed run and then fail
        # in `create_datasets` with "name already exists"; a fresh run must
        # start from an empty file.
        with h5py.File(hdf_path, "a" if resuming else "w") as self.hdf_file:
            self.restart_index_file = restart_index_file

            if resuming:
                self.restart_preprocessing_job()
            else:
                self.start_new_preprocessing_job()

                # keep track of the dataset size (to resize later)
                self.dataset_size = 0

            self.training_set_properties = None

            # this is where we fill the datasets with actual data by looping
            # over subgraphs in blocks of size `constants.batch_size`
            for idx in range(0, self.total_n_subgraphs, constants.batch_size):
                if not self.skip_collection:
                    self.get_molecule_subset()

                    # add `constants.batch_size` subgraphs from
                    # `self.molecule_subset` to the dataset (and if training
                    # set, calculate their properties and add these to
                    # `self.training_set_properties`)
                    # Written at the number of rows already written, not at the
                    # loop's multiple of `batch_size`. `get_subgraphs` flushes
                    # only on a molecule boundary, so a group almost always
                    # ends slightly above `batch_size` -- which is deliberate,
                    # and which made `idx` wrong: each group overwrote the
                    # previous one's tail, and `resize_datasets` then trimmed
                    # to `dataset_size`, which counts the rows produced rather
                    # than the last row written. So every split lost rows off
                    # the end of each group and gained a contiguous tail of
                    # rows nothing ever wrote, served to the model as an empty
                    # graph with an all-zero target. Measured on the committed
                    # dev_zinc split: 221 of 18,527 train rows, 42 of 2,367
                    # validation and 16 of 2,381 test, all contiguous at the
                    # end; it scales as (mean route length / 2) / batch_size,
                    # so about 3.8% on tpddb_protac at the default batch_size.
                    # Those rows also reach `nll_*`: an all-zero target
                    # normalizes to zeros, so the row contributes
                    # -log(1e-12) = 27.63 to the NLL sum while counting
                    # nothing toward `n_structures`.
                    self.get_subgraphs(init_idx=self.dataset_size)

                    util.write_last_molecule_idx(
                        last_molecule_idx=self.resume_idx,
                        dataset_size=self.dataset_size,
                        restart_file_path=constants.split_dir,
                    )

                if self.resume_idx >= self.n_molecules:
                    # all molecules have been processed

                    # trim to the rows actually written
                    self.resize_datasets()
                    print("Datasets resized.", flush=True)

                    if self.is_training_set:
                        # No `not constants.restart` guard: that made the write
                        # impossible in exactly the case restart exists for, so
                        # a resumed job finished without train.csv and every
                        # later training job then failed to load it.
                        print("Writing training set properties.", flush=True)
                        util.save_training_set_properties(
                            training_set_properties=self.training_set_properties
                        )

                    break

        # Only now does the split's `.h5` appear, so no job can ever open a
        # half-written one. There is no second pass over the data: the datasets
        # are created compressed and resizable, where this used to write an
        # uncompressed `.h5.chunked` and copy it row-block by row-block into a
        # gzipped twin, holding both on disk at once -- on a corpus padded to
        # cage sizes, double a figure already in the hundreds of gigabytes.
        os.replace(hdf_path, final_path)

        # `missing_ok`: the file is absent when nothing was ever in progress,
        # for instance an empty split whose loop body never ran, and its
        # absence is not a failure worth raising on at the end of a successful
        # job.
        Path(self.restart_index_file).unlink(missing_ok=True)

    def restart_preprocessing_job(self) -> None:
        """
        Restarts a preprocessing job. Uses an index specified in the dataset
        directory to know where to resume preprocessing.
        """
        try:
            self.resume_idx, self.dataset_size = util.read_last_molecule_idx(
                restart_file_path=constants.split_dir
            )
        except (OSError, ValueError, IndexError):
            # IndexError is the one that matters and was missing: the restart
            # file is two comma-separated integers, and a job killed partway
            # through writing it leaves a single field, which `np.genfromtxt`
            # returns as a 0-d array and indexing raises IndexError on. That is
            # the most likely corruption of this file and it defeated the whole
            # point of this fallback.
            self.resume_idx, self.dataset_size = 0, 0
        self.skip_collection = bool(
            self.resume_idx == self.n_molecules and self.is_training_set
        )

        # load dictionary of previously created datasets (`self.dataset`)
        self.load_datasets(hdf_file=self.hdf_file)

    def start_new_preprocessing_job(self) -> None:
        """
        Starts a fresh preprocessing job.
        """
        self.resume_idx = 0
        self.skip_collection = False

        # create a dictionary of empty HDF datasets (`self.dataset`)
        self.create_datasets(hdf_file=self.hdf_file)

    def get_subgraphs(self, init_idx: int) -> None:
        """
        Adds `constants.batch_size` subgraphs from `self.molecule_subset` to the
        HDF dataset (and if currently processing the training set, also
        calculates the full graphs' properties and adds these to
        `self.training_set_properties`).

        Args:
        ----
            init_idx (int) : As analysis is done in blocks/slices, `init_idx` is
                             the start index for the next block/slice to be taken
                             from `self.molecule_subset`.
        """
        data_subgraphs, data_action_probs, molecular_graph_list = [], [], []
        data_condition_vectors: List[np.ndarray] = []

        # Maps the hash of a subgraph's bytes to the indices in
        # `data_subgraphs` that hash to it. Scanning the list and comparing
        # arrays instead was quadratic in the group size and dominated
        # preprocessing: a 400-molecule run spent 48 s of 87 s on 12 million
        # array comparisons. Hashes rather than the bytes themselves because a
        # subgraph is ~20 KB and the group holds a thousand of them; the
        # arrays are still compared on a hit, so the match stays exact.
        subgraph_index: dict = {}

        molecules_processed = 0  # keep track of the number of molecules processed

        # loop over all the `PreprocessingGraph`s, enumerated so we can look up
        # the corresponding condition vector by position in the subset.
        for mol_pos, graph in enumerate(map(self.get_graph, self.molecule_subset)):
            if graph is None:
                # unparseable SMILES: skipped here and by `get_n_subgraphs`
                continue
            molecular_graph_list.append(graph)

            # Condition vector for this molecule (all-zero when unconditional).
            if self.condition_dim > 0:
                mol_condition = self.condition_subset[mol_pos]
            else:
                mol_condition = None

            # One pass over the whole decoding route; see
            # `PreprocessingGraph.get_decoding_route`.
            for subgraph, action_probs in graph.get_decoding_route():
                if self.condition_dim > 0:
                    # When conditioning is enabled, store every subgraph
                    # separately (no deduplication) so each carries its
                    # molecule's condition vector.
                    data_subgraphs.append(subgraph)
                    data_action_probs.append(action_probs)
                    data_condition_vectors.append(mol_condition)
                else:
                    # Deduplicate identical subgraphs, merging their action
                    # counts.
                    key = hash((subgraph[0].tobytes(), subgraph[1].tobytes()))
                    match = None
                    for idx in subgraph_index.get(key, ()):
                        existing = data_subgraphs[idx]
                        if np.array_equal(subgraph[0], existing[0]) and np.array_equal(
                            subgraph[1], existing[1]
                        ):
                            match = idx
                            break
                    if match is None:
                        subgraph_index.setdefault(key, []).append(len(data_subgraphs))
                        data_subgraphs.append(subgraph)
                        data_action_probs.append(action_probs)
                    else:
                        data_action_probs[match] += action_probs

            # This molecule's whole decoding route is now in the buffer.
            molecules_processed += 1

            # Flush only on a molecule boundary.  Flushing mid-route and then
            # counting the molecule as processed silently discarded the rest of
            # its route -- ~9% of all training states on the shipped debug set.
            # The group may therefore end slightly above `batch_size`, which is
            # fine: the HDF datasets are allocated from `get_n_subgraphs`, an
            # upper bound that deduplication only ever reduces.
            len_data_subgraphs = len(data_subgraphs)
            if len_data_subgraphs >= constants.batch_size:
                self.save_group(
                    data_subgraphs=data_subgraphs,
                    data_action_probs=data_action_probs,
                    group_size=len_data_subgraphs,
                    init_idx=init_idx,
                    data_condition_vectors=data_condition_vectors,
                )

                # get molecular properties for group iff it's the training set
                self.compute_training_set_properties(
                    molecular_graphs=molecular_graph_list,
                    group_size=len_data_subgraphs,
                )

                # keep track of the last molecule to be processed in
                # `self.resume_idx`
                self.resume_idx += molecules_processed
                self.dataset_size += len_data_subgraphs

                return None

        n_processed_subgraphs = len(data_subgraphs)
        if n_processed_subgraphs == 0:
            # Nothing left to write (e.g. an empty trailing subset); writing a
            # zero-length group would raise a broadcast error in `save_group`.
            return None

        # save group with < `constants.batch_size` subgraphs (e.g. last block)
        self.save_group(
            data_subgraphs=data_subgraphs,
            data_action_probs=data_action_probs,
            group_size=n_processed_subgraphs,
            init_idx=init_idx,
            data_condition_vectors=data_condition_vectors,
        )

        # get molecular properties for this group iff it's the training set
        self.compute_training_set_properties(
            molecular_graphs=molecular_graph_list, group_size=n_processed_subgraphs
        )

        # keep track of the last molecule to be processed in `self.resume_idx`
        self.resume_idx += molecules_processed  # number of molecules processed
        self.dataset_size += n_processed_subgraphs  # subgraphs processed

        return None

    def create_datasets(self, hdf_file: h5py._hl.files.File) -> None:
        """
        Creates the HDF5 datasets (`self.dataset`), compressed and resizable.

        Compression is set here rather than in a second pass over a finished
        uncompressed file, because a chunked HDF5 dataset allocates nothing for
        chunks nobody has written: the generous `total_n_subgraphs` shape below
        costs no disk until it is filled, and the resize at the end trims the
        logical shape. Writing compressed from the start therefore removes the
        intermediate file entirely rather than trading it for anything.

        Args:
        ----
            hdf_file (h5py._hl.files.File) : HDF5 file which will contain the datasets.
        """
        self.dataset = {}

        # What the loader needs in order to densify a row without importing the
        # job configuration. Recorded on the file so a split describes itself.
        hdf_file.attrs["max_n_nodes"] = constants.max_n_nodes
        hdf_file.attrs["n_node_features"] = constants.n_node_features
        hdf_file.attrs["n_edge_features"] = constants.n_edge_features
        hdf_file.attrs["dim_action_probs"] = int(constants.dim_action_probs[0])

        def make(name: str, shape: tuple, dtype: np.dtype) -> h5py.Dataset:
            return hdf_file.create_dataset(
                name,
                shape,
                maxshape=(None, *shape[1:]),
                dtype=dtype,
                chunks=_chunk_shape(shape, dtype),
                compression="gzip",
                compression_opts=4,
                # A no-op for int8, worth having for the wider index and offset
                # arrays, whose high bytes are near-constant.
                shuffle=True,
            )

        for name in self.dense_names:
            self.dataset[name] = make(
                name,
                (self.total_n_subgraphs, *self.dims[name]),
                DATASET_DTYPES[name],
            )

        # The ragged pair: a flat entry table that grows as groups are appended,
        # and one offset per row. `offset[i]` is where row i's entries begin and
        # `offset[n_rows]` is the total, so a row is `entries[offset[i]:offset[i
        # + 1]]` and the restart path recovers the append position from it.
        for name in RAGGED_DATASETS:
            for suffix, width in self.dims[name].items():
                key = f"{name}_{suffix}"
                shape = (0, width) if width else (0,)
                self.dataset[key] = make(key, shape, DATASET_DTYPES[key])
            key = f"{name}_offset"
            self.dataset[key] = make(
                key, (self.total_n_subgraphs + 1,), DATASET_DTYPES[key]
            )
            self.dataset[key][0] = 0

    def resize_datasets(self) -> None:
        """
        Trims the datasets to the number of rows actually written.

        Much longer datasets are allocated up front, because how many subgraphs
        deduplication will merge cannot be predicted. The ragged entry tables
        need no trimming: they are resized to fit on every append, so they are
        already exact.
        """
        for name in self.dense_names:
            self.dataset[name].resize((self.dataset_size, *self.dims[name]))
        for name in RAGGED_DATASETS:
            self.dataset[f"{name}_offset"].resize((self.dataset_size + 1,))

    def get_dataset_dims(self) -> None:
        """
        Records the per-row shape of each dense dataset and the entry width of
        each ragged one, in `self.dims`.

        Shapes:
        ------
            dims["nodes"]            : (max N nodes, N node features)
            dims["condition_vector"] : (condition_dim,)
            dims["edges"]            : {"entries": 3}  -- (node_i, node_j, bond_type)
            dims["action_probs"]     : {"index": 0, "count": 0}  -- flat, 1-D
        """
        self.dims = {}
        self.dims["nodes"] = tuple(constants.dim_nodes)
        cond_dim = getattr(constants, "condition_dim", 0)
        if cond_dim > 0:
            self.dims["condition_vector"] = (cond_dim,)

        # A width of 0 means a 1-D dataset of scalars.
        self.dims["edges"] = {"entries": 3}
        self.dims["action_probs"] = {"index": 0, "count": 0}

    def get_graph(self, mol: rdkit.Chem.Mol) -> PreprocessingGraph:
        """
        Converts an `rdkit.Chem.Mol` object to `PreprocessingGraph`.

        Args:
        ----
            mol (rdkit.Chem.Mol) : Molecule to convert.

        Returns:
        -------
            molecular_graph (PreprocessingGraph) : Molecule, now as a graph.
        """
        if mol is None:
            return None
        # Kekulization is `PreprocessingGraph.__init__`'s, since 2026-12-15: it
        # was here, which meant every other route into that class skipped it.
        return PreprocessingGraph(molecule=mol, constants=constants)

    def get_molecule_subset(self) -> None:
        """
        Fills `self.molecule_subset` with up to `constants.batch_size` molecules
        from `self.smiles`, starting at `self.resume_idx`.

        `self.resume_idx` and `self.n_molecules` both count only the molecules
        RDKit can parse, so the window is taken over `self.parseable_rows` and
        each molecule is parsed from the file row it came from. The condition
        vectors are indexed by that same file row.
        """
        init_idx = self.resume_idx
        max_idx = min(init_idx + constants.batch_size, self.n_molecules)
        self.molecule_subset = []
        self.condition_subset = []

        for row in self.parseable_rows[init_idx:max_idx]:
            if self.is_sdf:
                self.molecule_subset.append(self.molecule_list[row])
            else:
                self.molecule_subset.append(rdkit.Chem.MolFromSmiles(self.smiles[row]))
            if self.condition_dim > 0:
                self.condition_subset.append(self.condition_vectors[row])

    def get_n_subgraphs(self) -> int:
        """
        Calculates the total number of subgraphs in the decoding routes of all
        molecules in `self.smiles`, and records in `self.parseable_rows` the file
        rows RDKit could parse.

        Each decoding action adds one edge, and there is an initial and a final
        action besides, so `PreprocessingGraph.get_decoding_route_length` is the
        bond count plus two and the bond count is read straight off the molecule
        here. Building the graph to ask it was building every
        `PreprocessingGraph` in the corpus twice -- atom featurization, canonical
        ranking, a breadth-first search and a pad to `max_n_nodes` -- for one
        integer, and then throwing it away.

        The two have to agree exactly, because the HDF5 datasets are allocated
        from this number and an under-allocation corrupts the file. Measured on
        all 3,200 molecules of the six development corpora, with and without
        `use_chirality` and with and without `use_aromatic_bonds`: 0
        mismatches. The `use_explicit_H` and `ignore_H` paths are not covered by
        that measurement -- no config in the repository sets either, both
        default to false, and the check could not build a feature vocabulary
        for them. If either is ever turned on, re-measure first: `AddHs`
        changes the bond count, which is exactly what this shortcut reads.

        Hydrogens are added before counting when they are explicit, matching
        `PreprocessingGraph.__init__`, because each one brings a bond with it.

        Returns:
        -------
            n_subgraphs (int) : Sum of number of subgraphs in decoding routes for
                                all molecules in `self.smiles`.
        """
        n_subgraphs = 0  # start the count

        # Hs are added by `PreprocessingGraph` itself under this condition, and
        # each adds a bond, so the count has to be taken on the same molecule.
        add_hs = constants.use_explicit_H and not constants.ignore_H

        self.parseable_rows = []
        source = self.molecule_list if self.is_sdf else self.smiles
        for row, entry in enumerate(source):
            # An SDF corpus arrives as molecules; `load.sdf_molecules` has
            # already dropped anything unparseable, so every row counts.
            molecule = entry if self.is_sdf else rdkit.Chem.MolFromSmiles(entry)
            if molecule is None:
                # SMILES RDKit cannot parse are skipped in `get_subgraphs` too,
                # so they must not be counted here either or `resume_idx` can
                # never reach `n_molecules` and the run stalls on empty subsets.
                continue
            self.parseable_rows.append(row)
            if add_hs:
                molecule = rdkit.Chem.AddHs(molecule)
            n_subgraphs += molecule.GetNumBonds() + 2

        self.n_molecules = len(self.parseable_rows)
        return int(n_subgraphs)

    def compute_training_set_properties(
        self, molecular_graphs: list, group_size: int
    ) -> None:
        """
        Gets molecular properties for group of molecular graphs, only for the
        training set.

        Args:
        ----
            molecular_graphs (list) : Contains `PreprocessingGraph`s.
            group_size (int)        : Size of "group" (i.e. slice of graphs).
        """
        if self.is_training_set:
            analyzer = Analyzer()
            batch_properties = analyzer.evaluate_training_set(
                preprocessing_graphs=molecular_graphs
            )

            # merge properties of current group with the accumulated running total
            if self.training_set_properties:
                self.training_set_properties = analyzer.merge_training_set_properties(
                    prev_properties=self.training_set_properties,
                    next_properties=batch_properties,
                    weight_next=group_size,
                )
            else:
                self.training_set_properties = batch_properties
        else:
            self.training_set_properties = None

    def load_datasets(self, hdf_file: h5py._hl.files.File) -> None:
        """
        Reopens the datasets of a half-written file (restart jobs only) and
        recovers where the ragged entry tables should be appended to.

        Args:
        ----
            hdf_file (h5py._hl.files.File) : HDF file containing all the datasets.
        """
        self.dataset = {}

        for name in self.dense_names:
            self.dataset[name] = hdf_file.get(name)

        for name in RAGGED_DATASETS:
            for suffix in self.dims[name]:
                key = f"{name}_{suffix}"
                self.dataset[key] = hdf_file.get(key)
            offset_key = f"{name}_offset"
            self.dataset[offset_key] = hdf_file.get(offset_key)
            # `offset[dataset_size]` is the end of the last group written, which
            # the group that wrote it also recorded; the rows past it are
            # untouched zeros.
            self.n_entries[name] = int(self.dataset[offset_key][self.dataset_size])

    def _append_ragged(
        self, name: str, columns: dict, counts: np.ndarray, init_idx: int
    ) -> None:
        """
        Appends one group's entries to a ragged dataset and records its offsets.

        Args:
        ----
            name (str)             : "edges" or "action_probs".
            columns (dict)         : Suffix -> flat array of entries, all of the
                                     same length, concatenated across the group's
                                     rows in row order.
            counts (np.ndarray)    : Entries belonging to each row of the group.
            init_idx (int)         : Row index this group begins at.
        """
        start = self.n_entries[name]
        total = int(counts.sum())

        for suffix, values in columns.items():
            key = f"{name}_{suffix}"
            dataset = self.dataset[key]
            dataset.resize((start + total, *dataset.shape[1:]))
            if total:
                dataset[start : start + total] = values

        # Offsets are absolute, so row i of the whole split is
        # `entries[offset[i]:offset[i + 1]]` with no per-group bookkeeping.
        offsets = start + np.cumsum(counts, dtype=np.int64)
        self.dataset[f"{name}_offset"][
            init_idx + 1 : init_idx + 1 + len(counts)
        ] = offsets
        self.n_entries[name] = start + total

    def save_group(
        self,
        data_subgraphs: list,
        data_action_probs: list,
        group_size: int,
        init_idx: int,
        data_condition_vectors: List[np.ndarray] = None,
    ) -> None:
        """
        Saves a group of subgraphs and their action probabilities to the HDF
        datasets, the node features dense and the rest sparse.

        The subgraphs arrive padded and dense, as `PreprocessingGraph` builds
        them, and are converted here. Only one bond direction is stored: the
        edge feature tensor is symmetric by construction -- `mol_to_graph` sets
        both `[i, j]` and `[j, i]`, `reorder_nodes` permutes both axes together
        and `truncate_graph` clears both -- so the lower triangle is recoverable,
        and the entry count is asserted even to catch an asymmetry rather than
        silently discarding half an edge.

        Args:
        ----
            data_subgraphs (list)         : Contains molecular subgraphs.
            data_action_probs (list)      : Contains action probabilities.
            group_size (int)              : Number of rows in this group.
            init_idx (int)                : Index to begin slicing.
            data_condition_vectors (list) : Condition vectors, one per subgraph.
                                            Only used when condition_dim > 0.
        """
        end_idx = init_idx + group_size

        nodes = np.array(
            [graph_tuple[0] for graph_tuple in data_subgraphs],
            dtype=DATASET_DTYPES["nodes"],
        )
        self.dataset["nodes"][init_idx:end_idx] = nodes

        # --- edges, as (node_i, node_j, bond_type) with node_i < node_j ------
        edge_entries = []
        edge_counts = np.empty(group_size, dtype=np.int64)
        for row, (_, edge_features) in enumerate(data_subgraphs):
            node_i, node_j, bond_type = np.nonzero(edge_features)
            upper = node_i < node_j
            if len(node_i) != 2 * int(upper.sum()):
                raise ValueError(
                    f"Subgraph {init_idx + row} has an edge feature tensor that "
                    f"is not symmetric: {len(node_i)} nonzero entries, of which "
                    f"{int(upper.sum())} are above the diagonal.\n"
                    "Only one direction of each bond is stored, so the other "
                    "would be lost. A self-bond would also land here."
                )
            edge_entries.append(
                np.stack(
                    (node_i[upper], node_j[upper], bond_type[upper]), axis=1
                ).astype(DATASET_DTYPES["edges_entries"])
            )
            edge_counts[row] = len(edge_entries[-1])

        self._append_ragged(
            "edges",
            {
                "entries": (
                    np.concatenate(edge_entries).astype(DATASET_DTYPES["edges_entries"])
                    if edge_entries
                    else np.empty((0, 3), dtype=DATASET_DTYPES["edges_entries"])
                )
            },
            edge_counts,
            init_idx,
        )

        # --- action probabilities, as (flat index, count) --------------------
        # One element of the vector is set per construction action, so an
        # undeduplicated row has exactly one entry; deduplication merges rows and
        # adds their counts, which is what makes a count worth storing at all.
        apd_indices, apd_counts_values = [], []
        apd_counts = np.empty(group_size, dtype=np.int64)
        limit = np.iinfo(DATASET_DTYPES["action_probs_count"]).max
        for row, action_probs in enumerate(data_action_probs):
            index = np.nonzero(action_probs)[0]
            count = action_probs[index]
            # h5py saturates rather than raising when a value exceeds the
            # dataset dtype, so a count above int16 would be written as 32767
            # and quietly distort the target distribution. Counts are bounded by
            # the number of subgraphs in a group, so this cannot trigger at the
            # default `batch_size`; it can if that is raised far enough.
            if count.size and int(count.max()) > limit:
                raise ValueError(
                    f"An action count reached {int(count.max())}, above the "
                    f"{limit} that the action_probs_count dataset can hold.\n"
                    "Counts are bounded by batch_size, currently "
                    f"{constants.batch_size}. Lower it for preprocessing, or "
                    "widen the dtype in `DATASET_DTYPES`."
                )
            apd_indices.append(index.astype(DATASET_DTYPES["action_probs_index"]))
            apd_counts_values.append(count.astype(DATASET_DTYPES["action_probs_count"]))
            apd_counts[row] = len(index)

        self._append_ragged(
            "action_probs",
            {
                "index": (
                    np.concatenate(apd_indices).astype(
                        DATASET_DTYPES["action_probs_index"]
                    )
                    if apd_indices
                    else np.empty(0, dtype=DATASET_DTYPES["action_probs_index"])
                ),
                "count": (
                    np.concatenate(apd_counts_values).astype(
                        DATASET_DTYPES["action_probs_count"]
                    )
                    if apd_counts_values
                    else np.empty(0, dtype=DATASET_DTYPES["action_probs_count"])
                ),
            },
            apd_counts,
            init_idx,
        )

        if self.condition_dim > 0 and data_condition_vectors:
            condition_array = np.array(data_condition_vectors, dtype=np.float32)
            self.dataset["condition_vector"][init_idx:end_idx] = condition_array
