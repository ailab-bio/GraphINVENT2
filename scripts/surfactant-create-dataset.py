#!/usr/bin/env python
"""
Build data/datasets/surfactant/ from the in-house surfactant corpus.

    python scripts/surfactant-create-dataset.py \
        --input data/raw/surfactant/<the file you were given> \
        --output data/datasets/surfactant

THE INPUT FILE IS NOT IN THIS REPOSITORY and no public substitute is declared,
so this script is written against the corpus and has never been run. It states
what it expects and asserts it rather than coercing it: a column of SMILES, and
optionally a pCMC column, as CSV or TSV with a header.

WHY THIS IS NOT A COPY OF battslm-create-dataset.py. That builder enforces
charge neutrality and rejects every multi-fragment record, which is correct for
an electrolyte solvent and would throw away most of a surfactant corpus:

  * **Surfactants are usually salts.** Sodium dodecyl sulfate is
    `CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]`, CTAB is
    `CCCCCCCCCCCCCCCC[N+](C)(C)C.[Br-]`. Rejecting multi-fragment records would
    drop the anionic and cationic families outright and keep only the nonionics,
    which is three quarters of surfactant chemistry gone, silently.
  * **The surface-active species is one ion, not the pair.** The counterion is
    not part of what adsorbs at the interface and is not what a pCMC model is
    predicting from, so it is stripped here and the charge is KEPT. A sulfate
    head group stays `[O-]`; it is not neutralized to the sulfuric acid, which
    is a different molecule.
  * **So charge neutrality is NOT enforced.** `formal_charge` is derived from
    the corpus by preprocessing (`config/defaults.yaml` line 49), so a corpus of
    charged head groups yields a vocabulary containing -1 and +1 and the model
    can represent them. Enforcing neutrality here would be enforcing the battery
    program's chemistry on this one.

What it does enforce, and why each is malformation rather than scope:

  * unparseable SMILES -- nothing downstream can use them;
  * isotope labels that survive canonicalization -- the same molecule with and
    without `[13C]` canonicalizes to two strings, so every novelty comparison
    against the corpus would count them as distinct. This is the exact failure
    battslm found in 21 of its molecules;
  * more than one fragment remaining AFTER counterion stripping -- a genuine
    mixture rather than a salt, which is not one molecule;
  * duplicates, on canonical SMILES, keeping the first.

It reports and does NOT enforce the heavy-atom distribution, because
`max_n_nodes` is derived from it rather than chosen: CLAUDE.md says to take the
99th percentile heavy-atom count and record the number, which this prints.
Nothing here imposes a size bound.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import sys
from pathlib import Path

import rdkit
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

# Counterions stripped from a salt. Deliberately a SHORT, explicit list of the
# ions that actually pair with surfactant head groups, rather than RDKit's
# SaltRemover default set: the default list includes fragments that can be a
# surfactant's own head group, and this has to remove the spectator ion without
# ever removing the amphiphile. Anything paired with something not on this list
# is reported and dropped rather than guessed at.
COUNTERIONS = {
    # cations, paired with anionic surfactants
    "[Na+]", "[K+]", "[Li+]", "[NH4+]", "[Ca+2]", "[Mg+2]",
    # anions, paired with cationic surfactants
    "[Cl-]", "[Br-]", "[I-]", "[F-]",
    "OS(=O)(=O)[O-]", "[O-]S(=O)(=O)O",  # hydrogensulfate, both writings
    "CS(=O)(=O)[O-]",                     # mesylate
    "CC(=O)[O-]",                         # acetate
    "[OH-]",
    # Added 2026-12-18, when Richard's SurfPro / SurfPro2 curation rejected five
    # records for pairing an amphiphile with an ion this list did not name.
    # Neither is surface-active and both are ordinary spectator ions, so the list
    # was incomplete rather than the records being mixtures: bicarbonate pairs
    # with quaternary ammonium surfactants and tetrafluoroborate is a standard
    # non-coordinating anion. Listed explicitly rather than inferred at runtime,
    # because the whole point of this set is that an unrecognized partner is
    # REPORTED rather than guessed at -- a genuine two-amphiphile mixture must
    # keep failing.
    "O=C([O-])O", "OC(=O)[O-]",           # bicarbonate, both writings
    "F[B-](F)(F)F",                       # tetrafluoroborate
    # Methosulfate, the counterion of every commercial esterquat, and the one
    # that accounted for all twelve remaining refusals: each was a quaternary
    # ammonium ester paired with it. With this entry our independent stripping
    # reproduces Richard's SurfPro / SurfPro2 curation exactly -- 1,511 molecules
    # either way, which is the cross-check worth having and the reason to feed
    # this builder the SALT form rather than his pre-stripped column.
    "COS(=O)(=O)[O-]", "[O-]S(=O)(=O)OC",  # methyl sulfate, both writings
}


def strip_counterions(mol):
    """
    The surface-active species, or None with a reason.

    Returns (mol, note). A single-fragment input is returned unchanged. A
    multi-fragment input keeps the fragments that are not on COUNTERIONS; if
    exactly one remains it is the amphiphile, and anything else is refused so a
    mixture is never silently reduced to one of its components.
    """
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) == 1:
        return mol, "single_fragment"

    kept = [f for f in frags if Chem.MolToSmiles(f) not in COUNTERIONS]
    if len(kept) == 1:
        return kept[0], "counterion_stripped"
    if not kept:
        return None, "all_fragments_were_counterions"
    return None, f"mixture_of_{len(kept)}_non_counterion_fragments"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="the in-house corpus, CSV or TSV with a header")
    parser.add_argument("--output", type=Path,
                        default=Path("data/datasets/surfactant"))
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument(
        "--pcmc-column", default=None,
        help="optional pCMC column. Written as a second column of "
             "surfactant_pcmc.smi, which is NOT the prior's corpus: a "
             "preprocess job asserts exactly condition_dim property columns, so "
             "the labelled and unlabelled corpora are separate files, exactly "
             "as battp30k splits its dipole column from its metadata.",
    )
    args = parser.parse_args()

    if not args.input.exists():
        parser.error(
            f"{args.input} does not exist. The in-house surfactant corpus is "
            "not in this repository and no public substitute is declared; see "
            "experiments/surfactant_prior/instructions.md."
        )

    text = args.input.read_text()
    delimiter = "\t" if args.input.suffix.lower() in {".tsv", ".tab"} else ","
    rows = list(csv.DictReader(text.splitlines(), delimiter=delimiter))
    if not rows:
        parser.error(f"{args.input} has a header and no rows.")
    if args.smiles_column not in rows[0]:
        parser.error(
            f"{args.input} has no column {args.smiles_column!r}. "
            f"Columns: {', '.join(rows[0])}. Pass --smiles-column."
        )
    if args.pcmc_column and args.pcmc_column not in rows[0]:
        parser.error(
            f"{args.input} has no column {args.pcmc_column!r}. "
            f"Columns: {', '.join(rows[0])}."
        )

    kept: dict = {}
    counts = {
        "unparseable": 0, "isotope_labelled": 0, "counterion_stripped": 0,
        "mixture_rejected": 0, "duplicate": 0, "no_pcmc": 0,
    }
    for row in rows:
        smiles = (row.get(args.smiles_column) or "").strip()
        if not smiles:
            counts["unparseable"] += 1
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            counts["unparseable"] += 1
            continue

        mol, note = strip_counterions(mol)
        if mol is None:
            counts["mixture_rejected"] += 1
            continue
        if note == "counterion_stripped":
            counts["counterion_stripped"] += 1

        # Isotope labels that survive canonicalization. Rejected rather than
        # cleared: a label may be meaningful (a tracer) and silently erasing it
        # would merge two records the source kept apart.
        if any(atom.GetIsotope() for atom in mol.GetAtoms()):
            counts["isotope_labelled"] += 1
            continue

        try:
            Chem.SanitizeMol(mol)
        except (ValueError, RuntimeError):
            counts["unparseable"] += 1
            continue
        canonical = Chem.MolToSmiles(mol)
        if canonical in kept:
            counts["duplicate"] += 1
            continue

        pcmc = None
        if args.pcmc_column:
            raw = (row.get(args.pcmc_column) or "").strip()
            if raw == "":
                counts["no_pcmc"] += 1
            else:
                try:
                    pcmc = float(raw)
                except ValueError:
                    parser.error(
                        f"pCMC {raw!r} for {smiles} is not a number. The column "
                        "must be numeric pCMC; fix the source rather than "
                        "coercing it here."
                    )
        kept[canonical] = (mol.GetNumHeavyAtoms(), pcmc)

    if not kept:
        parser.error(
            f"every one of {len(rows)} rows was rejected: {counts}. "
            "Check --smiles-column."
        )

    args.output.mkdir(parents=True, exist_ok=True)
    ordered = sorted(kept.items(), key=lambda kv: (kv[1][0], kv[0]))

    corpus = args.output / "surfactant.smi"
    with open(corpus, "w") as handle:
        handle.write("smiles\n")
        for canonical, _ in ordered:
            handle.write(f"{canonical}\n")

    labelled = None
    if args.pcmc_column:
        with_pcmc = [(c, v) for c, (_, v) in ordered if v is not None]
        if with_pcmc:
            labelled = args.output / "surfactant_pcmc.smi"
            with open(labelled, "w") as handle:
                handle.write(f"smiles\t{args.pcmc_column}\n")
                for canonical, value in with_pcmc:
                    handle.write(f"{canonical}\t{value}\n")

    heavy = sorted(h for _, (h, _) in ordered)
    n = len(heavy)

    def pct(p: float) -> int:
        return heavy[min(n - 1, int(round(p * (n - 1))))]

    provenance = {
        "rdkit_version": rdkit.__version__,
        "source_file": str(args.input),
        "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "built_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "selection": {
            "rule": (
                "canonicalized, deduplicated, counterions stripped, charge "
                "NOT neutralized, single-fragment after stripping, isotope "
                "labels rejected, sorted by (heavy atoms, canonical SMILES)"
            ),
            "n_rows_in": len(rows),
            "n_molecules": n,
            "rejected": counts,
        },
        "summary": {
            "heavy_atoms_min": heavy[0],
            "heavy_atoms_median": pct(0.50),
            "heavy_atoms_p99": pct(0.99),
            "heavy_atoms_max": heavy[-1],
            "n_with_pcmc": sum(1 for _, (_, v) in ordered if v is not None),
        },
    }
    with open(args.output / "PROVENANCE.json", "w") as handle:
        json.dump(provenance, handle, indent=2, sort_keys=True)

    print(f"  corpus:     {corpus}  ({n} molecules)", flush=True)
    if labelled:
        print(f"  labelled:   {labelled}"
              f"  ({provenance['summary']['n_with_pcmc']} with pCMC)", flush=True)
    print(f"  rejected:   {counts}", flush=True)
    print(f"  provenance: {args.output / 'PROVENANCE.json'}", flush=True)
    print(flush=True)
    print(f"  heavy atoms: min {heavy[0]}, median {pct(0.50)}, "
          f"99th pct {pct(0.99)}, max {heavy[-1]}", flush=True)
    print(f"  SET max_n_nodes: {pct(0.99)}", flush=True)
    print("  CLAUDE.md derives max_n_nodes from the data as the 99th percentile "
          "heavy-atom count; that is the number above. Preprocessing cost grows "
          "superlinearly with it, so measure a subset before a full run.",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
