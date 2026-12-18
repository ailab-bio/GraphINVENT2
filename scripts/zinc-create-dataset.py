#!/usr/bin/env python3
"""
Build a GraphINVENT dataset from a raw small-molecule release that
download_data.py fetches: ZINC-250k, or any plain .smi such as Batt-SLM.

    python scripts/zinc-create-dataset.py --output data/datasets/zinc250k

This exists because the raw release is not a SMILES file. It is a CSV with the
header `smiles,logP,qed,SAS` whose SMILES field is double-quoted and contains a
trailing newline inside the quotes, so each record spans two physical lines. The
preprocessing job reads whitespace-delimited SMILES, so pointing it at the CSV
makes it read a leading `"` as part of the first molecule and fail on line 1.
Parsing it with the csv module once, here, is the fix; preprocessing keeps its
one input format.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import sys
from pathlib import Path

SOURCE = "data/raw/zinc/250k_rndm_zinc_drugs_clean_3.csv"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path(SOURCE))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--n-molecules",
        type=int,
        default=0,
        help="keep only the first N after curation; 0 keeps all",
    )
    ap.add_argument("--max-heavy-atoms", type=int, default=54)
    args = ap.parse_args()

    if not args.source.exists():
        print(
            f"{args.source} is missing. Run: python scripts/download_data.py "
            "--source zinc",
            file=sys.stderr,
        )
        return 1

    import rdkit
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")

    # A .smi is one SMILES per line; the ZINC release is a CSV whose SMILES
    # field is quoted and spans two physical lines, so it needs a real parser.
    if args.source.suffix == ".smi":
        rows = [
            {"smiles": line.split()[0]}
            for i, line in enumerate(args.source.read_text().splitlines())
            if line.strip() and not (i == 0 and line.split()[0].upper() == "SMILES")
        ]
    else:
        with args.source.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows or "smiles" not in rows[0]:
            print(
                f"No 'smiles' column in {args.source}; header was "
                f"{list(rows[0]) if rows else 'empty'}",
                file=sys.stderr,
            )
            return 1
    print(f"* {len(rows)} records in {args.source}", flush=True)

    kept: dict = {}
    n_duplicate = 0
    n_unparseable = n_multifragment = n_too_large = n_radical = 0
    for row in rows:
        smiles = (row.get("smiles") or "").strip()
        if not smiles:
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            n_unparseable += 1
            continue
        # The decoding route cannot order a disconnected graph, so salts and
        # mixtures are dropped rather than silently traversed.
        if len(Chem.GetMolFrags(mol)) > 1:
            n_multifragment += 1
            continue
        # THE SAME RADICAL CHECK tpddb-create-dataset.py applies, added here
        # 2026-12-18 for consistency across builders rather than because ZINC
        # needs it: measured, this corpus carries ZERO radicals and zero isotope
        # labels, so the check changes nothing today. It is the reasoning that
        # has to be the same everywhere, and the reasoning is tpddb's: an open
        # shell is not a molecule, `graph_to_mol` refuses to emit one, so
        # training on one asks the model to learn a distribution it is then
        # forbidden to sample from. ZINC250k is re-pulled from a URL and is what
        # ALL THREE priors train on, so the check belongs where a future pull
        # would be caught rather than where today's measurement is recorded.
        if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
            n_radical += 1
            continue
        if mol.GetNumHeavyAtoms() > args.max_heavy_atoms:
            n_too_large += 1
            continue
        canonical = Chem.MolToSmiles(mol)
        # Counted rather than silently collapsed: `kept` is keyed by canonical
        # SMILES, so a duplicate disappeared with nothing in the log to say so,
        # and this corpus is what all three priors train on. ZINC250k happens to
        # carry none -- 249,455 records in and 249,455 out on 2026-12-17 -- but
        # that was only inferable from the two numbers matching.
        if canonical in kept:
            n_duplicate += 1
            continue
        kept[canonical] = mol.GetNumHeavyAtoms()

    print(
        f"  {len(kept)} usable, {n_unparseable} unparseable, "
        f"{n_multifragment} multi-fragment, {n_too_large} over the size cap, "
        f"{n_radical} radical, {n_duplicate} duplicate",
        flush=True,
    )
    if not kept:
        print("No usable molecules.", file=sys.stderr)
        return 1

    # Deterministic order, so the same N come out on every run.
    selected = sorted(kept.items(), key=lambda kv: (kv[1], kv[0]))
    if args.n_molecules:
        selected = selected[: args.n_molecules]

    args.output.mkdir(parents=True, exist_ok=True)
    name = args.output.name
    smi_path = args.output / f"{name}.smi"
    smi_path.write_text("\n".join(smi for smi, _ in selected) + "\n")
    print(f"* Wrote {len(selected)} molecules to {smi_path}", flush=True)

    sizes = [n for _, n in selected]
    (args.output / "PROVENANCE.json").write_text(
        json.dumps(
            {
                # The canonical SMILES this corpus is keyed and deduplicated on is
                # RDKit's, and RDKit's choice between `/` and `\\` for a
                # double-bond geometry changed between releases: rebuilding
                # ZINC250k under 2026.03.6 reproduced all 249,455 molecules with
                # 80 of them spelled the other way, identical by InChI. The
                # corpus is therefore chemically reproducible and not
                # byte-reproducible, and without this field a mismatch cannot be
                # told from a real change. Recorded 2026-12-18.
                "rdkit_version": rdkit.__version__,
                "source_file": str(args.source),
                "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
                "built_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "selection": {
                    "rule": "canonicalized, deduplicated, single-fragment, "
                    "sorted by (heavy atoms, canonical SMILES)",
                    "n_molecules": len(selected),
                    "max_heavy_atoms": args.max_heavy_atoms,
                    "n_candidates_after_curation": len(kept),
                },
                "summary": {
                    "heavy_atoms_min": min(sizes),
                    "heavy_atoms_max": max(sizes),
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(f"  provenance: {args.output / 'PROVENANCE.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
