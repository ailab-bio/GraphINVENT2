# cage_moc — provenance

> **SUPERSEDED 2026-12-14. DO NOT WORK FROM THE RETRIEVAL ROUTE BELOW.**
> Every structure here is retrieved from CCDC Access Structures, and CCDC's
> licence terms state that the data must not be used within the architecture of
> AI systems, **including for training**, without a separate written licence.
> The task corpus is being rebuilt from the public-domain Crystallography Open
> Database instead: `scripts/cod-fetch-cages.py --metal`, then
> `scripts/cage-create-dataset.py --source moc`. See `MINING.md`.
>
> **This file is kept for two reasons**, neither of which is retrieval. The
> twelve DOIs identify the papers, and a paper's own chemistry — the ligand
> drawn in its scheme — is a fact rather than a deposition, so they remain the
> starting point for the `stk` construction route in `MINING.md`. And the
> post-mortem at the end explains why a naive CIF-to-SDF conversion produces
> nothing usable, which applies to COD structures exactly as it did to these.

The 23 metal-organic coordination cages that were to form the **task corpus** of
the cage program. **No structure files are on disk and none will be retrieved
this way.** This file records where they came from.

## Why this is not scripted

Ahmad (2024), the BSc thesis at `manuscript/cages-thesis.pdf`, accessed each
structure on the CCDC website by the **DOI of the paper it was published with**
and downloaded MOL2 by hand, then stripped solvents, salts and counter-ions in
PyMOL. We have no CSD license, so there is no bulk route, and scraping CCDC
Access Structures is against its terms. Twenty-three structures across twelve
papers is a reasonable interactive task and that is how it should be done:
individual structures deposited with a publication are free to download one at
a time from `https://www.ccdc.cam.ac.uk/structures/`, searched by DOI.

The thesis says it removed solvent and counter-ions manually. That step has to
be repeated, and it is the step most likely to differ between operators, so
whoever does it should record what was removed per structure beside the files.

## The twelve source papers (Ahmad 2024, Table 1)

| Thesis ID | DOI |
|---|---|
| TetraCage_nr1 | 10.1002/anie.200803066 |
| TetraCage_nr2 | 10.1039/C0SC00495B |
| TetraCage_nr3, nr4 | 10.1021/ja2092272 |
| TetraCage_nr5 | 10.1021/ja5077102 |
| TetraCage_nr6 | 10.1021/ja410117q |
| TetraCage_nr7 | 10.1021/jacs.1c04799 |
| TetraCage_nr8 | 10.1021/jacs.7b02950 |
| TetraCage_nr9 to nr14 | 10.1021/jacs.7b05202 |
| TetraCage_nr15 to nr17 | 10.1039/C8SC05085F |
| TetraCage_nr18 to nr20 | 10.1021/jacs.9b02604 |
| TetraCage_nr21 | 10.1039/C9SC05728E |
| TetraCage_nr22 | 10.1002/anie.202001059 |
| TetraCage_nr23 | 10.1021/jacs.0c09991 |

Metal centers across the set: Fe, Co, Ni, Zn (Ahmad 2024, Listing 1).

## Heavy-atom counts, as the thesis printed them

Transcribed verbatim from Table 2, errors included, because they are what the
`max_n_nodes: 400` decision in `CLAUDE.md` was taken against and a corrected
table would hide that the source is inconsistent.

| ID | Heavy atoms | | ID | Heavy atoms |
|---|---|---|---|---|
| nr1 | 220 | | nr13 | 256 |
| nr2 | 172 | | nr14 | 256 |
| nr3 | 176 | | nr15 | 200 |
| nr4 | 180 | | nr116 (typo for nr16) | 172 |
| nr5 | 220 | | nr17 | 216 |
| nr6 | 220 | | nr18 | 216 |
| nr7 | 220 | | nr20 | 216 |
| nr8 | 228 | | nr21 | 364 |
| nr9 & nr15 | "Invalid SMILES" | | nr22 | 282 |
| nr10 | 281 | | nr23 | 384 |
| nr11 | 232 | | **nr19** | **absent from the table** |
| nr12 | 232 | | | |

Three defects in that table: `nr9&15` is marked invalid while `nr15` also
carries a count of 200; `nr16` is printed `nr116`; `nr19` is missing. So 21
counts are given for 23 cages and the number that failed to parse is not
recoverable from the source. Re-measure once the structures exist rather than
reusing these.

## Why the thesis's own pipeline produced nothing usable

Recorded here because it determines what the rebuild must do differently. Its
conversion was:

    obabel -icif input.cif -osdf -O output.sdf

then `Chem.SDMolSupplier` and `Chem.MolToSmiles`. **No step in that chain infers
metal-ligand coordination.** Open Babel does not add dative bonds from
geometry, so each cage came out as four isolated metal atoms plus six
disconnected ligands, while GraphINVENT decodes one connected graph by
breadth-first search. That is consistent with the thesis's own reported
`avg_n_edges` of 2.477 with no population at coordination number 6 and only two
populated bond types, and it explains why its ligand-only training job worked
while the whole-cage job did not. It also explains the thesis's remark that it
"could not extract the organic ligands with the metal ions present" and
substituted hydrogens: in a graph with no metal-ligand bonds there is nothing
connecting them to extract.

`scripts/cage-create-dataset.py --source moc` is written against this: it reads
structures with sanitization off so the metals survive, infers donor to metal
bonds from interatomic distances, adds them as `BondType.DATIVE`, rejects any
metal whose coordination number its element does not support, and asserts the
result is a single connected component. That last assertion is the one that
would have caught this immediately.

## Still missing before this corpus can be preprocessed

- The 23 structure files themselves, solvent-stripped, as CIF or MOL2 in this
  directory. Everything below them is in place.
- `use_dative_bonds` is implemented: it adds `BondType.DATIVE` to
  `bondtype_to_int`, and both it and `use_aromatic_bonds` are read from the
  checkpoint rather than the config, since each changes `n_edge_features` and
  so every stored tensor's width.
- `scripts/cage-create-dataset.py` has run end to end on MCD, converting 7,395
  of 7,939 structures. The `--source moc` branch has never run, for want of
  inputs.
