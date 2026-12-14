# Candidate sources for expanding the cage corpora

Compiled 2026-12-14. Covers both cage corpora: `cage_mcd` (the metal-free prior,
5,018 unique molecules) and `cage_moc` (the metal-organic task corpus, 23
structures, **none on disk** — see `SOURCES.md` for those twelve papers).

**Every DOI below needs resolving before use.** Those marked *(thesis)* are
transcribed from the bibliography of `manuscript/cages-thesis.pdf`; those marked
*(search)* come from web search and were not opened. Neither route is the same
as having read the paper. Nothing here has been downloaded or verified against
the CCDC.

---

## 1. The two that change the picture

| DOI | What | Why it matters |
|---|---|---|
| **10.1039/d6dd00394j** *(search)* | Lai, Yang, Ding & Liu, *Digital Discovery* 2026, 5, 5653–5660. GNN-assisted expansion of the Macrocycle and Cage Database. Open access | **Takes MCD from 7,939 to 26,860 entries.** That is a 3.4× expansion of the corpus the cage prior trains on, from the same source, by the authors of the database |
| **10.1021/acs.jcim.1c00375** *(thesis, ref 54)* | Bennett, Szczypiński, Turcani, Briggs, Greenaway & Jelfs, *J. Chem. Inf. Model.* 2021, 61, 4342. Materials Precursor Score | A synthetic-accessibility model **built for porous cage precursors**. This is the right tool for the `ligand_synthesizability` triage stage, which is currently blocked |

**On the MCD expansion.** CLAUDE.md records the cage prior's central problem:
only 60 of 5,018 MCD molecules (1.20%) reach the cage corpus's 172-atom minimum,
so the prior learns to terminate near 59 atoms, and whether it is worth training
at all is an open question. A 3.4× larger MCD does not by itself fix the size
regime — the search snippet says the expansion excludes metal-containing cages,
so it grows the *organic* prior — but it is the cheapest available change to that
corpus and it would move the 60. **Measure the heavy-atom distribution of the
expanded set before assuming it helps**; that is the same measurement
`cage_prior` already owes.

**On the Materials Precursor Score.** The cage triage stack's
`ligand_synthesizability` stage raises `MissingStage` today. Whole-molecule SA
score is wrong for a cage (size reads as difficulty) which is why the gate was
moved to the ligand, and MPS is a published model for exactly the precursor
class. Worth reading before implementing anything bespoke.

## 2. The MOC structural set

| DOI | What |
|---|---|
| **10.1039/d2sc03171j** *(in code)* | *Chem. Sci.* 2022, 13, 13507. Topological data analysis to identify porous cage subsets in the CSD. Reports **1,839 metal-organic cages** and 7,736 organic cages as of March 2022 |

Already named by `scripts/cage-create-dataset.py --source moc` as the candidate
task corpus. It is a CSD subset distributed as refcodes; CCDC Access Structures
permits individual retrieval but not bulk, which is why that script takes
`--input-dir` rather than downloading. **1,839 against the current 23 is the
single largest available jump for the task corpus**, and the bottleneck is
retrieval, not code.

## 3. Angela Grommet (Chalmers) and Jonathan Nitschke (Cambridge)

Grommet's PhD was supervised by **Jonathan R. Nitschke** at Cambridge — thesis
*Coordination Cages for the Separation and Transportation of Molecular Cargo*,
2018. Nitschke is the central figure in Fe₄L₆ subcomponent self-assembly, which
is the architecture of all 23 cages in `SOURCES.md`. **Grommet is at Chalmers**,
so the fastest route to a well-posed objective is probably a conversation rather
than a literature search.

| DOI | What | Use |
|---|---|---|
| **10.1038/s41570-020-00246-1** *(thesis, ref 55)* | Zhang, Ronson, Zou & Nitschke, *Nat. Rev. Chem.* 2021, 5, 168. Metal–organic cages for molecular separations | **The objective review.** Separation and selectivity framed as the cage design problem |
| **10.1021/acs.chemrev.0c00672** *(thesis, ref 61)* | Percástegui, Ronson & Nitschke, *Chem. Rev.* 2020, 120, 13480. Water-soluble coordination cages | Large primary-literature citation net; water solubility is a design constraint worth encoding |
| **10.1038/s41565-020-0652-2** *(thesis, ref 62)* | **Grommet**, Feller & Klajn, *Nat. Nanotechnol.* 2020, 15, 256. Chemical reactivity under nanoconfinement | Why encapsulation matters; frames catalysis-in-cavity objectives |
| **10.1021/jacs.3c08666** *(search)* | Hema *et al.* incl. **Grommet**, *JACS* 2023, 145, 24755. Guest encapsulation alters the thermodynamic landscape of a coordination host | Guest binding thermodynamics — candidate surrogate labels |
| **10.1002/anie.201505774** *(search)* | **Grommet**, Bolliger, Browne & Nitschke, *Angew. Chem. Int. Ed.* 2015. A triphasic sorting system: coordination cages in ionic liquids | Three cages each binding a preferred guest from a mixture — **a selectivity objective in experimental form** |
| **10.1038/s41557-020-0419-2** *(search)* | Ma, Haynes, **Grommet** *et al.*, *Nat. Chem.* 2020. Coordination cages as permanently porous ionic liquids | Guest uptake with affinity increasing with guest size |

Nitschke's group publication list is at `nitschkegroup-cambridge.com/publications`
and is the densest single index of primary Fe₄L₆ papers with deposited
structures. **Mine that list rather than searching journal by journal.** One
measured anchor from it worth knowing: Bolliger & Nitschke report host–guest
association constants spanning 1.6×10³ to 1.3×10⁸ M⁻¹ for water-soluble Fe₄L₆
cages, so binding-constant data exists in the literature at a range a surrogate
could in principle be fitted to. How much of it is collected anywhere machine-
readable is unknown and is the thing to establish before promising an oracle.

## 4. Reviews with large citation nets, for breadth-first mining

All *(thesis)*. Reviews are listed because each cites tens to hundreds of primary
papers with deposited structures; they are mining entry points, not sources.

| DOI | What |
|---|---|
| 10.1039/D1CS01143J | McConnell, *Chem. Soc. Rev.* 2022, 51, 2957. Metallosupramolecular cages: design principles to applications |
| 10.1039/D1SC01226F | Pullen, Tessarolo & Clever, *Chem. Sci.* 2021, 12, 7269. Increasing structural and functional complexity in self-assembled cages |
| 10.1016/J.CCR.2022.214612 | Tateishi, Fujita & Furukawa, *Coord. Chem. Rev.* 2022, 467, 214612. Coordination/metal–organic cages inside out |
| 10.1021/CR200077M | Chakrabarty, Mukherjee & Stang, *Chem. Rev.* 2011, 111, 6810. Supramolecular coordination assemblies |
| 10.1016/j.ccr.2014.03.037 | Schmidt, Casini & Kühn, *Coord. Chem. Rev.* 2014, 275, 19. Self-assembled M₂L₄ cages |
| 10.1021/AR010142D | Seidel & Stang, *Acc. Chem. Res.* 2002, 35, 972. High-symmetry coordination cages |
| 10.1021/AR5003076 | Chen, Wu, Jiang & Hong, *Acc. Chem. Res.* 2015, 48, 201. Discrete metallocages to cage-based frameworks |
| 10.1002/CPLU.202000408 | Pilgrim & Champness, *ChemPlusChem* 2020, 85, 1842. MOFs and metal-organic cages |
| 10.1016/J.CCR.2020.213656 | Xue *et al.*, *Coord. Chem. Rev.* 2021, 430, 213656. Catalysis within coordination cages |
| 10.1021/ACS.CHEMREV.2C00759 | Ham, Nielsen, Pullen & Reek, *Chem. Rev.* 2023, 123, 5225. Cages for artificial photosynthesis and photocatalysis |
| 10.1002/CHEM.201802817 | Tan *et al.*, *Chem. Eur. J.* 2019, 25, 662. Cages for asymmetric catalysis |
| 10.1038/S41557-023-01387-8 | Benchimol, Tessarolo & Clever, *Nat. Chem.* 2024, 16, 13. Photoswitchable coordination cages |
| 10.1039/D3SC02586A | Piskorz, Martí-Centelles, Spicer, Duarte & Lusby, *Chem. Sci.* 2023, 14, 11300. Picking the lock of coordination cage catalysis — **computational**, Duarte group |

## 5. Primary papers on M₄L₆, from the thesis

| DOI | What |
|---|---|
| 10.1021/JA984046S | Beissel, Powers, Parac & **Raymond**, *JACS* 1999, 121, 4200. Dynamic isomerization of a supramolecular tetrahedral M₄L₆ cluster |
| 10.1039/B008684N | **Fujita** *et al.*, *Chem. Commun.* 2001, 509. Molecular paneling via coordination |
| 10.1021/JA001411I | Umemoto, Yamaguchi & **Fujita**, *JACS* 2000, 122, 7150. Guest-controlled assembly from eight metals and four ligands |
| 10.1021/IC402428M | Liu, Ju, Yuan & Hong, *Inorg. Chem.* 2013, 52, 13815. In situ coordination zirconocene tetrahedron |

Raymond and Fujita are the two groups besides Nitschke with deep M₄L₆ and
M₆L₄ structural output. Their publication lists are the obvious next mining
targets after Nitschke's.

---

## What to do with this

1. **Resolve every DOI.** None has been opened.
2. **Start with 10.1039/d6dd00394j and 10.1039/d2sc03171j.** They are datasets,
   not papers, and between them they offer 26,860 organic and 1,839
   metal-organic structures against the current 5,018 and 23.
3. **Measure before committing.** The expanded MCD's heavy-atom distribution
   against the cage corpus's 172-atom minimum decides whether the prior's size
   problem is fixed or merely restated.
4. **Ask Grommet.** She is at Chalmers, she did her PhD with Nitschke on exactly
   the separation and transport chemistry that would make a good objective, and
   no amount of DOI mining substitutes for someone saying which target is worth
   optimizing toward.

---

# Which objective has data behind it

Added 2026-12-14, after searching for a cage objective that a surrogate could
actually be fitted to. **The answer is not the one the cage program is currently
shaped for**, and the reason is a data asymmetry worth stating plainly.

## The asymmetry

Essentially all coordination-cage binding data is **many guests against one
host**. Nobody has measured many *cages* against a fixed guest, because making a
new cage is a synthesis campaign while screening a guest library against an
existing cage is an afternoon of NMR or a fluorescence displacement assay.

That is the inverse of what a cage-generating model needs. `cage_goal_directed`
as currently conceived generates **cages** and would need affinity labels across
many cages — which do not exist, in any compilation, anywhere found here.

## What does have data: guest design for a fixed cage

The best-characterized system is **Michael Ward's octanuclear
[Co₈L₁₂]¹⁶⁺ cubic cage** (cavity ≈ 407 Å³), screened against guest libraries over
a decade of papers.

| Finding | Source |
|---|---|
| Binding affinity predicted for **54 guests with experimental data**, using GOLD docking; the scoring function was later **retrained** on new flexible-guest data | *(search)* reported in the computational-MOC review below |
| **Relative guest/cavity volume correlates with affinity at R² = 0.97**; guest volume alone at R² = 0.86, for the Co₈ cage | *(search)* same review |
| 19 aliphatic ketones in water by fluorescence displacement assay | 10.1021/ja504269m *(search)* — Turega, Cullen, Whitehead, Hunter & Ward, *JACS* 2014, 136, 8475 |
| Three isomeric dicyanobenzenes; entropy-driven, desolvation-dominated | 10.1039/d2dt02623f *(search)* — Mozaceanu *et al.*, *Dalton Trans.* 2022, 51, 15263 |

Supporting infrastructure that exists:

| DOI / source | What |
|---|---|
| **suprabank.org** *(search)* | Curated supramolecular interaction repository. ~449 datasets, **5,048 interactions, 2,145 compounds**. Host and guest SMILES, binding constants, solvent, temperature, pH, citation. **Free-form strings with heterogeneous notation** — needs normalizing |
| **arXiv:2606.13477** *(search)* | SupraBench. Cleans SupraBank to **4,635 records over 2,008 components**. Its cleaning is the work you would otherwise repeat |
| **10.1039/D2CC00532H** *(search)* | *Chem. Commun.* 2022. Unlocking the computational design of metal–organic cages — the review the two numbers above come from |
| **PMC9127791** *(search)* | Computational modeling of supramolecular metallo-organic cages: challenges and opportunities |
| Zenodo 7575539 / 7575579 *(search)* | Curated cyclodextrin–guest association constants for ML, with curation scripts |
| **10.1021/jacs.7b11334** *(search)* | Catalysis in a cationic coordination cage — cavity-bound guest plus surface-bound anions |

Precedent for exactly this generative task: an electron-density GPT proposed
guests for CB[6] and for a [Pd₂L₄]⁴⁺ cage and **had them validated by measured
association constants** — 9 known plus 7 new guests for CB[6], 4 new for the
Pd₂L₄ cage *(search, PMC10965440)*. It was trained on QM9, which its authors say
limits it to small guests.

## What this implies

**Generating guests for a fixed cage removes every blocker the cage program
has.** Guests are small drug-like molecules, so there is no 400-atom graph, no
`max_n_nodes` of 400, no metals, no dative bonds and no `use_dative_bonds`. The
3D-embedding problem of TODO 92 does not arise for the generated molecule. And
**`VinaOracle` works unchanged**: it takes a fixed receptor PDBQT and docks the
generated molecule as the ligand, which is precisely cage-as-receptor,
guest-as-ligand. The inversion recorded in TODO 112 only applies to generating
cages.

It is a **different scientific claim** — "design a guest for this host" rather
than "design a host" — and that is the maintainer's call, not a technical one.

**Two warnings if it is taken.**

1. **R² = 0.97 from volume ratio alone is a red flag, not a gift.** If a single
   geometric descriptor explains almost all the variance in the training set,
   an RL agent will find that descriptor and optimize it directly, producing
   molecules of exactly the right volume and nothing else. Volume ratio is
   therefore the **predictable hack** and belongs in `property_window` as the
   named detector, in the same role the logP ceiling plays for surfactants.
   It is also the cheap baseline any surrogate must beat to justify itself.
2. **54 guests is a small fit.** It is the same regime as the PROTAC panel's
   weaker targets — BCL2L1 is 53 distinct compounds — where CLAUDE.md already
   warns that a per-target error estimate is barely supportable. Expect to pool
   across cages and guests rather than fit one cage, and expect to read the
   within-system column rather than a pooled R².

## If the program must keep generating cages

Then the objective cannot be a fitted affinity surrogate, because the labels do
not exist. The honest options are computed rather than learned:

- **Cavity volume**, which is already specified as `enclosed_cavity` and needs
  only the 3D embedding of TODO 92;
- **Assembly validity**, already implemented as the `assembles` stage;
- **Ligand synthesizability** via the Materials Precursor Score
  (10.1021/acs.jcim.1c00375), which fills the blocked stage.

That is a real experiment — "generate assemblable cages with a target cavity" —
but it is a geometry objective and should be described as one, not as affinity.

---

# The CCDC licensing problem, and what it invalidates

Added 2026-12-14. **Read this before acting on anything above.** Not legal
advice; the agreement Chalmers signed governs, and a licence query to CCDC
settles it.

## What CCDC's terms say

CCDC's current published licence terms state that the data **must not be used
within the architecture of AI systems, including for training, fine-tuning,
embeddings, retrieval, inference, prompting or AI-enabled services**, and that
any such use requires a separate licence agreed in writing by CCDC. The same
terms bar redistribution and building products that reproduce or substitute for
the data. Source: `ccdc.cam.ac.uk/licence-agreement/` and
`CCDC-Licence-Terms-version-controlled.pdf` *(search, 2026-12-14)*.

Training a generative model on CSD-derived structures is squarely the described
use.

## What that invalidates

**Everything the cage program's data supply currently rests on**, not only the
two datasets recommended above:

| Asset | State | CSD-derived? |
|---|---|---|
| **`data/datasets/cage_mcd/`** | **on disk, 39 MB, is the cage prior's corpus** | **Yes** |
| 10.1039/d6dd00394j, the 26,860-entry expansion | recommended above | Yes — built by applying a GNN across the CSD |
| 10.1039/d2sc03171j, the 1,839 MOC set | named in `cage-create-dataset.py` | Yes — a CSD subset distributed as refcodes |
| The 23 MOC structures of `SOURCES.md` | not downloaded | Yes — retrieved from CCDC Access Structures by DOI |

**`cage_mcd` is the one that matters, because it already exists and is already
specified as what `cage_prior` trains on.** Its authors state they built it from
the CSD, and the proof is on disk: `cage_mcd.tsv`'s `name` column holds CSD
refcodes — `AAGGAG10`, `ABAWUZ`. `tools/README.md` already recorded "a derived
collection of CSD depositions" and "**Resolve this before anything from the cage
prior is published**"; the 2026 terms make that sharper, because the issue is
now training rather than publication.

## Why "get the CIFs from the papers instead" mostly does not work

The intuition is right — a publisher's CC-BY licence is not CCDC's licence —
but the yield is low, for a structural reason:

1. **Crystallography papers usually deposit at CCDC and do not reproduce the
   CIF.** The standard sentence is "CCDC 1234567 contains the supplementary
   crystallographic data... available free of charge from CCDC". Where that is
   the case, the only copy is the CCDC one and its terms apply however you
   arrived at it.
2. **Only where the ESI itself hosts the `.cif`** does the article licence
   plausibly govern. That has to be checked per paper, by opening the ESI.
3. Of the twelve papers in `SOURCES.md`, the **Chemical Science** ones are the
   best candidates — the journal has been fully open access CC-BY since 2015:
   10.1039/C8SC05085F, 10.1039/C9SC05728E, and 10.1039/C0SC00495B (2011,
   check its terms separately). The JACS and Angewandte entries are paywalled
   and would need per-paper permission.

So the realistic harvest from the paper route is **two or three structures of
twenty-three**, each needing a manual ESI check. That is not a corpus.

## The route that has no CCDC dependency at all: build the cages

**Do not mine structures — construct them.** A cage's ligand is drawn in every
paper's scheme, and a chemical structure read off a scheme and written as SMILES
is a fact, not a CCDC deposition. From ligand SMILES plus a metal and a topology,
`stk` assembles a 3D cage and writes it out.

| | |
|---|---|
| Tool | `stk`, `github.com/lukasturcani/stk` |
| Citation | Turcani *et al.*, *J. Chem. Phys.* 2021, 154, 214102, 10.1063/5.0049708; and *J. Comput. Chem.* 2018 |
| How | Build the octahedral metal complex first, then place it as a building block on a cage topology graph. The docs note this is much simpler than constructing both at once, which is exactly the M4L6 case |
| Optimization | `MCHammer` is built in and cheap; the docs are explicit that it is a precursor-level optimization and that "further optimisation would be required" |

**What this buys, beyond licensing.** The corpus stops being 23 structures. Ligand
SMILES can be enumerated — substituted, extended, recombined — so an M4L6 corpus
of thousands of *hypothetical but constructible* cages is reachable, which is the
scale the prior actually needs and which no crystal database will ever supply.
It also removes the 3D-embedding blocker of TODO 92 for the training corpus,
because stk produces coordinates by construction.

**What it costs, stated honestly.** These are **built** structures, not measured
ones. A model trained on them learns stk's idealized geometry and the topology
templates it was given, not crystallographic reality, and the paper must say so.
The corpus becomes a statement about what is *constructible* under a chosen
topology rather than about what has been *made*. For a generative prior that is
arguably the right target — but it is a different claim from "trained on
experimental structures" and must not be written as the latter.

## Recommended order

1. **Settle the licence question for `cage_mcd` before any cage training run.**
   It is on disk and specified as the prior corpus. Ask CCDC, or Chalmers'
   library, whether the signed agreement permits generative training on
   CSD-derived structures. The answer also decides the two datasets above.
2. **If the answer is no**, treat the MCD-based prior as unusable rather than
   quietly shipping it, and pivot the corpus to stk-built structures.
3. **Either way, the guest-design objective of the previous section is
   unaffected**, because it needs one cage as a fixed receptor and a guest
   corpus of ordinary small molecules — neither of which is CSD-derived.

---

# Is there anything in the Materials Project? No — but COD is the answer

Added 2026-12-14.

## Materials Project: wrong shape of database

| | |
|---|---|
| Core | ~154,000 **inorganic crystalline** compounds — bulk solids |
| MPcule | ~172,000 molecules by DFT, from the lithium-ion battery electrolyte work: small electrolyte species |
| License | CC-BY 4.0 |
| Coordination cages | **None found, and none expected** |

A discrete M₄L₆ assembly of 200–400 heavy atoms is neither a bulk inorganic
crystal nor a small electrolyte molecule, so it falls between MP's two
collections. The CC-BY licence is attractive and the content is not.

## COD, the Crystallography Open Database: CC0, and it has the chemistry

| | |
|---|---|
| License | **Public domain / CC0.** "All data on this site have been placed in the public domain by the contributors." Users should still acknowledge the original authors |
| Size | **535,080 entries** |
| Scope | organic, **inorganic, metal-organic** compounds and minerals, excluding biopolymers |
| API | REST, `cod.crystallography.net/cod/result.php?format=json&...` — works, see below |

**CC0 removes the problem entirely.** No AI-training restriction, no
redistribution restriction, no separate written licence.

Measured against the live API on 2026-12-14, as a feasibility probe rather than
a corpus:

| Query | Hits |
|---|---|
| `el1=Fe&el2=N&el3=C` | **19,212** |
| `el1=Ga&el2=N&el3=C` | 1,811, of which **227** have a cell above 8,000 Å³ |
| `text=capsule` | 567 |
| `text=tetrahedron` | 252 |

**A correction to this table, 2026-12-14.** It first read "`volmin=8000` →
19,212", which was wrong: **COD silently ignores a volume bound in the query
string.** The same query returned rows with cell volumes from 24 to 459,764 Å³,
so 19,212 was the unfiltered element match. `vmin` is recognized and returns
nothing; `vol_min` and `volmin`+`volmax` error. No working server-side volume
filter was found, so `scripts/cod-fetch-cages.py` applies the bound to the rows
that come back — every row carries `vol`. Proven on Ga: 1,811 candidates become
227 and the smallest surviving cell is 8,012 Å³.

**Read these as loose upper bounds even so.** A large cell with a metal, N and C
selects MOFs, coordination polymers and large organometallics far more often
than discrete cages. If Ga's 12.5% survival rate holds across the ten metals,
the candidate pool is on the order of 15,000 — all of which still has to pass
the actual cage test. The API rate-limits, and with no server-side filter each
metal query returns the whole element match: one Fe/N/C response was **39 MB**.
Space the queries, do not crawl, and run the sweep once.

**The filter already exists.** `scripts/cage-create-dataset.py --source moc`
reads structures with sanitization off so metals survive, infers donor-to-metal
bonds from interatomic distances, rejects any metal at a coordination number its
element does not support, and asserts a single connected component. That is
precisely the discrete-cage test, and it is agnostic to where the CIF came from.
**Pointing it at COD CIFs instead of CCDC ones is a `--input-dir` change, not new
code.**

COD is smaller than the CSD and its metal-organic coverage is thinner, because
many groups deposit only at CCDC. Expect materially fewer cages than the 1,839
of the CSD subset. The trade is coverage for a licence that permits the work.

## A third option for the organic prior: the Jelfs Cage Database

**~63,472 computationally generated porous organic cages**, Tri₄Di₆ topology,
built from a precursor library of about 7,190 ditopic amines and 98 triamines
*(search)*. Used to train models predicting cage collapse and cavity size **from
precursor molecular graphs alone**, bypassing structure determination.

Relevant because it has **no crystal-database provenance at all** — it is
constructed, like the `stk` route above — and it is roughly **12× the size of
MCD's 5,018 unique molecules**. It is organic and metal-free, so it carries
MCD's limitation exactly: it can teach macrocyclic topology and cavity, not
coordination. As a licence-clean drop-in replacement for the MCD prior it is the
strongest candidate found. Its repository URL and licence were **not** confirmed
here; check the papers' data-availability statements.

## Where this leaves the three routes

| Route | Licence | Metals? | Scale |
|---|---|---|---|
| COD mining, via the existing `--source moc` filter | **CC0** | yes | unknown; 19,212 loose upper bound to filter |
| `stk` construction from paper ligand schemes | none needed | yes | unbounded, but built not measured |
| Jelfs CDB for the prior | check, but not CSD | **no** | ~63,472 |
| ~~MCD / GNN4Cage / CSD MOC subset~~ | **CCDC: training prohibited** | — | — |
