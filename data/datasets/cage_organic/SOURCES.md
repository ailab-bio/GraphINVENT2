# cage_organic — provenance

6,018 [4+6] imine coordination-free organic cages, as molecular graphs.
Built 2026-12-14 by `scripts/cage-build-from-precursors.py`. **No crystal
database is involved at any step.**

## Cite this

> Turcani, L.; Greenaway, R. L.; Jelfs, K. E. "Machine Learning for Organic Cage
> Property Prediction", *Chem. Mater.* **2019**, *31* (3), 714–727.
> doi:10.1021/acs.chemmater.8b03572 — BibTeX key `turcani2019cageml`

**For the precursor library only.** The 191 precursors come from that paper's
Supporting Information (`cm8b03572_si_002.zip`), each marking its reactive sites
with `[AsH2]`. The assembly into cages is this repository's. Their 63,472-cage
database, their shape-persistence / cavity / symmetry models and their
`create_structs.py` are **not** used. See `tools/README.md`.

## How it was built

51 tritopic precursors became trialdehydes and 118 ditopic precursors became
diamines, by substituting the `[AsH2]` placeholder. Each pair was assembled on a
tetrahedron: four trialdehydes on the vertices, six diamines on the edges,
twelve imine condensations (C=O + H₂N → C=N, losing water). 4×3 = 6×2 = 12, so
the stoichiometry closes exactly and the connectivity is fully determined --
which is what makes a graph-level assembly possible without a conformer search.

51 × 118 = 6,018 pairs, 6,018 unique cages, **no failures**. Verified on the
output: exactly 12 imine bonds per cage, zero unreacted NH₂ or CHO, one
connected component, and every SMILES round-trips.

## Size, and why it matters

| | min | median | p99 | max | ≥ 172 heavy atoms |
|---|---|---|---|---|---|
| **cage_organic** | 60 | **180** | 340 | 436 | **54.5%** |
| MCD (dropped, CSD-derived) | 12 | 60 | 176 | 356 | 1.20% |
| the 23 real cages | 172 | — | — | 384 | 100% |

AGENTS.md records that the MCD prior "learns to terminate at about 59 atoms" and
calls it an open question whether that prior is worth training at all. **This
corpus sits in the cage size regime**: its median exceeds the real cages'
minimum. 3 of 6,018 exceed `max_n_nodes` 400; the 99th percentile is 340, which
is the value to set per AGENTS.md's rule.

## The caveat that must reach the manuscript

**Most hypothetical organic cages are not shape persistent.** They collapse, and
a collapsed cage has no intrinsic porosity — that is the finding of the paper
the precursors come from. Shape persistence is a property of the 3D structure
and **cannot be read off a molecular graph**, so this is a corpus of
constructible cage *graphs*, a majority of which would collapse if built.

For a generative prior over cage topology that is arguably the right training
signal. It is **not** a set of usable cages. Do not describe it as one.

The obvious next step is to filter with the paper's own shape-persistence model,
which predicts from the precursors alone at up to 93% accuracy.

## Not done

- Only the **Tri₄Di₆ [4+6] imine** topology, which the paper identifies as the
  chemistry most likely to give shape-persistent cages. The library also carries
  20 tetratopic, 1 pentatopic and 1 hexatopic precursor, and six other reaction
  chemistries, which other topologies would use.
- No 3D. When `enclosed_cavity` or docking needs geometry, `stk` is the tool and
  this corpus is its input.
