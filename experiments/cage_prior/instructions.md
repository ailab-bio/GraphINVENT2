# cage_prior

**The claim.** A model trained on constructed organic cages generates valid,
novel molecules that are cage-shaped **at cage size**, and is a usable starting
point for `cage_transfer`.

**This is the one program where the result may be that the approach does not
work.** That is a reportable result, not a failure.

## Job order

1. `python scripts/cage-build-from-precursors.py --output data/datasets/cage_organic/cage_organic.smi`
   — already run; 6,018 cages are on disk.
2. `preprocess_cages`
3. `prior_cages`
4. `generate_prior`, `generate_prior_seed2`, `generate_prior_seed3` — **these
   produce the reported numbers.**

## What the corpus is, and the caveat that must reach the manuscript

6,018 [4+6] imine cages, assembled here from the 191-precursor library of
Turcani, Greenaway & Jelfs (*Chem. Mater.* 2019, doi:10.1021/acs.chemmater.8b03572;
BibTeX `turcani2019cageml`). **Cite that paper for the precursor library.**

**These are constructed cages, not measured ones, and most of them would
collapse if someone made them.** That is the finding of the paper the precursors
come from: a hypothetical cage is *shape persistent* only if its cavity survives
— if the molecule is too floppy, the walls fold inward, the cavity disappears,
and what remains is a tangled macrocycle with no interior. A collapsed cage is
still a perfectly good molecule and still has the cage's bond connectivity; it
simply has no hole in it. **Shape persistence is a property of the 3D structure
and cannot be read off a molecular graph**, so nothing in this corpus
distinguishes the two.

For a prior over *topology* that is defensible: what we want this model to learn
is how a cage is wired and how big it is, and a collapsed cage is wired the same
way as a persistent one. But the corpus must be described as **constructible cage
topologies, not usable cages**, and a generated molecule that scores well here
has not been shown to be porous.

The paper's own models predict shape persistence from the precursors alone at up
to 93% accuracy. Filtering the corpus with them is the obvious improvement and
is not done.

## Why `max_n_nodes` is 440 and not the 99th percentile

CLAUDE.md derives `max_n_nodes` as the 99th percentile heavy-atom count, which
here is 340 and would drop the 60 largest cages. That rule exists because the
old dense storage made cost grow with the *declared* maximum rather than with
the molecule. Sparse storage removed that.

What `max_n_nodes` still sets is the dense mini-batch,
`batch_size × max_n_nodes² × n_edge_features` floats: 440 at batch 1000 is about
3.1 GB and at batch 500 about 1.6 GB. Both fit comfortably. The corpus maximum
is 436, so **440 keeps every molecule and costs nothing**, and the training job
uses batch 500 so the laptop path stays honest.

Do not copy this departure to a corpus whose tail runs to thousands of atoms
without redoing that arithmetic.

## Size, against the corpus this replaced

| | min | median | p99 | max | ≥ 172 heavy atoms |
|---|---|---|---|---|---|
| **cage_organic** | 60 | **180** | 340 | 436 | **54.5%** |
| the previous prior corpus | 12 | 60 | 176 | 356 | 1.20% |
| real M₄L₆ cages | 172 | — | — | 384 | 100% |

The previous prior learned to terminate near 59 atoms, which made the transfer
arm's job close to impossible. This one does not have that problem: its median
is above the smallest real cage.

## An open job in this program: validate the structure reader

`scripts/cage-create-dataset.py` grew a crystallographic reader on 2026-12-14 —
symmetry expansion from the asymmetric unit, estimated-standard-deviation
stripping, and bond perception with the metals lifted out and put back. **It has
been validated on its parts and never end to end against a known structure.**

Before any corpus built by `--source moc` is trained on or reported:

1. take one published cage whose formula and connectivity are known,
2. run its CIF through `--source moc`,
3. compare the output's molecular formula, metal count and coordination numbers
   against the publication.

If it disagrees, the metal-free bond perception is the first suspect: lifting a
metal out leaves its donors in a valence state the free ligand would not have.
This is a day of work and it gates the entire metal-organic half of the program.

## When it has gone wrong

- **Generated molecules are small and not cage-like.** Check the detected
  `max_n_nodes` and the heavy-atom distribution of the training split before
  concluding anything about the model.
- **`validity` is high and `assembles_pass_rate` is low.** The model learned
  plausible organic chemistry and not cage topology. That is the result to
  watch for and it is the honest failure mode of this program.
- **Every `_filtered` metric is null.** Expected: the `coordination_cage` triage
  stack's `enclosed_cavity` and `ligand_synthesizability` stages raise
  `MissingStage`, because a cavity is a 3D property and a generated cage is a
  2D graph. See TODO 92.
- **`property_window_rate` near 1.0.** The window is provisional; its ceilings
  are not measurements. Re-derive from the corpus before reporting it.
