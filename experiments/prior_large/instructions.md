# prior_large — the large prior

*Restructured December 15th, 2026.*

**The claim.** That a prior trained on ZINC250k at `max_n_nodes` 440 learns
general drug-like graph construction, over an atom vocabulary that includes the
cage corpus's metals, well enough to be a starting point for `cage_transfer`.
It claims nothing about cages: this corpus contains none.

**This experiment trained on `cage_organic` until 2026-12-15.** Every prior now
trains on ZINC250k and nothing else, so the cage corpus and both of its arms
moved to `cage_transfer`. If you are looking for the cage corpus's description,
its shape-persistence caveat, or the CIF-reader validation job, they are in
`cage_transfer/instructions.md`.

**Read `PROGRAM.md` § "What this costs" before training this.** Cost 1 is about
this experiment, and it is the sharpest consequence of the restructure: a prior
that maxes at 38 heavy atoms is being asked to seed a corpus whose median is
180. The honest expectation is that this prior contributes an atom vocabulary,
valence rules and general construction, and contributes nothing at all about
cage size.

## Job order

1. `preprocess_zinc` — writes `data/datasets/zinc250k_n440/split_scaffold/`.
   Its `extra_dataset` scans `cage_organic` too, which is **load-bearing rather
   than routine**: the cage corpus carries metal atom types and dative bonds
   that ZINC250k does not, and without that scan the prior has no metals in its
   vocabulary and its checkpoint cannot load into the cage model at all.
2. `prior_zinc` — the long pole.
3. `generate_prior` — 10,000 molecules from the final checkpoint.

**This is one of three priors on the same corpus**, differing only in
`max_n_nodes`: `prior_small` at 75, `prior_medium` at 150, this one at 440. They
write to three separate `dataset_dir`s because `max_n_nodes` is a
`SPLIT_IDENTITY_KEY`; `data/datasets/zinc250k_n440/SOURCES.md` records why.
Running two of them against one directory raises rather than corrupting it.

## Core metrics come from

`generate_prior`. **The number to read first is not in the core table**: it is
the heavy-atom distribution of the sample, against the cage corpus's. That is
what tells `cage_transfer` how far it has to move, and a sample peaking at drug
size is the expected result rather than a defect.

`fcd` against the ZINC test split is the headline distribution-match number, as
for any prior.

## What it looks like when it has gone wrong

- **The atom vocabulary has no metals in it.** Check
  `split_scaffold/preprocessing.yaml` for the cage corpus's metal symbols. If
  they are absent, `extra_dataset` did not resolve and the transfer arm will
  fail at `load_state_dict` with a shape mismatch rather than here.
- `avg_valid_loss` flat from the first epoch: learning rate or vocabulary, not
  data.
- `validity` below about 0.5 on ZINC250k. The prior is the easy case.
- **A nonzero dative-bond rate in the sample.** The edge vocabulary carries
  dative for every program since 2026-12-15, and ZINC250k populates it never, so
  the model can propose one and `graph_to_mol` will count that molecule invalid.
  A few per ten thousand is expected. A systematic rate means the channel is
  being learned as a generic bond, which would be worth knowing *before* the
  transfer arm depends on it meaning coordination.
