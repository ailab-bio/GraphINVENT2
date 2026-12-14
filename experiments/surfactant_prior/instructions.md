# surfactant_prior

**The claim.** A model trained on the in-house surfactant corpus generates
valid, novel, surfactant-like molecules, and is a usable starting point for
`surfactant_goal_directed`.

**Nothing here can run yet.** `data/datasets/surfactant/surfactant.smi` does not
exist and no public substitute is declared. Every job fails on that missing
input, which is the correct first failure.

## Job order

1. `python scripts/surfactant-create-dataset.py --input <the in-house file> --output data/datasets/surfactant`
2. `preprocess_surfactant` — writes `data/datasets/surfactant/split_scaffold/`
3. `prior_surfactant` — the prior
4. `generate_prior`, `generate_prior_seed2`, `generate_prior_seed3` — **these produce the reported numbers.** Nothing is reported from the training job.

## Why there is no transfer and no conditional experiment

**This is the battery shape.** `surfactant_prior` and `surfactant_goal_directed`
share one corpus, so there is no second corpus to transfer onto and no transfer
claim to make. A conditional experiment would need pCMC values for enough
molecules to condition on; the builder writes `surfactant_pcmc.smi` separately
when the source carries a pCMC column, so if that file turns out to be large
enough a conditional experiment becomes possible later. It is not assumed now.

The four program priors are never shared with each other, and this one is no
exception: a drug-like or electrolyte prior would impose the wrong size regime
and the wrong atom vocabulary on amphiphile chemistry.

## The two things the builder does that no other builder here does

**Counterions are stripped and the charge is kept.** A surfactant corpus is
largely salts — sodium dodecyl sulfate is
`CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]`, CTAB is
`CCCCCCCCCCCCCCCC[N+](C)(C)C.[Br-]` — and what adsorbs at the interface is one
ion, not the pair. The spectator ion is removed against an explicit short list
of counterions, and a record pairing the amphiphile with something not on that
list is **rejected rather than guessed at**, so a genuine mixture is never
silently reduced to one component. The head group keeps its charge: a sulfate
stays `[O-]` and is not neutralized to the sulfuric acid, which is a different
molecule.

**Charge neutrality is not enforced**, unlike `battslm-create-dataset.py`.
Enforcing it would drop the anionic and cationic families outright and keep only
the nonionics — three quarters of surfactant chemistry, gone silently.
`formal_charge` is derived from the corpus, so a corpus of charged head groups
yields a vocabulary containing −1 and +1 and the model can represent them.

## Two numbers that are not yet numbers

**`max_n_nodes` is 0, meaning derive from the corpus.** Guessing is worse than
deriving: a value below the corpus maximum excludes everything above it
*silently*, which is how `max_n_nodes: 220` dropped nine of Ahmad (2024)'s own 23
cages. The builder prints the 99th percentile heavy-atom count, which is what
CLAUDE.md says to use — **pin that number in `experiment.yaml` once you have
it**, because a stated value keeps a run reproducible when the detected
percentile shifts. Expect the twenties to forties, with the oligo-ethoxylate
nonionics as the long tail.

**`property_window`'s floors are definitional and its ceilings are not
measurements.** A molecule below logP 1.0 and 150 Da has no apolar chain worth
the name and is not an amphiphile; those floors are what makes the metric able
to catch the failure it exists for, which is a model collapsing toward short
fragments. The ceilings are wide placeholders. **Do not report
`property_window_rate` from this experiment until all twelve numbers are
re-derived** as the 1st–99th percentile over a seeded 20,000-molecule subsample
of the corpus, which is the procedure `mg_prior` used and recorded.

The inherited Rule of 5 default would be wrong in kind, not merely unmeasured: a
C16 surfactant is outside Ro5 by design, and Ro5 describes oral bioavailability
for a drug.

## When it has gone wrong

- **Everything fails on a missing `surfactant.smi`.** Expected until the corpus
  is built. Run the builder.
- **The builder rejects most of the corpus as `mixture_rejected`.** Its
  counterion list does not cover your salts. Read the printed counts, add the
  missing ion to `COUNTERIONS` in the script, and say so in `PROVENANCE.json` —
  do not relax the mixture check, which is what stops a two-component formulation
  being read as one molecule.
- **Preprocessing reports a `formal_charge` vocabulary of `[0]` alone.** The
  counterion stripping neutralized the head groups, or the corpus is entirely
  nonionic. The first is a bug; check a known anionic entry survives as `[O-]`.
- **The prior generates short, polar molecules.** The size regime did not
  transfer from the corpus. Check the detected `max_n_nodes` against the
  builder's printed distribution before concluding anything about the model.
- **`property_window_rate` is near 1.0.** Read it as meaningless rather than
  good: the ceilings are placeholders and the floors are loose. See above.
