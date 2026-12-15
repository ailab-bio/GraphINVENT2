# surfactant_transfer

*Restructured December 15th, 2026.*

**The claim.** That fine-tuning the shared small prior onto the in-house
surfactant corpus beats training on that corpus alone, and that the result is a
usable starting point for `surfactant_goal_directed`. Both arms are run, because
the comparison between them is the result.

**This was `surfactant_prior` until 2026-12-15.** Every prior now trains on
ZINC250k and a program becomes itself at the transfer step, so the in-house
corpus became a task corpus and the job that trained directly on it is still
here, unchanged except in name, as `scratch_control`.

**Nothing here can run yet.** `data/datasets/surfactant/surfactant.smi` does not
exist and no public substitute is declared. Every job fails on that missing
input, which is the correct first failure.

## Job order

1. `python scripts/surfactant-create-dataset.py --input <the in-house file> --output data/datasets/surfactant`
2. `preprocess_surfactant` — writes `data/datasets/surfactant/split_scaffold/` at
   `max_n_nodes` **75**, which is pinned rather than derived; see that job's
   config for why deriving it would make the transfer arm unloadable.
3. `prior_small` end to end, for `transfer_arm` only. `scratch_control` needs no
   prior and can run as soon as step 2 finishes.
4. `transfer_arm` and `scratch_control`. Independent of each other.
5. `generate_transfer` and `generate_scratch`, each with its two seed siblings —
   **these produce the reported numbers.** Nothing is reported from a training
   job.

## Why there is no conditional experiment

This section read "why there is no transfer and no conditional experiment", on
the grounds that prior and downstream shared one corpus. The transfer half is
obsolete: the corpus is no longer the prior's, so there is a second corpus and a
transfer claim. The conditional half stands. A conditional experiment would need
pCMC values for enough
molecules to condition on; the builder writes `surfactant_pcmc.smi` separately
when the source carries a pCMC column, so if that file turns out to be large
enough a conditional experiment becomes possible later. It is not assumed now.

**This program's prior IS shared, which reverses what this paragraph used to
say.** It read that the per-program priors are never shared with each other and
that a drug-like prior would impose the wrong size regime and atom vocabulary on
amphiphile chemistry. Since 2026-12-15 every prior trains on ZINC250k and this
program resumes from `prior_small`, which molecular glues and battery solvents
also use.

The objection the old paragraph raised was not wrong, and it is handled rather
than dismissed. The size regime is handled by the cap: 75 is the shared prior's,
and it is expected to sit well above this corpus's maximum rather than below it,
so the risk here is a slack cap and not a truncating one. The atom vocabulary is
handled by `prior_small`'s `extra_dataset`, which scans this corpus -- and that
is load-bearing for this program specifically, because it is the only corpus in
the project whose formal-charge vocabulary carries -1 and +1. **A prior built
without that scan produces a checkpoint this experiment structurally cannot
load**, so the absence of this corpus blocks the shared prior and therefore the
glue and battery programs too. See `PROGRAM.md` "The prior structure".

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
of the corpus, which is the procedure `prior_small` used and recorded.

The inherited Rule of 5 default would be wrong in kind, not merely unmeasured: a
C16 surfactant is outside Ro5 by design, and Ro5 describes oral bioavailability
for a drug.

## Seed structure: one training run, three sampling seeds

**This experiment runs ONE `transfer_arm` and ONE `scratch_control`, sampled at
three seeds — not three training runs per arm.** `protac_transfer` and
`mg_transfer` do run three of each. The asymmetry is inherited rather than
chosen: this experiment was a prior experiment until 2026-12-15, where one
training run sampled three ways is correct ("the prior is not re-seeded"), and
nothing re-seeded the arms when the corpus became a task corpus.

**What it costs is the meaning of the interval.** Three `generate_*_seedN` jobs
reading one checkpoint report the spread of resampling a single run, not the
spread of the transfer step across runs. That is exactly the defect
`protac_transfer/instructions.md` records as fixed on 2026-10-26, and the
manuscript's transfer table marks these rows so the two are not read as the same
quantity.

**Fixing it means two more training jobs per arm**, seed-matched as
`transfer_arm_seed2/3` against `scratch_control_seed2/3`, which is four more
training runs for this experiment. That is a resource decision and is left open
rather than taken silently.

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
