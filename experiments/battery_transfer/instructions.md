# Battery solvent transfer

*Restructured December 15th, 2026.*

## What this experiment claims

That fine-tuning the shared small prior onto Batt-SLM beats training on Batt-SLM
alone, and that the resulting model is a useful starting point for
`battery_conditional` and `battery_goal_directed`. Both arms are run, because the
comparison between them is the result; the claims about solvent *design* are made
in those two downstream experiments, not here.

**This was `battery_prior` until 2026-12-15, and the thing to understand about
the change is that nothing was lost.** Every prior now trains on ZINC250k and a
program becomes itself at the transfer step, so Batt-SLM stopped being a prior
corpus and became a task corpus. The job that trained directly on it is still
here, unchanged except in name, as `scratch_control`.

**That matters more for this program than for any other, because the direct
training IS the published procedure.** The source work trains its prior on
Batt-SLM with no transfer stage anywhere in it. So:

- **Report the verification funnel from `scratch_control`.** That arm reproduces
  the published pipeline, and its stage counts are the ones comparable to the
  paper's.
- **Report the transfer comparison separately.** `transfer_arm` is this project's
  addition, and a reader must not be able to mistake it for the reproduction.

This corpus is what the source work trains on. There is no separate PubChem base
corpus and no transfer stage in that work: the 1.2 million PubChem molecules it
mentions are the raw pull, and Batt-SLM is what survives its filtering and
resampling. The old `battery_transfer` experiment that once sat beside this one
reconstructed a *PubChem-to-Batt-SLM* stage that never existed in the source, and
deleting it was right. The experiment now carrying that name is a different thing
entirely — a ZINC250k-to-Batt-SLM stage, with the published procedure preserved
as its control.

**The corpus is 115,714 molecules, not the published 115,756.**
`scripts/battslm-create-dataset.py` checks the delivered file against every one
of Batt-SLM's own published selection criteria and rejects 42 molecules as
malformed: 21 carrying redundant natural-abundance isotope labels that survive
canonicalization, so the same molecule exists as two strings and every novelty
comparison would treat them as distinct, and a disjoint 21 carrying degenerate
fused-aromatic systems that parse and are not chemistry. A third criterion fails
on 29,484 molecules and those are **kept**: their maximum similarity to the
published fluorine/phosphorus holdout falls below the stated floor, which is
either a different fingerprint from the source's or a criterion applied before
the heavy-atom resampling, and a quarter of the corpus is not deleted on an
ambiguous reading.

## The cap rose from 16 to 75, and it is a reward-hacking route

`max_n_nodes` is a `SHAPE_KEY` read from the checkpoint, so this program carries
the shared prior's 75 rather than the 16 its own corpus implies. Batt-SLM's
selection criteria bound heavy atoms below 17, so nothing in the corpus comes
near 75 and `n_dropped_oversized` must still be zero — but the model's action
space now extends far above anything it was trained on, and nothing in the
representation stops it proposing a molecule four times solvent size. Read
`property_window`'s molecular-weight ceiling as load-bearing here rather than as
a formality, and read it before reading any score.

## Order

1. `jobs/preprocess_battslm`: build the HDF5 and the splits into
   `data/datasets/battslm/split_scaffold/`. Nothing else can run until this
   finishes. Its `extra_dataset` names ZINC250k, so the task model and the prior
   share one feature vocabulary.
2. `prior_small` end to end — `preprocess_zinc`, then `prior_zinc`. Only
   `transfer_arm` waits on it; `scratch_control` needs no prior and can run
   alongside step 1's output immediately.
3. `jobs/transfer_arm` and `jobs/scratch_control`. Independent of each other.
4. `jobs/generate_transfer` and `jobs/generate_scratch`, each with its two seed
   siblings — **these produce the reported numbers.**

**`prior_small` is shared with the molecular glue and surfactant programs, and
is blocked on the surfactant corpus.** Its feature scan must cover all three task
corpora, so a prior built before that corpus arrives yields a checkpoint the
surfactant program cannot load. `scratch_control` is unaffected and is the arm to
run first.

## Core metrics come from

`generate_transfer` and `generate_scratch` with their seed siblings, aggregated
with `scripts/aggregate-seeds.py`. Nothing is reported from a training job: it
has no sample of its own, and the handful of keys it writes are model efficiency
and the likelihood numbers, not the core table.

Read `fcd` first for the distribution-match question. V.U.N. saturates on a model
trained on a corpus this size and no longer separates models.

**Every `_filtered` metric here is a categorized null, and that is correct.** The
`battery_solvent` triage stack has four stages and two are computable:
`no_fluorine` and the synthesizability gate. `dielectric_constant` needs
coefficients published only as a raster figure, and `chelation_propensity` needs
four conformer-averaged features with no cached implementation. Both raise
`MissingStage` naming themselves, so the nulls carry their reason rather than
being silently absent.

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

## What it looks like when it has gone wrong

- `jobs/transfer_arm/logs/convergence.log` showing the same epoch-1 validation
  loss as `scratch_control`: the checkpoint is not being loaded. Check that
  `resume_from` names a file that exists and that the `Loading model from:` line
  appears.
- `avg_valid_loss` flat from the first epoch in either arm: the learning rate or
  the vocabulary is wrong, not the data.
- `validity` below about 0.5 after a full run. Solvents are the easiest chemistry
  in this project; if the model cannot produce valid ones, nothing downstream
  will.
- `novelty` near 1.0 with `near_duplicate_rate` also high: the model is
  memorizing and the novelty number is an artifact of canonicalization rather
  than a result. Check that `use_chirality` matches between the dataset and the
  reference.
- `fcd` unavailable with `insufficient_sample`: the test split is too small for
  the 1,000-molecule floor. A property of the dataset, not a bug.
- **Generated molecules well above 17 heavy atoms.** Expected to be rare and
  important to check, for the cap reason above. A systematic drift upward is the
  reward hack this program is most exposed to.
