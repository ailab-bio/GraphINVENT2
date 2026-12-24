# PROTAC prior — the medium prior

*Last updated: December 15th, 2026.*

## What this experiment claims

That a generative prior trained on **ZINC250k at `max_n_nodes` 150** learns
general drug-like graph construction well enough to be a useful starting point
for degrader chemistry. It claims nothing about PROTAC design on its own: the
prior is the base arm of the transfer comparison in
`experiments/protac_transfer`, and the claim that matters is made there.

**Read this first if you knew the old shape of this experiment.** It trained on
the 1,298,401-molecule PROTAC-Splitter enumerated recombinant library until
2026-12-15. Every prior now trains on ZINC250k and nothing else, and a program
becomes itself at the transfer step. The enumerated library was not dropped —
it is merged into the single PROTAC task corpus that `protac_transfer` trains
on, so it enters one stage later. `PROGRAM.md` § "The prior structure" carries
the decision and its three recorded costs; the second of them is specifically
about this experiment.

**The honest statement of what this prior can and cannot supply.** ZINC250k
maxes at 38 heavy atoms and its median is 23. The combined PROTAC corpus has a
median of 63 and a maximum of 141 — a 2.7× step. A model learns from its corpus
above all *when to stop*, so this prior will never emit a degrader-sized
molecule, and degrader-scale assembly is learned entirely at the transfer step.
That is a weaker starting point than the enumerated library was, and the
transfer gain measured against it is correspondingly a larger claim. The
base-to-task ratio fell from 61:1 to 10.7:1.

## Order

1. `jobs/preprocess_zinc`: build the HDF5 and the splits into
   `data/datasets/zinc250k_n150/split_scaffold/`. Nothing else can run until
   this finishes.
2. `jobs/prior_zinc`: train the prior. The long pole of this experiment.
3. `jobs/generate_prior`, `jobs/generate_prior_seed2`, `jobs/generate_prior_seed3`.
   10,000 molecules each from the final checkpoint.

Steps 1 and 2 are strictly sequential. The three sampling jobs are independent
of each other and can run concurrently once step 2 has written its checkpoint.

**`preprocess_zinc` names the combined PROTAC corpus in `extra_dataset`**, so
the prior and the task model share one feature vocabulary. Build that corpus
first — see `protac_transfer/instructions.md` — or this job scans a file that
does not exist and raises.

**This is one of three priors on the same corpus**, differing only in
`max_n_nodes`: `prior_small` at 75, this one at 150, `prior_large` at 400. They
write to three separate `dataset_dir`s because `max_n_nodes` is a
`SPLIT_IDENTITY_KEY`; `data/datasets/zinc250k_n150/SOURCES.md` records why.
Running two of them against one directory raises rather than corrupting it.

## Core metrics come from

`generate_prior` and its two seed siblings, aggregated with
`scripts/aggregate-seeds.py`. Nothing is reported from `prior_zinc` itself: a
training job has no sample of its own, and the handful of keys it writes are
model efficiency and the likelihood numbers, not the core table.

Read `fcd` first. V.U.N. saturates on a prior trained on a large corpus and no
longer separates models, while distribution match does.

**The metrics here are drug-like metrics, and that is correct.** This
experiment sets `bifunctional: false`, `triage_stack: drug_like` and a ZINC
`property_window`, unlike the four downstream PROTAC experiments. A prior
trained on ZINC250k scored against the degrader window would read as a total
failure while being exactly right.

## What it looks like when it has gone wrong

- `jobs/prior_zinc/logs/convergence.log` with `avg_valid_loss` flat from the
  first epoch: the learning rate or the vocabulary is wrong, not the data.
- `validity` below about 0.5 after a full run on a large corpus. The prior is
  the easy case; if it cannot produce valid molecules, nothing downstream will.
- `novelty` near 1.0 with `near_duplicate_rate` also high: the model is
  memorizing and the novelty number is an artifact of canonicalization rather
  than a result. Check that `use_chirality` matches between the dataset and the
  reference.
- `fcd` unavailable with `insufficient_sample`: the test split is too small for
  the 1,000-molecule floor. That is a property of the dataset, not a bug.
- **Any dative bond in the generated sample.** The edge vocabulary carries one
  for every program since 2026-12-15, so the model is free to propose one on a
  corpus that contains none. `graph_to_mol` counts such a molecule invalid
  rather than repairing it, which is correct, so the symptom is a `validity`
  shortfall with no other explanation. A few per ten thousand is expected; a
  systematic rate is not, and would mean the channel is being learned as a
  generic bond.
