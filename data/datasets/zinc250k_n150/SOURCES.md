# ZINC250k, preprocessed at `max_n_nodes: 150`

This directory holds **only a split set**. The corpus itself is
`../zinc250k/zinc250k.smi` — 249,455 molecules, 6 to 38 heavy atoms — and every
job here names that file as its `smiles_file`; its provenance is
`../zinc250k/PROVENANCE.json` and is not duplicated.

## Why three directories for one corpus

Settled 2026-12-15, when every prior moved onto ZINC250k. Three priors differ
only in `max_n_nodes` — 75, 150 and 440 — because that key is a `SHAPE_KEY`:
it sets the width of every stored tensor, so one checkpoint cannot serve two
caps and one preprocessed split set cannot either.

A split set lives at `<dataset_dir>/split_<split_type>/`, and `split_dir_for`
derives it from `dataset_dir` and `split_type` alone. Three caps under one
`dataset_dir` would therefore all write `zinc250k/split_scaffold/`, each
overwriting the last. That is caught rather than silent — `max_n_nodes` is in
`Workflow.SPLIT_IDENTITY_KEYS`, so the second preprocess run raises and names
the mismatch — and the remedy the error recommends is exactly this: a separate
`dataset_dir` per cap.

The molecule-level split is identical in all three, because `split_type`, `seed`,
`train_frac` and `valid_frac` match and ZINC250k's largest molecule is 38 heavy
atoms, well under the smallest cap. **Nothing is excluded by any of the three
caps.** What differs is only the padding width of the stored `nodes` rows and
the size of the action-probability space.

## Which prior trains here

| directory | cap | experiment | serves |
|---|---|---|---|
| `zinc250k_n75` | 75 | `prior_small` | molecular glue, battery, surfactant, `benchmark_sample_efficiency` |
| `zinc250k_n150` | 150 | `prior_medium` | PROTAC |
| `zinc250k_n440` | 440 | `prior_large` | coordination cage |

See `PROGRAM.md` § "The prior structure" for the caps' derivation and for what
sharing one corpus across five programs costs.
