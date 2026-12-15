# surfactant_goal_directed

**The claim.** Policy-gradient optimization against the in-house pCMC model
finds surfactants with a higher predicted surface activity than a random draw
from the same corpus at the same oracle budget, without collapsing onto one
scaffold or onto a single chain-length trick.

**Virtual screening is the only baseline**, as it is for every program
experiment. The external comparison against REINVENT4 and Saturn lives in
`experiments/benchmark_sample_efficiency` and nowhere else.

## Job order

1. All of `surfactant_transfer` — the campaign resumes from its checkpoint.
2. `rl_pcmc`, `rl_pcmc_seed2`, `rl_pcmc_seed3` — three separate training runs.
   The seed controls the optimization *trajectory*, so whether the three
   converge on the same chemistry is a result, not noise to average away.
3. `scripts/screen-library.py` against each — milliseconds per molecule, no
   allocation needed.
4. `generate_best_agent_pcmc[_seedN]` — **these produce the reported
   generation-quality numbers.** The budget metrics (`auc_top10`, the top-10
   means at 1k/5k/10k) come from the trajectory, because that is what spending a
   budget means.
5. `scripts/aggregate-seeds.py experiments/surfactant_goal_directed`

## What pCMC is, and the one thing to check about it

pCMC is the negative base-10 logarithm of the critical micelle concentration in
mol/L. A **higher** pCMC means a lower CMC and a more surface-active molecule,
so `direction: maximize` is correct and is not the thing to verify.

**The transform is deliberately unset and the job will refuse to start until it
is filled in.** That is intended, not a defect. pCMC is a regression output on
an unbounded scale, and every score component reaching the composite must be a
desirability in [0, 1]; since 2026-11-15 an oracle with no declared transform
that returns a value outside [0, 1] raises rather than clamping. Clamping is
what silently turned a regression oracle into a flat reward — every molecule
above 1.0 scoring exactly 1.0, the whole potency range collapsed to one value,
no gradient, and nothing raised.

Fill `low` and `high` from **the model's own label range**, not from a textbook:
the minimum and maximum pCMC in its training table, so the score is linear in
pCMC across exactly the range the model resolves. Record both numbers and their
source in `experiment.yaml` when you do, and restate `success_definition` in
pCMC units at the same time — it currently says 0.5 on the transformed scale,
which is the midpoint of a range nobody has written down yet.

## Three things to check when the model arrives

1. **The oracle type.** `experiment.yaml` assumes `type: sklearn`, a pickled
   estimator over a Morgan fingerprint, because that is what every other
   surrogate here is. If it is a torch GNN, a service or any other callable, it
   becomes `type: python` with a `target` of `"package.module:function"` taking
   `list[str]` and returning one float per input in order.
2. **The featurization**, if it is an sklearn fit. `radius`, `n_bits` and
   `use_counts` must match what the model was fitted on, and **nothing in a
   pickle records this** — a mismatch shows up as uniformly poor predictions
   rather than an error. This is the exact trap the vendored benchmark
   classifiers carry, where DRD2 needed radius 3 with counts and feature
   invariants while JNK3 needed radius 2 binary, and the secondary literature
   had it wrong. A fit written by this repository's own `train-surrogate.py`
   carries a featurization block that overrides the config, which is the safe
   case; an externally fitted pickle does not.
3. **Whether it beats its own mean.** A fit that fails to beat a
   mean-prediction baseline on held-out data is a failed fit and is reported as
   one rather than used as a reward. Ask for the held-out number and the
   baseline alongside the pickle, and for the grouping the CV used — a pooled
   R² can look healthy while the within-series number is zero, which is what the
   PROTAC panel measured the hard way.

## The predictable reward hack, and how it is detected

**pCMC rises with chain length.** The cheapest way to score well is to grow an
ever-longer alkyl chain, which is a real surfactant property and not a real
surfactant: a C40 chain is a wax, insoluble, and has no CMC worth predicting.
Any pCMC model fitted on ordinary surfactants will extrapolate happily into that
region and return a confident number.

So the `mol_weight` and `logp` **ceilings** in `property_window` are this
campaign's named detector for it, which is why a non-binding ceiling would be
worse than useless here — and why those ceilings are the first thing to
re-derive from the corpus. Read `property_window_rate` beside the score, every
time.

The usual detectors are weaker here than elsewhere and both are unavailable:

- **`eval_oracle_top10_mean` is a categorized null** — there is no second pCMC
  model fitted on strictly more data to rescore with.
- **`top100_outside_domain_rate` is a categorized null** — it needs the table
  the model was fitted on. **This is the one worth asking for**: it costs
  nothing to export and it restores the domain check, which on a
  single-oracle campaign is the sharper of the two detectors.

That leaves `top100_scaffold_count`, `top100_internal_diversity`,
`quality_filtered_top10_mean` and the property window.

## When it has gone wrong

- **The job refuses to start, naming the oracle and a value outside [0, 1].**
  Correct. Fill in the transform; see above.
- **The job cannot find `data/surrogates/surfactant_pcmc.pickle`.** Expected
  until the model is provided.
- **Scores are high and `property_window_rate` is collapsing.** The chain-length
  hack. Report it as reward hacking, not as a result.
- **Scores are high and `top100_scaffold_count` is in the single digits.** The
  ordinary collapse. Same verdict.
- **`vs_delta_top10_at_10k` is not positive.** Optimization earned nothing over
  a random draw from the corpus, whatever the absolute score. Say so.
- **Every molecule scores identically.** The transform is clamping — check it is
  `clipped_linear` over the model's real label range and not an identity, which
  still clamps because declaring it is a statement of intent.
- **The three seeds disagree sharply.** A result, not noise. Report the
  per-seed agreement beside the aggregate.
- **`_filtered` metrics are all null.** Expected: the surfactant triage stack's
  `amphiphilicity` stage is not implemented and raises `MissingStage` naming
  why. The alternative was gating a detergent on MCF and PAINS.
