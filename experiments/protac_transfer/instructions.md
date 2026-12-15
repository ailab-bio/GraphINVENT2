# protac_transfer

*Restructured December 15th, 2026.*

## What this demonstrates

Transfer learning from the medium ZINC250k prior onto the **combined** PROTAC corpus beats training on
that corpus alone, with a from-scratch model as the control that makes it a result.

**Read this first if you knew the old shape.** Until 2026-12-15 the base corpus was the enumerated
recombinant library and the task corpus was the curated real set, so this experiment measured a
synthetic-to-real domain shift. It no longer does. Two things changed together: every prior moved
onto ZINC250k, and the enumerated library moved *into* the task corpus. So the chain is
ZINC250k → one combined corpus, in one step. `PROGRAM.md` § "The prior structure" carries the
decision and the alternative that was rejected (a second intermediate stage, which costs a third
training run).

**What this costs, stated plainly.** The model is never moved off the synthetic domain, so this
experiment no longer measures a domain shift at all — `mg_transfer` is now the only one that does,
and it is the cleaner demonstration of the transfer claim. What this pair demonstrates instead is a
**size** transfer: ZINC250k maxes at 38 heavy atoms and the task corpus reaches 141. The
base-to-task ratio is inverted, at roughly 0.19 : 1, which is unusual for transfer learning and is a
consequence of the merge rather than of corpus choice.

## Prerequisites

- `python scripts/download_data.py --source tpddb --source autotpd --source protac_splitter` has run
  and each `data/raw/*/MANIFEST.json` exists. **Re-pull AutoTPD+ immediately before building**: it is
  a living monthly database and two pulls hours apart on 2026-12-15 differed.
- The combined corpus is built. See RUN.md step B2; the command is
  `tpddb-create-dataset.py --modality protac --max-heavy-atoms 150 --enumerated-zip
  data/raw/protac_splitter/Datasets.zip --output data/datasets/tpddb_protac_combined/`.
- The kekulization pre-flight (RUN.md step B4) reports 0 failures on that corpus.
- `protac_prior` has trained, for `transfer_arm` only. `scratch_control` needs no prior.
- `bash tools/install.sh` has run, so RetroTAC and PROTAC-Splitter are present.

## Jobs, in dependency order

| job | depends on | what it does |
|---|---|---|
| `preprocess_combined` | the combined corpus | HDF5 for the task corpus, **warhead-scaffold** split recorded |
| `transfer_arm` | `protac_prior/jobs/prior_zinc`, `preprocess_combined` | specializes the prior onto the task corpus |
| `scratch_control` | `preprocess_combined` | the control: same data, no `resume_from` |
| `generate_transfer` | `transfer_arm` | **produces this experiment's core metrics** |
| `generate_scratch` | `scratch_control` | the control's core metrics |

Each of the last four rows exists three times, once per seed: `transfer_arm{,_seed2,_seed3}`,
`scratch_control{,_seed2,_seed3}` and the matching `generate_*{,_seed2,_seed3}`.
`preprocess_combined` is shared by all three seeds.

**`preprocess_combined` is the long pole of the entire project and you should submit it first.**
`split_type: warhead_scaffold` decomposes every molecule in the corpus with PROTAC-Splitter to group
it by warhead scaffold — decomposition is not only a metric — and the corpus is now ~1.32M molecules
rather than 23,276, because the enumerated library is inside it. At the `xgboost` splitter's 0.143 s
per molecule that is tens of hours even across the 8 interpreters
`metrics._components.splitter_workers()` uses, and the on-disk cache at `tools/splitter-cache/` has
no `xgboost.json`, so it starts cold. That cost used to belong to `protac_prior` and moved here with
the library.

**The active holdout applies to this corpus and did not before.** The enumerated library carries no
target annotations, so as a prior corpus it needed no filtering; this corpus contains the annotated
real degraders, so known actives against SMARCA2, AR and KRAS are removed from it exactly as they
were from `tpddb_protac`. The synthetic rows stay unannotated and are unaffected.

**One honesty requirement survives the merge.** The synthetic rows are built by recombining the parts
of 492 decomposed real degraders, and all 492 of those parents are now in the same corpus, where they
are about 2.1% of the real subset. The corpus therefore shares chemistry with itself at the fragment
level by construction, and a warhead-scaffold split is what keeps that from becoming leakage across
the splits.

### Three seeds, and here a seed is a training run

Table 2 reports mean (standard deviation) over seeds 1, 2 and 3, and the quantity that varies is the training
run itself. Until 2026-10-26 each arm existed once and the three `generate_*_seedN` jobs all read one
checkpoint, so the reported interval was the spread of resampling a single run — the same defect fixed earlier
in the goal-directed experiments by giving each seed its own `rl_*` job.

**The pairing is seed-matched and must stay that way.** `transfer_arm_seed2` declares
`control_job_dir: .../scratch_control_seed2`, and `generate_transfer_seed2` reads
`transfer_arm_seed2/checkpoints/`. `epochs_to_match` and the overlaid control curve are per-seed quantities;
crossing the seeds puts two sources of variance into one number.

**The prior is not re-seeded.** One `protac_prior/jobs/prior_zinc`, three fine-tunings. The interval is therefore the
variance of the transfer step, not of the whole pipeline, and that is what the transfer claim is about. Quote
it with that scope.

**Downstream experiments resume from seed 1.** `protac_conditional/jobs/train`,
`protac_goal_directed/jobs/rl_smarca2*` and `protac_selectivity/jobs/rl_selectivity*` all read
`transfer_arm/checkpoints/model_restart_20.pth` — the seed-1 arm is the designated downstream checkpoint.
Deliberate: fanning the conditional and goal-directed experiments across three transfer seeds would roughly
triple both.

**Cost.** Six training jobs at 47 h each is about **282 GPU-hours** for this experiment alone, against 94 h
before. Size the allocation request before submitting. The MG transfer experiment is the same shape at
about 12 GPU-hours and is the right place to shake the three-seed wiring out first.

## Submit

    python submit.py experiments/protac_transfer/jobs/preprocess_combined --slurm

Then chain with the dependency flag, substituting the returned job id:

    sbatch --dependency=afterok:<id> experiments/protac_transfer/jobs/scratch_control/run.sbatch

## What to check when it finishes

- `jobs/transfer_arm/logs/convergence.log` and `jobs/scratch_control/logs/convergence.log`: compare column
  `avg_valid_loss` at epoch 1 and at the final epoch, and the same for each seed against *its own* control. The
  transfer model should start lower.
- `epochs_to_match` in each transfer arm's `metrics.json` is that comparison as a number: the epoch at which the
  transfer arm first reaches its control's final validation loss. A null with reason `undefined_for_this_run`
  means **transfer did not beat from-scratch training on that seed**, which is a result and belongs in the table
  as one, not in a list of unavailable metrics.
- `python scripts/aggregate-seeds.py experiments/protac_transfer` writes `results/aggregate.json` across the
  seeds. A group with one run reports no interval rather than a zero-width one, so a missing seed shows up as
  an absent interval instead of a spuriously perfect one.
- `jobs/generate_transfer/results/metrics.json`, key `validity`, `uniqueness`, `novelty`, `vun`,
  `near_duplicate_rate`.
- `fcd` is reported **only** if `fcd_n_generated` and `fcd_n_reference` are both at or above 1,000. On this task
  corpus the test split is small, so expect `fcd` in the `unavailable` block with category `insufficient_sample`.
  That is the correct outcome, not a failure.

## Core metrics come from

`generate_transfer`, and `generate_scratch` for the control. Training jobs write only the efficiency keys and the
nulled likelihood keys; they do not compute the core metric table.

## Failure mode

If `transfer_arm` shows the same epoch-1 validation loss as `scratch_control`, the checkpoint is not being loaded.
Check that `resume_from` names a file that exists and that the log line `Loading model from:` appears. A silent
no-op here previously came from using `pretrained_model_path` instead of `resume_from`, which is now rejected.

If validity on the generate jobs exceeds 1.0, L3 is not fixed and every funnel number in this experiment is
wrong. Stop.

**If `transfer_arm` and `scratch_control` converge to the same loss in the same number of epochs**,
that is a real negative and belongs in the table as one. The prior maxes at 38 heavy atoms and this
corpus reaches 141, so it is a live possibility rather than a remote one — and with the ratio
inverted, a 1.32M-molecule task corpus may simply be large enough to train from scratch.
