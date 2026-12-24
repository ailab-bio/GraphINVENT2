# cage_transfer

*Restructured December 15th, 2026.*

**The claim.** That fine-tuning the large ZINC250k prior onto constructed
organic cages produces valid, novel molecules that are cage-shaped **at cage
size**, and that it beats training on the cage corpus alone. Both arms are run,
because the comparison between them is the result.

**This is the one program where the result may be that the approach does not
work.** That is a reportable result, not a failure. **The restructure of
2026-12-15 made that more likely rather than less**, and the honest statement is
this: the prior now trains on ZINC250k, which maxes at 38 heavy atoms, while the
median cage here is 180 — a 7.8× step, the widest in the project. A model learns
from its corpus above all *when to stop*, so the prior terminates at drug size
and every bit of cage-scale assembly is learned from these 6,018 examples. The
prior supplies general graph construction and an atom vocabulary that includes
metals; it supplies nothing about cage size. `PROGRAM.md` § "What this costs"
records this as cost 1 of the restructure.

The corpus and the cap here were `prior_large`'s until the restructure, and
`scratch_control` is literally the job that prior was. What is new is that there
is now something to compare it against.

## Job order

1. `python scripts/cage-build-from-precursors.py --output data/datasets/cage_organic/cage_organic.smi`
   — already run; 6,018 cages are on disk.
2. `prior_large` end to end — `preprocess_zinc`, then `prior_zinc`. The transfer
   arm resumes from its checkpoint and cannot start before it exists.
3. `preprocess_cages`
4. `transfer_arm` and `scratch_control`. Independent of each other; run both.
5. `generate_transfer` and its two seed siblings, plus `generate_scratch` —
   **these produce the reported numbers.**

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

Derived in `prior_large/experiment.yaml` and repeated here because it is read
from the checkpoint; the two must agree or
`_check_dataset_features_match_checkpoint` raises.

AGENTS.md derives `max_n_nodes` as the 99th percentile heavy-atom count, which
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
| the superseded MCD prior corpus | 12 | 60 | 176 | 356 | 1.20% |
| **ZINC250k, the prior corpus now** | 6 | **23** | 36 | 38 | **0%** |
| real M₄L₆ cages | 172 | — | — | 384 | 100% |

Read the third row against the first. The MCD prior learned to terminate near 59
atoms and that made the transfer arm's job close to impossible; **ZINC250k is
further away still, and its maximum molecule is smaller than the smallest cage
in this corpus.** The mitigation is not in the prior — it is that `max_n_nodes`
is 440 in both stages, so the model's action space can at least express a cage
even though the prior never populates it, and that the prior's atom vocabulary
is scanned over this corpus too, so the metals are in it from the start.

The measurement to make first is `prior_large/jobs/generate_prior`'s heavy-atom
distribution. If the prior terminates at ~25 atoms, this transfer arm is being
asked to move 7× in size on 6,018 examples, and the comparison against
`scratch_control` becomes the whole story: a scratch model that does no worse
would mean the prior bought nothing.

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

- **Generated molecules are small and not cage-like.** Check the detected
  `max_n_nodes` and the heavy-atom distribution of the training split before
  concluding anything about the model. **This is now the predicted failure
  mode**, because the prior terminates at drug size; compare against
  `scratch_control`, which has the opposite bias.
- **`transfer_arm` and `scratch_control` reach the same final loss in the same
  number of epochs.** The prior bought nothing, which is a reportable result
  about transferring across a 7.8× size boundary and not a bug.
- **`validity` is high and `assembles_pass_rate` is low.** The model learned
  plausible organic chemistry and not cage topology. That is the result to
  watch for and it is the honest failure mode of this program.
- **Every `_filtered` metric is null.** Expected: the `coordination_cage` triage
  stack's `enclosed_cavity` and `ligand_synthesizability` stages raise
  `MissingStage`, because a cavity is a 3D property and a generated cage is a
  2D graph. See TODO 92.
- **`property_window_rate` near 1.0.** The window is provisional; its ceilings
  are not measurements. Re-derive from the corpus before reporting it.
