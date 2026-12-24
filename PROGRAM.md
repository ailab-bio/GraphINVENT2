# PROGRAM.md

One table per question, across all five programs plus the benchmark: what each
one trains on, what it optimizes, and what number is the result.

This is a **reference index**, not a specification. `AGENTS.md` is the
specification and wins on any disagreement; `AGENTS.md` § Status is the
authority on what exists versus what is merely designed. Several rows below
describe experiments whose corpus or oracle is not on disk, and those rows say
so.

---

## Is SA score part of the reward, or a filter?

**A filter, always. Neither SA score nor RetroTAC has ever been a reward
component, in any program.**

`ScoringFunction` accepts exactly four kinds of component, and none is a
synthesizability measure:

| component | what it is |
|---|---|
| `QED` | RDKit drug-likeness |
| `target_size=<int>` | windowed score peaking at a heavy-atom count |
| `logp_target=<float>` | windowed score peaking at a Crippen logP |
| `<name>_activity`, or any key in the `oracles:` block | a user surrogate, a Python callable, or docking |

Anything else raises and names the built-ins. So a policy is never rewarded for
being synthesizable — it is rewarded for the objective alone, and
synthesizability is applied afterwards, in two separate places that are easy to
confuse:

**1. The triage stack** — runs over a generated sample and produces the
`_filtered` twin of every sample metric. Selected per experiment by
`triage_stack`; stages and their order are `TRIAGE_STAGES` in
`src/metrics/_filters.py`.

**2. `quality_filtered_top10_mean`** — the headline goal-directed score. It
takes the top-scoring molecules and keeps only those passing structural alerts
plus a synthesizability gate: `QUALITY_SA_MAX = 4.5`, or
`QUALITY_RETROTAC_MIN = 0.30` instead when the dataset is bifunctional
(`src/metrics/_budget.py`).

Both are measured *after* optimization, so a model can win `auc_top10` and
still collapse here. That gap is what makes reward hacking visible.

### Which program filters on what

| program | `triage_stack` | stages, in order | whole-molecule SA? | RetroTAC? | structural alerts? |
|---|---|---|---|---|---|
| PROTAC | `bifunctional` | `structural_alerts` → `retrotac` (≥ 0.30) → `warhead_synthesizability` (SA < 4.5 on the **warhead**) | **no** | **yes** | yes |
| molecular glue | `drug_like` | `structural_alerts` → `synthesizability` (SA < 4.5) | yes | no | yes |
| battery | `battery_solvent` | `no_fluorine` → `synthesizability` (SA < 4.5) → `dielectric_constant` (< 10.0) → `chelation_propensity` (CPI < 0.5) | yes | no | **no** |
| surfactant | `surfactant` | `synthesizability` (SA < 4.5) → `amphiphilicity` | yes | no | **no** |
| coordination cage | `coordination_cage` | `assembles` → `enclosed_cavity` (≥ 50 Å³) → `ligand_synthesizability` (SA < 4.5 per **ligand**) | **no** | no | **no** |

Three deliberate departures, each with a measurement behind it:

- **PROTAC and cage move the SA gate off the whole molecule.** SA score reads
  size as difficulty. On 500 real TPD-DB degraders the median SA is 4.71 and
  58.6% fail `< 4.5` — molecules that were made and tested. A cage is three to
  four times a PROTAC again. So the gate moves to a drug-sized fragment, the
  warhead or the ligand, where SA behaves.
- **Battery, surfactant and cage have no structural-alert stage.** MCF and PAINS
  encode assay-interference and mammalian-toxicity liabilities for a compound
  entering an animal. An electrolyte solvent, a detergent and a catalytic host
  are not. Measured on battery: the alerts reject 7 of the 15 reference solvents
  in that program's own validation set and 18.9% of a 2,000-molecule Batt-SLM
  sample, with MCF19 taking the acyclic acetals the campaign exists to find.
- **Battery's stack is mostly a property funnel, not a synthesizability one.**
  It holds the gates that are deliberately *not* in the reward. Its
  `synthesizability` stage was added 2026-12-15 to match the published funnel,
  which has one; it is not inert at solvent size, rejecting 8.13% of a
  3,000-molecule Batt-SLM sample. It runs second rather than in its published
  position, because the stage that would precede it there is not computable and
  a stack stops at its first blocker.

**Several stages are not computable and say so loudly** rather than passing
molecules through: battery's `dielectric_constant` and `chelation_propensity`,
cage's `enclosed_cavity` and `ligand_synthesizability`, and surfactant's
`amphiphilicity` all raise `MissingStage`. Every `_filtered` metric in those
programs is therefore a categorized null, which is the correct state — a
fabricated number is worse than an absent one.

---

## The programs

| | PROTAC | molecular glue | battery | surfactant | coordination cage |
|---|---|---|---|---|---|
| **prior** | `prior_medium` — `zinc250k` @ **150** | `prior_small` — `zinc250k` @ 75 | `prior_small` (shared) | `prior_small` (shared) | `prior_large` — `zinc250k` @ 440 |
| **fine-tuning set** | `tpddb_protac_combined` — **1,326,504** molecules: 23,276 real degraders **plus** 1,303,228 enumerated recombinations, merged and deduplicated | `tpddb_glue`, **5,523** | `battslm`, 115,714 | Richard's cleaned SurfPro + SurfPro2 *(pending)* | `cage_organic` 6,018, then `cage_moc` *(pending)* |
| **base : task ratio** | **0.19 : 1** — the task corpus is now larger than the prior's | 45.2 : 1 | 2.2 : 1 | unknown | 41.5 : 1 |
| **`max_n_nodes`** | **150** | 75 | **75** (was 16; set by the shared prior) | **75** (same) | 440 |
| **RL objective** | `pdc50_activity` — pooled random-forest pDC50, target selected at scoring time by `assay_context.poi`; `clipped_linear` 5.0 → 10.0 | `gspt1_chemotype` — publication-grouped selectivity **classifier**, not a potency model | `battery_s7` — six-term geometric mean (*oracle unwritten*) | `pcmc` — in-house model, `clipped_linear` 0 → 8 *(model pending)* | **none specified** |
| **`success_threshold`** | 0.2 | 0.7 | 0.0 (criterion is the definition string, not a bar) | 0.5 | — |
| **conditional objective** | one-hot panel `is_smarca2 / is_ar / is_kras`, `condition_dim: 3` | one-hot panel `is_gspt1 / is_vav1 / is_csnk1a1`, `condition_dim: 3` | **continuous**: `dipole` in Debye, `condition_dim: 1`, tolerance 0.75 D | none planned unless the corpus carries pCMC values | **none** — 23 cages carry no panel |
| **evaluation** | component-level: `top100_warhead_scaffold_count`, `warhead_*`, two split denominators | whole-molecule core table + categorical conditional metrics | survival through the published funnel; **60,000 molecules/seed** | core table + `property_window` as the chain-length hack detector | `assembles_pass_rate` against `validity` |
| **headline number** | `quality_filtered_top10_mean` | `quality_filtered_top10_mean` | survivor count **and** rate with its denominator | `quality_filtered_top10_mean` | whether cage topology is learned at cage size |

**The benchmark** is not a program. `benchmark_sample_efficiency` runs five PMO
tasks — `drd2`, `jnk3`, `gsk3b`, `sitagliptin_mpo`, `deco_hop` — from
`prior_small`, at 10,000 oracle calls, scored by `auc_top10` and
`auc_top10_at_1k`. It is the only experiment carrying an external baseline.

**Every program now has a transfer experiment**, which is new as of 2026-12-15:
battery and surfactant gained one because their corpus stopped being their
prior's, and cage's `prior_large` corpus became `cage_transfer`. In all five the
two arms are `transfer_arm` and `scratch_control`, and both are always run
because the comparison between them is the claim. For battery and surfactant
the `scratch_control` is *literally the job the prior used to be*, so the
published direct-training procedure is preserved as the control rather than
discarded — which is what keeps battery's funnel comparable to the paper's.

### Rules that hold across every program

- **Virtual screening is every program's only baseline.** A generative method
  that does not beat a random draw at matched oracle budget has demonstrated
  nothing. `vs_delta_top10_at_10k` is that comparison.
- **Every experiment ends with a sampling job of 10,000 molecules over three
  seeds**, and that sample is what the reported metrics are computed on. No
  experiment reports metrics from a training job. Battery is the one exception,
  at 60,000, because its funnel's published attrition is near 0.02%.
- **Every optimization campaign is three separate training jobs**, not one job
  sampled three times — the seed controls the trajectory itself, so per-seed
  agreement is a result rather than noise.
- **Every sample metric is computed twice**, before and after triage, and both
  are reported. The unfiltered set says what the model produces; the filtered
  set says what survives.
- **Known actives are held out** of every training set built from labeled data,
  by activity annotation rather than by target annotation. The one deliberate
  exception is the benchmark, where filtering would give us a prior no other
  method on the leaderboard has.

---

## The edge vocabulary

**Four features, the same four for every program: SINGLE, DOUBLE, TRIPLE,
DATIVE.** Settled 2026-12-15. `use_aromatic_bonds` is **false** by default and
`use_dative_bonds` is **true**.

| | before 2026-12-15 | now |
|---|---|---|
| `use_aromatic_bonds` | `true` | **`false`** |
| `use_dative_bonds` | `false`, `true` for cages only | **`true` everywhere** |
| edge features | SINGLE, DOUBLE, TRIPLE, AROMATIC (5 with dative, for cages) | SINGLE, DOUBLE, TRIPLE, DATIVE |
| `n_edge_features` | 4, or 5 for cages | **4, for everything** |

Three things follow, and the third is the reason for the change.

1. **Aromatic rings are stored as their Kekulé form.** Preprocessing kekulizes
   every molecule, in `PreprocessingGraph.__init__` — moved there from
   `DataProcessor.get_graph` on 2026-12-15, because that was only one of the
   routes into the class and the others skipped the step, surfacing much later
   as a missing-edge-feature `KeyError`. A molecule RDKit cannot kekulize now
   raises by name rather than by atom index.
2. **Every program's model can emit a dative bond, and on an organic corpus
   every such bond is invalid.** `graph_to_mol` counts the molecule invalid
   rather than repairing it into a single bond, which the validity definition
   forbids. So a small, non-zero validity cost is expected for the four organic
   programs, and a *systematic* dative rate would mean the channel is being
   learned as a generic bond, which matters before the cage program depends on
   it meaning coordination.
3. **One prior can now serve the cage program at all**, which is the reason for
   the whole arrangement.
   `use_dative_bonds` is a `SHAPE_KEY`: it sets `n_edge_features` and therefore
   the width of every stored tensor, so a prior trained without it can never be
   fine-tuned onto a corpus that needs it. Under the old defaults a cage
   checkpoint had five features and every other program's had four, which made
   the one-prior-per-cap structure below impossible to build.

**What was given up, and what was checked.** Keeping AROMATIC as a fifth feature
was the conservative option; it is redundant with the Kekulé form for anything
RDKit can kekulize, and it costs a channel in the dense mini-batch for every
program. The guard that *required* `use_aromatic_bonds` whenever
`use_dative_bonds` was set is deleted — its stated reason was that kekulizing a
metal complex fails on the aromatic rings bound to its metals, and that did not
reproduce: every realistic cage coordination motif tested by hand kekulized
under RDKit 2026.09.1, including metal-bound aromatic rings.

**What was NOT measured, and it is the residual risk.** ZINC250k kekulizes
1500/1500 with zero failures. `cage_organic`, `tpddb_glue` and `tpddb_protac`
were queued and the jobs were killed by memory pressure before reporting, so
their kekulization rates are unknown. RUN.md checklist step B4 kekulizes each corpus as a
cheap pre-flight before its first preprocess run, so a failure surfaces in
minutes rather than hours into a job.

---

## The prior structure

**Decided 2026-12-15: every prior trains on ZINC250k and nothing else. A
program becomes itself at the transfer step, never at the prior.** Three priors,
differing only in `max_n_nodes`, because that is a `SHAPE_KEY` and one
checkpoint cannot serve two caps:

| prior | experiment | `dataset_dir` | `max_n_nodes` | serves | transfers onto |
|---|---|---|---|---|---|
| small | `prior_small` | `zinc250k_n75` | **75** | molecular glue, surfactant, battery, the benchmark | `tpddb_glue`; Richard's cleaned SurfPro + SurfPro2; Batt-SLM |
| medium | `prior_medium` | `zinc250k_n150` | **150** | PROTAC | `tpddb_protac_combined` |
| large | `prior_large` | `zinc250k_n440` | **440** | coordination cage | `cage_organic`, then `cage_moc` |

**Three `dataset_dir`s for one corpus file.** The corpus lives once, at
`data/datasets/zinc250k/zinc250k.smi`; each prior names it as `smiles_file` and
writes its splits into its own directory. That is necessary rather than tidy: a
split set lives at `<dataset_dir>/split_<split_type>/` and `split_dir_for`
derives it from `dataset_dir` and `split_type` alone, so three caps under one
`dataset_dir` would each overwrite the last. It is caught rather than silent —
`max_n_nodes` is in `Workflow.SPLIT_IDENTITY_KEYS`, so the second run raises and
names the mismatch — and a separate directory per cap is exactly the remedy that
error recommends. `data/datasets/zinc250k_n75/SOURCES.md` carries this.

**`extra_dataset` is a list as of 2026-12-15**, and `prior_small` is why. A
prior and its task corpus must share one feature vocabulary or the checkpoint
cannot load into the task model; `prior_small` has three task corpora, and the
vocabulary is DERIVED by scanning all of them at preprocess time rather than
declared.

This paragraph justified the list by saying the surfactant corpus is the only one
whose `formal_charge` vocabulary carries -1 and +1. **Measured 2026-12-18, that
is false**: ZINC250k carries both, so the derived charge set is `[-1, 0, 1]` with
or without it. The list is still right for the first reason -- one derived
vocabulary across the prior and every task corpus -- and the scan is what
establishes which elements and charges are in it rather than assuming. Whether
the surfactant corpus widens that vocabulary, and so whether D1 is blocked on it,
is an open question; `AGENTS.md` § "The surfactant program" carries it.

This replaces five per-program priors. `AGENTS.md` § "The prior structure"
carries the same decision — that section was titled "The five program priors are
never shared with each other" and said the opposite of this one until
2026-12-15. It also supersedes the claim that battery and surfactant have no
transfer experiment: under this structure **both gain one**, because their
corpus is no longer the prior's.

Each cap keeps its whole task corpus with room to spare: the merged glue corpus
maxes at 71 against a cap of 75, the combined degrader corpus at 141 against
150, and `cage_organic` at 436 against 440. **The corpora are built with
`--max-heavy-atoms` set to the cap**, so anything above it is excluded by the
builder with the count in `PROVENANCE.json`, rather than silently inside a
preprocess run. For PROTAC that excludes **4 molecules** of 23,280; they are
real published degraders between 151 and 193 heavy atoms rather than extraction
artifacts, and excluding them is a stated cost.

**The benchmark is satisfied by this and it is not an accident.** PMO
standardizes on ZINC250k, and `benchmark_sample_efficiency` shares the small
prior's checkpoint. That stays legitimate precisely because the small prior
trains on ZINC250k alone and Batt-SLM and the surfactants enter only at transfer.

### What this costs, recorded rather than argued away

1. **ZINC250k maxes at 38 heavy atoms, and the transfers are long.** ZINC's
   median is 23. Glues are 34 — a 1.5× step, and the one case already proven to
   work. Degraders are 63 (2.7×). Cages are 180 (**7.8×**). A prior learns from
   its corpus above all *when to stop*, so the large prior will never emit
   anything above 38 atoms and must learn cage-scale assembly entirely from
   6,018 transfer examples. That is the failure mode already on record for the
   MCD prior, which terminated at ~59 atoms and made the cage transfer arm close
   to impossible. **The cage program is the one at risk here, and its
   `instructions.md` already says the honest outcome may be that the approach
   does not work.**

2. **The 1,298,401-molecule synthetic PROTAC library is no longer the PROTAC
   prior — it is part of the task corpus.** Settled 2026-12-15: PROTAC does
   **one** transfer, ZINC250k → a combined corpus holding the real degraders and
   the enumerated recombinations together, deduplicated on canonical SMILES. The
   rejected alternative was a second intermediate stage (ZINC250k → library →
   real), which costs a third training run.

   Two consequences, and the first is a loss. **This program no longer measures
   a synthetic-to-real domain shift**, because the model is never moved off the
   synthetic domain; MG's transfer pair is now the only one with a cleanly
   measured shift, and it becomes the cleaner demonstration of the transfer
   claim. The gain is that the 492 decomposed parents of the library — 2.30% of
   the real corpus — are no longer split across two training stages, and the
   real degraders are seen during transfer rather than only after it.

   **The active holdout now bites this corpus, and it did not before.** The
   synthetic library carried no target annotations, so it needed no filtering as
   a prior corpus; the combined corpus contains the annotated real degraders, so
   the holdout applies to it exactly as it applied to `tpddb_protac`. The
   synthetic rows stay unannotated and are unaffected.

   **Built 2026-12-15, and one number in it is unresolved.** 1,346,204 records in
   (25,989 real, 1,320,215 synthetic) and **1,326,504** out, 3 to 150 heavy
   atoms. All 23,276 real degraders survive, which is expected: real records are
   merged first and win the canonical-SMILES dedup, so a real molecule can only
   be lost to the size cap or the element vocabulary. 35 records were rejected
   outright (3 unparseable, 8 over the cap, 23 outside the element vocabulary,
   1 radical), which leaves **16,987 synthetic records collapsed as duplicates**
   — and *what they are duplicates of is not separated by this build*. They are
   either repeats within the library's own train/validation/test members or
   genuine real-synthetic overlap, and the two have different meanings:
   `AGENTS.md` has long asserted the corpora are "disjoint at the molecule
   level" because the generator drops any recombination identical to a real
   degrader, and that assertion is **untested against this release**.
   Distinguishing them costs one more full canonicalization pass over the
   library. Worth doing before the honesty paragraph in the manuscript is
   relied on; it does not block training, because either way the corpus is
   deduplicated.

   **It also moves the splitter cost.** `split_type: warhead_scaffold`
   decomposes the whole corpus to group it, and the corpus is now 1.3M molecules
   rather than 23,276 — tens of hours even through the interpreter pool, cached
   under `tools/splitter-cache/` and keyed by splitter model. That cost used to
   belong to `prior_medium` and has moved to `protac_transfer` with the library.

3. **Battery's reproduction fidelity is preserved as the control, not lost.**
   The source work trains its prior directly on Batt-SLM with no transfer stage
   anywhere in it, so reaching Batt-SLM by transfer from ZINC250k is a different
   procedure from the published one. The resolution is that
   `battery_transfer/jobs/scratch_control` **is** the published procedure —
   literally the job `battery_prior` was — so the funnel can be reported from
   the arm that reproduces the paper, with the transfer arm beside it as this
   project's own contribution. The same holds for surfactant.

   What battery does pay is the cap: `max_n_nodes` rises from 16 to 75 because
   the shared prior sets it. Batt-SLM's own criteria bound its molecules below
   17 heavy atoms, so the model's action space now extends far above anything in
   its corpus, and drift to larger molecules becomes a live reward-hacking route
   that `property_window` is the detector for.

4. **Every program pays for a wider node vocabulary.** `prior_small`'s feature
   scan is the union of ZINC250k, the glue corpus, Batt-SLM and the surfactants,
   so the action tensor is wider for each of the three task models than its own
   corpus needs — most starkly for battery, whose chemistry is eleven elements
   at under 17 heavy atoms. That is the price of one shared prior.

### Status

**Built in configuration as of 2026-12-15.** `check-experiments.py` reports
189 / 0 missing inputs / 0 silently inherited, and every one of the 189 is a
`split_dir` or corpus a preprocess job has not written yet rather than a
configuration defect. 192 tests pass and `check-manuscript.py` passes 32 of 32.

What changed on disk:

- `mg_prior` → **`prior_small`**, the only prior renamed, because it is the only
  one serving more than its own program. `prior_medium` and `prior_large` keep
  their names: each serves exactly one program, so the name is still accurate.
- `prior_medium` and `prior_large` repointed from `protac_enumerated` and
  `cage_organic` to `zinc250k_n150` and `zinc250k_n440`. Both switched to
  `bifunctional: false`, `triage_stack: drug_like` and a ZINC `property_window`,
  because their corpus is now drug-like — `prior_medium` also moved from
  `warhead_scaffold` to `scaffold`, since ZINC250k has no warheads to decompose.
- `prior_large`'s corpus and both of its arms became **`cage_transfer`**; the job
  that was `prior_cages` is now its `scratch_control`.
- `battery_prior` and `surfactant_prior` became **`battery_transfer`** and
  **`surfactant_transfer`** the same way, each gaining a `transfer_arm` beside
  the direct-training job that is now its control.
- `protac_transfer` repointed at `tpddb_protac_combined`, with
  `preprocess_tpddb` → `preprocess_combined`.

**Still blocked, and both are data rather than configuration.** The surfactant
corpus has not arrived, so `prior_small` cannot be built in its final form —
building it without that `extra_dataset` entry yields a checkpoint
`surfactant_transfer` cannot load, and the ~128-hour run would have to be
repeated. And the `cage_moc` corpus does not exist, so the metal-organic half of
the cage program is unreachable.
