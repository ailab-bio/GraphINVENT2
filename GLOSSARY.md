# GLOSSARY.md

The domain vocabulary of GraphINVENT2: what each word means *here*, not what it means in general.
**Drafted by an agent on 2026-10-29 and not verified by the maintainer.** Each entry gives a short
definition and then points at what specifies it (`CLAUDE.md` section, or `file:line`); nothing here
restates a spec table, threshold or measured number, so when the spec changes only the pointer rots.
Markers: `[AMBIGUOUS]` used in more than one sense; `[SPEC vs CODE]` `CLAUDE.md` and the code
disagree; `[UNVERIFIED]` inferred from one site. An unmarked entry is one I was confident of.

---

## Programs and corpora

**Program** — one of the five design domains the project runs end to end: PROTAC, molecular glue
(MG), battery solvent, coordination cage, surfactant. A program fixes its task corpora, its `max_n_nodes`, its triage stack and its
starting-checkpoint convention. It does **not** fix its prior: since 2026-12-15 all three priors
train on ZINC250k and MG, battery and surfactant share one of them. A documentation and directory-naming concept, not a config key.
`[AMBIGUOUS]` also used in the ordinary sense of "this running program" at
`src/graphinvent/Workflow.py:2138`.
→ CLAUDE.md § What one experiment is

**PROTAC** — a bifunctional degrader: one end binds the target protein, the other recruits an E3
ubiquitin ligase, joined by a linker. Corpora `tpddb_protac` and `tpddb_protac_combined`.
→ CLAUDE.md § Component-level metrics, for bifunctional molecules

**Molecular glue (MG)** — a small, monovalent degrader that induces a ternary complex without a
PROTAC's two-ligand architecture. Treated as drug-like throughout: no decomposition, SA score at the
whole-molecule level, no RetroTAC.
→ CLAUDE.md § Core metrics (the `sa_score_*` row)

**Battery solvent** — the electrolyte-solvent program, reconstructing a published
generate-then-verify workflow. No protein, no target axis, no activity label; its objective is
molecular properties alone.
→ `experiments/battery_goal_directed/instructions.md`

**Surfactant** — the amphiphile program, added 2026-12-14. Optimized toward an in-house pCMC model.
The only program whose corpus is expected to carry charged head groups, so the only one whose
`formal_charge` vocabulary should contain −1 and +1.
→ CLAUDE.md § The surfactant program

**Base corpus / task corpus** — the pair a transfer experiment spans: the corpus the prior is
trained on, and the domain corpus it is fine-tuned onto. **Since 2026-12-15 the base corpus is
`zinc250k` for every program**, at one of three `max_n_nodes` caps, and the task corpus is what
differs: `tpddb_protac_combined`, `tpddb_glue`, `battslm`, the surfactant corpus, `cage_organic`.
"Smaller" no longer holds in general — PROTAC's task corpus is five times the prior's.
→ CLAUDE.md § What one experiment is

**TPDdb / TPD-DB** — the targeted-protein-degradation database, the only bioactivity source wired
into this repository. Supplies the degrader and glue molecule corpora
(`scripts/tpddb-create-dataset.py`) and the activity and annotation labels
(`scripts/tpddb-activity-labels.py`). Spelled both ways in the repo.
→ `scripts/tpddb-activity-labels.py:1-55`

**`protac_enumerated`** — the synthetic PROTAC library built by recombining fragments of decomposed
real degraders. **No longer a corpus of its own as of 2026-12-15**: it is read straight out of the
PROTAC-Splitter Zenodo archive and merged with the real degraders into `tpddb_protac_combined`, which
is what the single PROTAC transfer stage trains on. `data/datasets/protac_enumerated/` now holds only
`curated_parts.csv`.
→ CLAUDE.md § What one experiment is (the honesty requirement on PROTAC's pair)

**Batt-SLM** — the published battery solvent-like corpus. `data/datasets/battslm/` is the version
this repo rebuilds while re-checking it against the published selection criteria rather than
trusting it.
→ `scripts/battslm-create-dataset.py`

**Batt-P30K** — the DFT-labeled battery subset, source of the dipole condition label. Built as a
two-file pair: a `.smi` carrying only the condition column, and a `_metadata.tsv` carrying all the
labels, because a preprocess job asserts exactly `condition_dim` property columns.
→ `scripts/battp30k-create-dataset.py`

**F/P-holdout** — the fluorine/phosphorus reference set (`KBS-FP-174.smi`) that Batt-SLM's published
Tanimoto selection criterion is stated against. Nothing to do with the active holdout.
→ `scripts/battslm-create-dataset.py:69,141-144`

**`dev_*` dataset (development set)** — the small committed corpora (`dev_zinc`, `dev_protac`,
`dev_glue` and their `_props` / `_classes` variants) used for tutorials, smoke tests and local
iteration. Too small for distribution-matching metrics.
→ CLAUDE.md § Unconditional only (the closing note on development-set FCD)

**Letter-grade table (`*_grades.tsv`)** — the activity rows whose endpoint is a letter grade rather
than a number, written to a second file as ordered intervals for an interval-censored fit.
`[UNVERIFIED]` I read the writer's docstring and found no consumer.
→ `scripts/tpddb-activity-labels.py:36-42`

---

## Jobs and experiments

**Job** — one invocation of `submit.py` against one job directory. Self-contained: its own
`config.yaml`, `run.sbatch`, `results/`, `checkpoints/`, `logs/`.
→ CLAUDE.md § Experiments

**Experiment** — one trained model, or one optimization campaign, plus everything needed to evaluate
it. Filters, decomposition and analysis are not experiments; baselines are arms of the experiment
they baseline.
→ CLAUDE.md § What one experiment is

**Job type** — the five accepted values of `job_type`: `preprocess`, `unconditional`, `conditional`,
`goal_directed`, `generate`. No aliases; a sixth value raises.
`[SPEC vs CODE]` CLAUDE.md calls these "the five dispatch keys in `main.py` and the five evaluation
functions in `src/metrics/_run.py`". `src/graphinvent/main.py:37-50` dispatches `preprocess` through
an `if` and the other four through a dict, and `_run.py` defines four public evaluation entry points
(`evaluate_generation`, `evaluate_goal_directed`, `evaluate_training`, `evaluate_model_scoring`).
→ CLAUDE.md § Job types; `src/graphinvent/parameters/config.py:29`

**Arm** — one of the jobs whose comparison *is* an experiment's claim: `transfer_arm` against
`scratch_control`, or a generative campaign against its baselines. `[AMBIGUOUS]` used both for "a
treatment arm of this experiment" and for "a baseline arm mirroring it from another experiment".
→ CLAUDE.md § What one experiment is

**Prior** — `[AMBIGUOUS]` three senses. (1) A prior EXPERIMENT: unconditional training on the base
corpus. **There are three of these and not one per program, since 2026-12-15**: `prior_small`
(cap 75, shared by molecular glues, battery solvents, surfactants and the benchmark),
`protac_prior` (cap 150) and `cage_prior` (cap 440), all on `zinc250k`. The `<program>_prior`
naming survives only where the prior serves that one program. (2) The checkpoint a downstream job starts from, via `resume_from` or
`pretrained_model_path`. (3) In the RL loop, the frozen copy of the starting model that anchors the
augmented likelihood — which is periodically *replaced* by the best agent, so it is not fixed across
a campaign.
→ CLAUDE.md § What one experiment is; `src/graphinvent/Workflow.py:70-74`

**Transfer learning** — `unconditional` with `resume_from` set. Not a job type.
→ CLAUDE.md § Job types (first note)

**`scratch_control`** — the from-scratch arm trained on the task corpus alone, against which the
transfer arm is read. `[AMBIGUOUS]` "control" also names `control_job_dir` (the key pointing a
transfer arm at it) and, in the battery source work, a chemical-space *control dataset*.
→ `config/defaults.yaml` (`control_job_dir`); CLAUDE.md § Status (PubChem-120K)

**Seed** — a scalar `seed` fixing all RNG sources for one job. What it controls differs by job type:
in `goal_directed` it controls the optimization trajectory itself, so each seed is its own job.
`[SPEC vs CODE]` CLAUDE.md § Reporting conventions says that for a `generate` job "one job runs the
seed list and reports the spread across them", and `scripts/aggregate-seeds.py:13-19` repeats it.
There is no seed-list key — `config/defaults.yaml:30` is a scalar — and every shipped experiment has
three separate per-seed generate jobs (`generate_prior`, `generate_prior_seed2`,
`generate_prior_seed3`), each with its own `seed:`.
→ CLAUDE.md § Reporting conventions; `experiments/protac_prior/jobs/generate_prior*/config.yaml:15`

**Sampling job** — the terminal `generate` job of an experiment, from the final checkpoint or the
best agent. It is what the reported metrics are computed on; a training job's metrics are never the
table, because generating a sample during training would double its cost.
→ CLAUDE.md § Job types (last note)

**Behavior-selecting key** — a config key whose *value* selects a code path, and which therefore
validates against the implemented set and raises naming both the key and that set. Never falls
through to a default.
→ CLAUDE.md § Behavior-selecting keys

---

## Data and splits

**Split set** — the train/validation/test triple identified by (`split_type`, `seed`, `train_frac`,
`valid_frac`) and stored in `data/datasets/<name>/split_<type>/`. Belongs to the dataset, not to a
job, and is reused by every experiment on that dataset.
→ CLAUDE.md § Data splits

**`split_type`** — the grouping strategy: `scaffold`, `warhead_scaffold`, `random`, `custom`
(`custom` raises). `[SPEC vs CODE]` `config/defaults.yaml:41` comments the key as
`# scaffold | random | custom`, omitting `warhead_scaffold`, which the code accepts and which three
shipped experiments declare — and CLAUDE.md § Configuration says a comment contradicting the code is
a bug.
→ `src/graphinvent/parameters/config.py:37`; CLAUDE.md § Data splits

**`warhead_scaffold` split** — grouping by the Bemis-Murcko scaffold of the decomposed target-binding
component rather than of the whole molecule. Mandated for bifunctional corpora, because a
whole-PROTAC scaffold is nearly unique per compound and the split otherwise degenerates into a
random one.
→ CLAUDE.md § Data splits; `src/graphinvent/DataProcessor.py:256-330`

**Molecule-level splitting** — splitting the SMILES file *before* subgraph decomposition. A split
applied afterward would scatter subgraphs of one molecule across train, validation and test, and
every reported number would be leakage.
→ CLAUDE.md § Data splits

**Subgraph** — one row of the HDF5: the partially built graph at one construction step, with its
target action. Preprocessing emits one per construction action per molecule, which is why dataset
size and epoch time grow superlinearly with molecule size.
→ CLAUDE.md § Architecture notes

**`preprocessing.yaml`** — the per-split-set record of strategy, seed, fractions and resulting
counts. A preprocess job whose split parameters differ from the ones recorded there raises; there is
no force-resplit flag.
→ CLAUDE.md § Data splits; `src/graphinvent/Workflow.py:668-710`

**Active holdout** — the rule that known actives against a program's selected targets are removed
from every training set built from labeled data, so that rediscovery means something. Held out by
*activity annotation* (a numeric endpoint above threshold), never by target annotation — which would
strip the conditional panel of its positives. The holdout set is kept and scored by structural match,
never by oracle score, since the oracle was fitted on data that includes it.
→ CLAUDE.md § The active holdout

**Holdout** — `[AMBIGUOUS]` at least four senses: the active holdout above; the *rediscovery* holdout
set; the battery **F/P-holdout**, a published reference set used in a similarity criterion; and the
ordinary statistical sense of a held-out split, fold or target.
→ CLAUDE.md § The active holdout; `scripts/battslm-create-dataset.py:149-183`

**Novelty reference / lineage** — the corpora novelty is measured against: every training split in
the checkpoint's lineage, walked back through `resume_from` / `pretrained_model_path`, not just the
task corpus. A lineage that cannot be read raises rather than being guessed at.
→ `src/metrics/_run.py:133-152`; `src/graphinvent/parameters/config.py:506-545`

---

## Model and generation

**GGNN** — the gated graph neural network mapping a partially built molecular graph to action
logits. The only model architecture here.
→ CLAUDE.md § Architecture notes

**Action / action probabilities** — generation is autoregressive over three action kinds: `add`
(append an atom and bond it), `connect` (bond two atoms already present), `terminate`. The model
emits one flat distribution over all of them, split in code into `f_add`, `f_conn`, `f_term`.
→ `src/graphinvent/GraphGenerator.py:1-16,620-703`

**`max_n_nodes`** — the heavy-atom cap on a graph, set from the data rather than chosen: **the TASK
corpus's maximum plus headroom since 2026-12-15**, which retired the 99th-percentile rule when
sparse storage removed the reason for it. Three values are in use — 75, 150 and 440 — and every
experiment in a program carries its program's, because this is a `SHAPE_KEY` read back from the
checkpoint. The config key is `max_n_nodes`. CLAUDE.md
called it `max_nodes` throughout until 2026-10-29, when the spec was corrected to the real key;
`max_nodes` survives only as a local variable in the preprocess figure function.
→ CLAUDE.md § Hyperparameters; `src/metrics/_figures.py:87`

**Conditioning** — generating with a property value or class label supplied as an input. Selected by
the `conditioning` block plus `condition_dim > 0`; a `conditional` job additionally requires a
`condition_vector` dataset in the HDF5, and both are checked up front.
→ CLAUDE.md § Job types

**`condition_vector`** — the per-subgraph float32 condition tensor in the HDF5, built
**positionally** from the property columns of the SMILES file. A transposed
`conditioning.properties` declaration conditions on one property and reports it as another, and both
orderings write a byte-identical HDF5.
→ CLAUDE.md § Behavior-selecting keys (last paragraph)

**Virtual node (seed node)** — the only implemented conditioning mechanism (`condition_type:
virtual_node`): the condition is encoded by a two-layer `ConditionEncoder` into a virtual node
prepended to the graph, which messages every real node each round and is stripped before readout.
The condition embedding is *also* concatenated to the graph embedding, which is what makes the first
action on an empty graph conditionable.
→ CLAUDE.md § Architecture notes; `src/graphinvent/gnn/ConditionEncoder.py`

**`condition_classes`** — the list of one-hot column names declaring that the condition is a
categorical panel rather than a property value. The only thing that can tell a class column from a
property that happens to take the values 0 and 1, and it selects between the two disjoint
conditional metric sets.
→ CLAUDE.md § Conditional, categorical labels; `config/defaults.yaml` (`condition_classes`)

**Class panel** — the set of classes a categorical conditional model is trained and evaluated over
at once; `conditioning.properties` *is* the class-to-index mapping, positionally, so a permuted list
conditions on one class and reports it as another.
`[SPEC vs CODE]` the panels in `experiments/protac_conditional/experiment.yaml` and
`experiments/mg_conditional/experiment.yaml` are not the target trios CLAUDE.md § What one experiment
is selects; CLAUDE.md § Status already records this as a known gap.
→ CLAUDE.md § Conditional, categorical labels

**`condition_dropout`** — the fraction of *training* examples whose condition vector is zeroed. Not a
regularizer: it makes the all-zeros vector a legitimate "unspecified" input, which is what makes the
unconditional baseline a real measurement rather than a probe outside the training distribution.
Validation keeps its conditions.
→ CLAUDE.md § Conditional, categorical labels; `config/defaults.yaml` (`condition_dropout`)

---

## Oracles and rewards

**Oracle** — anything that scores molecules during goal-directed generation. Reports a *native*
quantity from `predict`, which the base class converts to a bounded desirability via a transform and
a direction; `type` (`sklearn` | `python` | `vina`) selects the class. `[AMBIGUOUS]` the word also
covers the built-in property scorers (QED, `target_size=`, `logp_target=`), wrapped as
`_BuiltinOracle` and not user models, and the separately configured `evaluation_oracle`.
→ `src/oracles/_base.py:11-50`; `src/oracles/_factory.py:15-20`

**Surrogate** — a model the user fits on their own assay data and names in the config, rather than a
curated third-party oracle. `scripts/train-surrogate.py` produces one in the format `SklearnOracle`
loads.
→ `src/oracles/_surrogate.py:1-21`

**Pooled ensemble** — one surrogate per property per program, fitted across every target at once over
a fingerprint plus one-hot POI, E3 ligase and cell line, with the target selected at scoring time
rather than baked into the artifact. Pooling is what makes the fit possible at all at these data
volumes, and the POI one-hot is only informative because the model sees more than one POI.
→ CLAUDE.md § Goal-directed only

**Optimization surrogate / evaluation surrogate** — `[SPEC vs CODE]` and `[AMBIGUOUS]`.
`src/metrics/_baselines.py:30-35` documents the older design: an *optimization* surrogate fitted on
train+validation supplying the reward, an *evaluation* surrogate refitted on all data, and the gap
between them on optimized molecules read as exploitation. CLAUDE.md § Goal-directed only now says
the oracle is "one pooled ensemble, not a pair" and that the detector is fold disagreement instead.
Both readings are live on disk: `surrogate_*_optimization/` and `surrogate_*_evaluation/` both
exist, and `experiments/protac_selectivity/experiment.yaml` declares an `evaluation_oracle` from the
latter.
→ CLAUDE.md § Goal-directed only; `src/metrics/_baselines.py:20-55`

**Surrogate model class** — a **random forest**, always.
`scripts/train-surrogate.py` imports and fits only `RandomForestClassifier` /
`RandomForestRegressor`; there is no `--model` flag and no XGBoost path anywhere in `src/` or
`scripts/`. CLAUDE.md specified "an XGBoost" until 2026-10-29 and no surrogate had ever been one;
the spec now names the forest. The `xgboost` in `_components.py` and `_retrotac.py` is
PROTAC-Splitter's own edge classifier, in its own virtual environment, and unrelated. The
featurization half of the old spec sentence was always accurate.
→ `scripts/train-surrogate.py:40,1198`

**`assay_context`** — the fixed categorical values an oracle supplies at scoring time for columns the
model was fitted on but a generated molecule cannot have (POI, cell line, ligase). A pooled fit whose
POI is not named is refused rather than defaulted to the modal training target. Its `unspecified`
value is one the model is deliberately trained on, by row duplication, so that scoring without an
assay context is a prediction rather than an extrapolation.
→ `src/oracles/_surrogate.py:200-240`; `scripts/train-surrogate.py` (`--augment-unspecified`)

**Transform / direction** — the mapping from an oracle's native value to a [0,1] desirability
(`clipped_linear`, `sigmoid`, `step`, or identity), and whether the quantity is maximized or
minimized. `minimize` expresses an anti-target, which is how a selectivity objective is built from
two oracles over the same kind of quantity.
→ `src/oracles/_transform.py:29-120`

**`score_components` / `score_type`** — the named quantities making up the objective, and how they
combine: `continuous` ignores the thresholds, `binary` scores 1 only if all are met. Both
behavior-selecting.
→ CLAUDE.md § Behavior-selecting keys; `config/defaults.yaml` (`score_components`)

**Composite score** — the aggregated objective the policy is actually trained on. Every
budget-indexed metric integrates this and not any single component, because a multi-component
geometric mean is zeroed by one failed component and a curve over one part describes something the
model was not optimizing.
→ CLAUDE.md § Goal-directed only

**Oracle call** — one *unique* molecule submitted to the objective, deduplicated on canonical SMILES
by `CachedOracle`. Counted as the **max** over the objective's oracles, not their sum, so a
six-component objective is not six times more expensive than a one-component one. Cache hits are
free, and the per-job oracle call log is the authoritative record of the budget. The scoring that
draws the reporting sample from each budget checkpoint is explicitly *unmetered*.
→ CLAUDE.md § Goal-directed only; `src/graphinvent/ScoringFunction.py:321-359`;
`src/oracles/_cache.py:36-58`

**Best agent / BASF / BAR loss** — the highest-scoring agent copy seen so far, updated on its own
cadence (`rl_best_agent_every`) and mixed into the loss with weight `alpha`. CLAUDE.md names the
loss **BAR**; the code names the model **BASF** ("best agent so far") and the loss "augmented
log-likelihood". Same mechanism, two vocabularies, worth knowing when grepping.
→ CLAUDE.md § Hyperparameters; `src/graphinvent/Workflow.py:70-74,1567`

**Reward hacking** — an agent exploiting a cheap oracle's blind spots rather than producing the
chemistry the oracle stands for. Detected by diversity collapse in the top-scoring set and, for a
*regression* reward, by across-fold disagreement; for a *classifier* reward fold spread measures
proximity to the decision boundary instead, so there the detector is the applicability-domain rate.
→ CLAUDE.md § Goal-directed only

**Applicability domain** — the region of chemical space a surrogate was fitted in.
`top100_outside_domain_rate` is the fraction of the top 100 whose maximum ECFP4 Tanimoto to the
surrogate's training set falls below a declared floor. Note the reference set is the *surrogate's*
training data, not the generative model's.
→ CLAUDE.md § Goal-directed only; `src/metrics/_baselines.py:57-80`

**Uncertainty modulation** — damping the reward (score modulation) or the per-molecule gradient
weight (loss modulation) by the surrogate's predictive spread, configured under
`uncertainty_modulation`. `[UNVERIFIED]` the module is thoroughly documented, but I found no
experiment declaring the block and CLAUDE.md does not mention it at all.
→ `src/oracles/_uncertainty.py:1-45`

**S7 / `S_f,3`** — the battery program's published multi-component objective, and its
element-exclusion term. `[UNVERIFIED]` named in a config as a blocked `score_components` entry; I
found no implementation.
→ `experiments/battery_goal_directed/jobs/rl_nonf_lowdc/config.yaml:17-19`

---

## Evaluation

**Funnel** — `[AMBIGUOUS]` three distinct things. (1) The **V.U.N. funnel**: validity, then
uniqueness, then novelty, each computed on the previous stage's survivors and reported both as a
conditional rate and as a fraction of N. (2) The **triage** stage rates, which compose the same way.
(3) The battery program's **posterior verification funnel**, a published multi-stage attrition table,
which has a job literally named `funnel` of `job_type: generate`.
→ CLAUDE.md § Reporting conventions, § The triage stack;
`experiments/battery_goal_directed/jobs/funnel/config.yaml`

**Validity** — parsed and sanitized by RDKit *without repair*; a molecule that only parses after
valence or charge fixing is invalid. The generated list is truncated to exactly `n_samples` first,
with `validity_n_generated_raw` recording what the generator actually produced, because batches
over-produce and an untruncated denominator puts validity above 1.0.
→ CLAUDE.md § Reporting conventions

**Novelty** — unique valid molecules absent from every training split in the checkpoint's lineage,
over unique valid. Both sides canonicalized identically and at the level of chemistry the model can
express: with `use_chirality: false` a flat generated molecule compared isomerically against a
stereo-bearing reference would always look novel.
→ CLAUDE.md § Core metrics; `src/metrics/_run.py:154-165`

**`near_duplicate_rate`** — the fraction of unique valid molecules whose maximum ECFP4 Tanimoto to a
training molecule exceeds a fixed threshold. Exists because binary novelty counts a one-methyl
difference as novel; high novelty with a high near-duplicate rate is memorization.
→ CLAUDE.md § Core metrics; `src/metrics/_core.py:25`

**Triage stack** — the ordered gate sequence the `_filtered` metrics are computed through, selected
by name via `triage_stack` (`drug_like`, `bifunctional`, `battery_solvent`) rather than derived from
the `bifunctional` boolean, which has no third value.
The battery stack deliberately has no `structural_alerts` stage: MCF/PAINS reject the acyclic
acetals the campaign searches for and 7 of 15 reference solvents, and the published funnel has no
such stage. CLAUDE.md listed one until 2026-10-29 and the spec now carries the code's measured
reason. Two later battery stages raise `MissingStage` rather than being skipped.
→ `src/metrics/_filters.py:209-270`; `src/graphinvent/parameters/config.py:58`

**`_filtered` metric** — every sample metric recomputed over the triage survivors, with the
denominator still `n_samples`. Reported alongside the unfiltered number, never instead of it: the
unfiltered set says what the model produces, the filtered set what survives triage. Model properties
(`nll_*`, `uc_jsd`, `delta_nll`, efficiency) have no filtered twin.
→ CLAUDE.md § Reporting conventions

**`property_window_rate`** — the fraction of unique valid molecules whose every named property falls
inside its declared window. One parameterized metric rather than a family of per-domain ones; its
registry is nine RDKit descriptors and it raises on anything else. Replaced the ill-posed
`bRo5_pass_rate`.
→ CLAUDE.md § Core metrics; `src/metrics/_properties.py:103`, `src/metrics/_filters.py:146-205`

**Supporting field** — a key named `<metric>_<field>` recording a denominator, a threshold or a
parameter its metric was computed with. A supporting field is not a metric and nothing is ranked on
one.
→ CLAUDE.md § Reporting conventions

**`unavailable` block** — the `metrics.json` section giving every null metric a human-readable reason
and a category, so a reader can tell "undefined for this run" from "the computation returned
nothing".
Six categories. CLAUDE.md fixed the set at four until 2026-10-29, while
`src/metrics/_json.py:60-67` defined and used six; the spec now lists `not_configured` and
`undefined_for_this_run` too. The second is the fallback for a computation that ran and returned
nothing, which used to be labeled `not_implemented` and so reported well-tested metrics as
unwritten.
→ CLAUDE.md § The metrics.json envelope; `src/metrics/_json.py:41-67`

**Unconditional baseline** — the same model sampled the same way with no condition set, which for a
one-hot condition is the all-zeros vector. Every conditional metric is reported against it, because
nothing else separates conditioning from the base rate of the corpus.
→ CLAUDE.md § Reporting conventions

**`baseline_lookup_`** — the retrieval ceiling: the training molecules carrying the requested label,
sampled to the same N per class under the job's seed. A conditional model cannot beat it on
`class_match_*` by construction, so the comparison that matters against it is novelty.
→ CLAUDE.md § Conditional, categorical labels

**`baseline_posthoc_`** — the unconditional model sampled the same way, then reranked per class by
similarity to that class's training molecules and cut to the same N. The baseline that can *falsify*
the conditional claim; needs `baseline_results_dir` set, or its keys are an explicit null and the
conditional numbers can be reported but not falsified.
→ CLAUDE.md § Conditional, categorical labels

**Macro-average** — the per-panel average of per-class values, as opposed to pooling molecules. Used
for every categorical conditional metric, because a class panel is never balanced and a
micro-average reports the largest class's number under the panel's name.
→ CLAUDE.md § Conditional, categorical labels

**Component-level metric** — a metric recomputed over the decomposed target-binding component rather
than the whole molecule, gated by `bifunctional: true`. Whole-molecule statistics for a PROTAC are
dominated by the linker, the least informative part.
→ CLAUDE.md § Component-level metrics; `src/metrics/_components.py:1-22`

**Decomposition / PROTAC-Splitter** — splitting a bifunctional molecule into its `poi`, `linker` and
`e3` fragments. Runs in its own interpreter because its pickled model needs an older xgboost than
this project; results are cached on disk keyed by splitter model and canonical SMILES.
→ `src/metrics/_components.py:262-285`; `tools/README.md` § PROTAC-Splitter

**Splitter model (`adaptive` / `xgboost`)** — the two decomposition models. `adaptive` is primary for
every cluster and final run; `xgboost` is for development iteration and the sensitivity pass.
Neither is ground truth, so their agreement is a **concordance** and not an accuracy, and it bounds
how much confidence any absolute component-level number deserves.
→ CLAUDE.md § Component-level metrics (the splitter policy); `src/metrics/_components.py:46-66`

**Two denominators** — `split_success_rate` (did the splitter return three fragments) and
`warhead_usable_rate` (did the target-binding fragment survive capping and canonicalization) are
separate stages whose product is the end-to-end rate. They fail for unrelated reasons, which is why
one combined rate was wrong; `split_status_counts` breaks the second down over a fixed status
vocabulary.
→ CLAUDE.md § Component-level metrics; `src/metrics/_components.py:146-153`

**Attachment point / capping** — the `[*:n]` dummy atoms marking where a fragment was cut, and
replacing them with hydrogen before anything is computed. Fingerprinting an uncapped fragment
compares a molecule carrying extra atoms against reference ligands that have none.
→ CLAUDE.md § Component-level metrics; `src/metrics/_components.py:201-213,420-458`

**`warhead_representation`** — which reading of "the warhead" a number used: `parent_warhead` (the
default, capped with hydrogen — the ligand as it exists off the degrader) or `attachment_aware` (the
dummy kept, so one ligand cut at two positions counts as two warheads). Every `warhead_*` number
depends on it.
→ `src/metrics/_components.py:82-92`

**`e3_recognizable_rate`** — the fraction of usable splits whose predicted E3 fragment contains a
recognized E3-binder core as an **exact substructure**. A validity check on the decomposition, not a
diversity analysis, and deliberately not a similarity threshold: an E3 family is defined by a
pharmacophore that is present or absent.
→ CLAUDE.md § Component-level metrics; `tools/data/e3_binder_cores.smarts`

**Component subsample** — component metrics are computed over at most a fixed number of unique valid
molecules drawn under the job's own seed, because decomposition costs seconds per molecule. The size
and seed are reported, since a rate over a subsample is a different number from a rate over the
sample.
→ CLAUDE.md § Component-level metrics; `src/metrics/_components.py:95-100`

**`epochs_to_match`** — the first epoch at which a transfer arm's validation loss reaches the
control's final validation loss. `[SPEC vs CODE]` the code emits it, plus
`epochs_to_match_target_loss` and `epochs_to_match_control_epochs`, and its docstring calls it "the
transfer claim's whole content"; CLAUDE.md § Reporting conventions says key names are exactly as
tabulated with four named exceptions, and this key is in no table and under none of the four.
→ `src/metrics/_run.py:1252-1316`

**Virtual screening baseline** — not a job type: a script that draws uniformly at random from a
declared library and scores through the same `CachedOracle` the RL job uses, at matched oracle,
budget and seeds. The `vs_*` keys are computed from its output file. At minimum the library is a
matched-size random sample from the train and validation splits.
→ CLAUDE.md § What one experiment is; `scripts/screen-library.py:1-22`

**RetroTAC** — route-derived synthesizability for the **whole** PROTAC, replacing SA score at that
level only. Not clipped to [0, 1]: a value outside it means the molecule is far from the model's
training distribution, not that something is broken.
→ `src/metrics/_retrotac.py:1-30`; `tools/README.md` § RetroTAC

**FCD (Fréchet ChemNet Distance)** — the distribution-match distance between a generated set and the
test split, and the headline unconditional number because V.U.N. saturates on modern models. Below a
minimum count of unique valid molecules on each side it is not a noisy estimate of the same quantity
but a different and much larger one, so it goes to `unavailable` instead.
→ CLAUDE.md § Unconditional only

**UC-JSD** — the uniformity-completeness Jensen-Shannon divergence between the per-action
likelihoods of the validation set, the training set and a generated sample. Small when a model has
learned the distribution rather than memorized it.
→ `src/metrics/_likelihood.py:16-40`

---

**PMO (Practical Molecular Optimization)** — the sample-efficiency benchmark of Gao et al. (2022,
arXiv:2206.12411): a fixed budget of 10,000 oracle calls, scored by area under the top-10 mean
against calls spent. `benchmark_sample_efficiency` follows its protocol, and `oracle_budget` and
`auc_top10` are those two quantities in this repository's vocabulary.
→ CLAUDE.md § The external baseline

**GuacaMol** — the benchmark suite of Brown et al. (2019), two of whose goal-directed objectives are
used as benchmark tasks. Its objectives need no trained model, so they are exactly reproducible; it
runs in its own interpreter because it requires `rdkit-pypi`, a different RDKit distribution from
this project's.
→ `tools/README.md` § GuacaMol

**MPO task** — a GuacaMol multi-property objective: several terms combined into one score. The
combination is taken **upstream**, by GuacaMol, so the task arrives as a single oracle rather than as
several `score_components` — Deco Hop is an arithmetic mean while `score_type: continuous`
multiplies, and handing over its terms would compute a different number under the same name.
→ CLAUDE.md § The external baseline

## Statistics and fitting

**Group kind** — what a grouped split or grouped k-fold holds out: `scaffold`, `warhead_scaffold`,
`poi`, `compound`, `series`. Each estimates a **different** quantity and is labeled with which,
because two estimates grouped differently are not estimates of the same thing. `poi` holds out a
whole protein (the error for a target never seen, honest and pessimistic because the one-hot is then
all zeros); `series` holds out one source publication and is the strictest split these data support.
→ `scripts/train-surrogate.py:216,495-508`

**Out-of-fold prediction** — the prediction for a row from the fold model that did not see that
row's group. The only honest basis for choosing a score threshold: the all-rows refit scores its own
training molecules near 0 and 1, so a threshold read off it is a threshold on memorization.
→ `scripts/train-surrogate.py:706-712`

**Fold models** — the per-fold fits kept inside the pickle, supplying an oracle's per-molecule
across-fold disagreement. Disagreement between models fitted on *different data* is evidence of
extrapolation; the spread across one forest's trees is not.
→ `scripts/train-surrogate.py` (`--cv`, `--no-store-folds` help text)

**Label noise floor / R² ceiling** — the pooled within-compound standard deviation across replicate
measurements, and the maximum R² it allows. An R² is reported against that ceiling and not against
1.0. The replicate key must identify compound **and** target, or a real between-protein difference is
counted as assay noise. A *negative* ceiling — replicate disagreement exceeding the label's total
spread — means the label carries no reproducible signal and is a data problem, not a modeling one.
→ `scripts/train-surrogate.py:219-255`; CLAUDE.md § Status (the MG pooled entry)

**`r2_train_mean` vs `r2_test_mean`** — variance explained against predicting the *training* mean
(what a model at fit time could actually do, and the stated kill criterion) versus against the test
mean (which no model can know). They differ, so naming either one "the" held-out R² misreports
whichever criterion is being applied.
→ `scripts/train-surrogate.py:258-293`

**Clustered vs iid resampling** — bootstrapping whole compounds (or whole publications) rather than
individual rows. One compound supplies several rows, and an iid resample treats correlated rows as
independent evidence, narrowing the interval in exactly the direction the decision depends on.
→ `scripts/train-surrogate.py:295-325,511-540`

**Unit of observation** — what a reported number is actually computed over: rows, compounds,
publications, molecules, or seeds. For the MG selectivity label the only supported unit is the
publication, and per-molecule figures from it are not estimates of anything.
→ CLAUDE.md § Status (the MG chemotype classifier entry)

**Descriptors-only ablation** — refitting on the physicochemical descriptors and assay indicators
without the fingerprint, to test whether a fit read chemistry or only size and polarity. Never used
as a reward.
→ `scripts/train-surrogate.py` (`--features` help text)

**`target_symbol_map.tsv`** — the curated free-text-to-canonical-symbol map for protein targets,
resolving alias families, mutants and composite annotations. Both label selection and fold grouping
resolve through it, and an unmapped string raises. Cell lines are only lowercased and the E3 ligase
column is not normalized at all.
→ `data/surrogates/target_symbol_map.tsv`; `scripts/train-surrogate.py:327-440`

**Selectivity** — `[AMBIGUOUS]` three different quantities. (1) `class_selectivity_margin`, a
conditional metric: on-class minus off-class maximum Tanimoto. (2) `protac_selectivity`, the
experiment optimizing a predicted SMARCA2-minus-SMARCA4 margin. (3) The MG **chemotype**-selectivity
label, which is an *annotation* — whether a molecule is reported against only one protein — and not a
measurement of anything.
→ CLAUDE.md § Conditional, categorical labels; CLAUDE.md § What one experiment is;
`scripts/tpddb-activity-labels.py:44-52`

---

## Chemistry

**Edge feature** — one channel of the bond vocabulary, and therefore one slice of the stored edge
tensor. There are **four** and they are the same four for every program: single, double, triple,
dative. The count is `n_edge_features` and it is derived, not configured — it is the length of
`bondtype_to_int`, which `use_aromatic_bonds` and `use_dative_bonds` decide between them.
→ CLAUDE.md § The edge vocabulary

**Dative bond** — a bond in which both electrons come from one atom, which in coordination chemistry
is the ligand donor, and which RDKit represents as `BondType.DATIVE`. **Directional**: it contributes
to the valence of the atom it points *at* and not to the one it leaves, so a bond rebuilt backwards
sanitizes cleanly and is a different molecule. The direction is not in the stored graph, because the
edge tensor is symmetric, so `graph_to_mol` restores it by pointing the bond at the metal — raising
in preprocessing when neither atom or both are acceptors, and counting the molecule invalid in
generation. `use_dative_bonds` is **true by default for every program since 2026-12-15**, including
the four that contain no metals, because it is a `SHAPE_KEY`: a prior trained without it can never be
fine-tuned onto a corpus that needs it.
→ CLAUDE.md § The edge vocabulary; `src/graphinvent/util.py::orient_dative_bond`

**Kekulization** — rewriting an aromatic ring as alternating single and double bonds. Preprocessing
does this to **every** molecule, because `use_aromatic_bonds` is false by default and the vocabulary
has no aromatic channel to store the bond in. A molecule RDKit cannot kekulize raises, naming the
molecule. Run the pre-flight in `RUN.md` step B4 before preprocessing a new corpus.
→ `src/graphinvent/MolecularGraph.py::PreprocessingGraph._kekulize`

**Degrader** — a molecule that works by inducing degradation of a target protein rather than by
inhibiting it. Covers both PROTACs and molecular glues.

**Amphiphile / surfactant** — a molecule with a polar head group and an apolar tail, which is what
makes it adsorb at an interface and self-assemble into micelles. The two words are used
interchangeably here. Note that this is a *structural* property the repository does not currently
compute: the `amphiphilicity` stage of the surfactant triage stack raises `MissingStage` because
choosing a minimum chain length and a head-group set is a scientific decision.
→ `src/metrics/_filters.py` (`_SURFACTANT_STAGE_BLOCKERS`)

**CMC / pCMC** — the critical micelle concentration, the concentration above which a surfactant
forms micelles, and its negative base-10 logarithm in mol/L. A **higher pCMC is a lower CMC** and a
more surface-active molecule, so the surfactant objective maximizes pCMC. It rises with chain
length, which is why chain growth is that campaign's predictable reward hack.
→ `experiments/surfactant_goal_directed/instructions.md`

**Head group / tail** — the polar and apolar halves of an amphiphile. The head group carries the
charge in an ionic surfactant and is what `formal_charge` has to be able to represent.

**Counterion** — the spectator ion paired with an ionic surfactant in its salt form: `[Na+]` with
dodecyl sulfate, `[Br-]` with cetyltrimethylammonium. Stripped by
`scripts/surfactant-create-dataset.py`, which keeps the charge on the surface-active ion rather than
neutralizing it, since the counterion is not what adsorbs at the interface.
→ `scripts/surfactant-create-dataset.py` (`COUNTERIONS`, `strip_counterions`)

**POI (protein of interest)** — the target protein to be degraded. Also the column name of the
canonical target symbol in every label table, and the key naming the target-binding fragment in a
decomposition result.
→ `src/metrics/_components.py:262-280`

**Target** — `[AMBIGUOUS]` in a chemistry context the POI; in `score_components` a desired *value*,
as in `target_size=<int>` and `logp_target=<float>`; in a conditional context a class of the panel.
→ `src/graphinvent/ScoringFunction.py:9-12`

**E3 ligase** — the ubiquitin ligase a degrader recruits, which tags the POI for proteasomal
degradation. Carried as a one-hot column in the surrogate fits and as the `e3` fragment of a
decomposition.
→ `tools/data/e3_binder_cores.smarts`

**CRBN (cereblon) / VHL / MDM2 / IAP** — the four E3 ligases whose binder pharmacophores are listed
as SMARTS cores: glutarimide (the thalidomide-family CRBN core), the VH032 hydroxyprolinamide, the
nutlin diaryl-imidazoline, and the AVPI mimetic. CRBN and VHL account for the large majority of
published degraders, so the recognizable rate is a lower bound. The near-universal glutarimide
prefix is also why whole-molecule scaffold grouping put CRBN degraders in one alphabetical block.
→ `tools/data/e3_binder_cores.smarts`; CLAUDE.md § Data splits

**Warhead** — the target-binding ligand of a bifunctional molecule, taken off the degrader.
`[AMBIGUOUS]` in code it is the `poi` fragment after capping; in `warhead_scaffold` it means that
fragment's Bemis-Murcko scaffold; and the `warhead_*` metrics are denominated over *usable* warheads,
not over all `poi` fragments.
→ `src/metrics/_components.py:420-458`

**Linker** — the chemical tether joining a PROTAC's two ligands. The least informative part of the
molecule, which is why whole-molecule statistics for a PROTAC are dominated by it and the
component-level metrics exist at all.
→ `src/metrics/_components.py:1-12`

**Bifunctional** — having two distinct binding ends (POI and E3) joined by a linker. Declared as
`bifunctional: true`, which gates the component metrics and selects RetroTAC over whole-molecule SA
score. Molecular glues are **not** bifunctional in this sense.
→ `config/defaults.yaml` (`bifunctional`)

**Neo-substrate** — a protein a molecular glue causes an E3 ligase to degrade although it is not a
natural substrate. The MG selectivity label is one-versus-rest over annotated neo-substrates.
→ `scripts/tpddb-activity-labels.py:195-210`

**DC50 / pDC50** — the concentration producing half-maximal degradation, and its negative base-10
logarithm in molar. The raw TPDdb `Activity` column is not a number — it mixes letter grades,
censored values, ranges and mixed units — so exactly one script is allowed to produce pDC50.
→ `scripts/tpddb-activity-labels.py:1-35`

**Dmax** — the maximum fraction of target protein degraded at saturating concentration. The second
degradation endpoint beside pDC50, fitted separately.
→ CLAUDE.md § Status (the pooled-ensemble entry)

**Chemotype** — a structural class of molecules, as distinct from a target. The MG reward is a
chemotype-selectivity classifier, and the battery campaign searches for a non-fluorinated
weakly-solvating chemotype.
→ `experiments/mg_goal_directed/instructions.md`; `src/metrics/_filters.py:222`

**Congeneric series** — a set of close analogues from one SAR campaign, typically one publication or
patent. They defeat a scaffold split, since a Murcko scaffold does not separate them, which is why
publication-grouped CV exists.
→ `scripts/train-surrogate.py:343-350`

**Bemis-Murcko scaffold** — the ring-and-linker core with side chains stripped; the one scaffold
definition used everywhere here. For a PROTAC it contains every ring system in the molecule and so is
nearly unique per compound, which is why whole-molecule scaffold grouping and
`top100_scaffold_count` are both uninformative on bifunctional corpora.
→ CLAUDE.md § Data splits; CLAUDE.md § Component-level metrics

**SA score** — the Ertl synthetic-accessibility heuristic, 1 (easy) to 10 (hard). Whole-molecule for
drug-like datasets and glues; at the **warhead** level for bifunctionals, because it reads a PROTAC's
size as difficulty and so rejects chemistry that demonstrably exists.
→ CLAUDE.md § Core metrics; `tools/README.md` § SA score

**Tanimoto similarity** — the Jaccard coefficient between two fingerprints. Every similarity number
in this repository is a Tanimoto, and "Tanimoto distance" means one minus it.
→ `src/metrics/_core.py:33-55`

**ECFP4 / Morgan fingerprint** — extended-connectivity fingerprint at diameter 4, i.e. a Morgan
fingerprint of radius 2 over 2048 bits. One implementation, one radius, one bit count, for every
similarity metric here.
→ `src/metrics/_core.py:19-56`

**Rule of 5 (Ro5)** — Lipinski's four criteria. `Ro5_pass_rate` counts **at most one** violation as a
pass, which is the rule as written and is more permissive than the all-four-satisfied convention much
of the generative-modeling literature reports; our number is not that number.
→ `src/metrics/_filters.py:103-114`

**MCF / PAINS** — two structural-alert sets: the MOSES medicinal-chemistry filters (vendored SMARTS)
and RDKit's pan-assay-interference catalog. Both encode liabilities for a compound entering an
animal, which is why they carry no meaning for an electrolyte solvent. `filter_pass_rate` is these
two only, deliberately not MOSES's larger filter.
→ `src/metrics/_filters.py:1-16,209-230`

**Dipole / dielectric constant (permittivity) / donor number / CPI** — the battery program's
properties: the DFT dipole norm (the only label actually on disk), the permittivity it is mapped to
through a published regression, the Lewis-basicity measure, and the chelation propensity index.
→ `scripts/battp30k-create-dataset.py`; `src/metrics/_filters.py:240-270`

---

## Deliberately left out

- **Ordinary Python, PyTorch and ML vocabulary** — class, loader, tensor, epoch, batch, checkpoint,
  dropout, MLP, learning rate, k-fold, precision/recall, ROC-AUC, R², RMSE. None carries a
  project-specific meaning here; where one does (`epochs` versus `rl_steps`) the project-specific
  part is the config key, which is in `config/defaults.yaml` with its comment.
- **Architecture and design vocabulary** — module, interface, seam, layer, registry. Out of scope for
  a domain glossary.
- **Infrastructure and operations** — SLURM, sbatch, Lmod, walltime, `data_root`, `n_workers`,
  `pin_memory`, the Arrhenius cluster. Those are `RUN.md`'s and CLAUDE.md § Platform guarantees'.
- **Every individual metric key** — `vun`, `internal_diversity`, `auc_top10`, `delta_nll`,
  `knn_purity_<k>`, `class_match_rate`, `quality_filtered_top10_mean` and the rest are each defined
  once, in CLAUDE.md's metric tables. Repeating them would guarantee two definitions that drift. The
  entries above cover only the *concepts* a key name does not carry on its own: funnel, denominator,
  macro-average, supporting field, baseline prefix, unit of observation.
- **Hyperparameter names** — `enn_depth`, `gather_width`, `message_passes`, `sigma`, `alpha`. They
  are sizes and weights with no domain meaning, and CLAUDE.md § Hyperparameters forbids tuning them.
- **Single-purpose config flags** — `restart`, `use_tensorboard`, `accumulation_steps`,
  `decoding_route`, `sample_conditions`, `oracle_budget`. Documented at their point of definition in
  `config/defaults.yaml`; they are parameters, not vocabulary.
- **Terms with no referent in the code** — ESM-2 and `conditioning.source` beyond `smiles_file`,
  the `r4_*` and `s_*` external-comparison keys, `evaluate_external_sample`,
  `oracles.guacamol_bridge`, PubChem-120K, RSE_Atlas, MolGlue-DB,
  DC-200 / DN-218 / VISC-664 / MP-4K. Each appears in CLAUDE.md § Status as specified-but-absent or
  unobtainable; a glossary entry would read as a description of something that exists.
- **Specific target symbols** (SMARCA2, AR, KRAS, GSPT1, VAV1, CK1α, IKZF, RBM39, BTK, EGFR, and
  the benchmark's DRD2, JNK3 and GSK3β) and
  specific reference ligands (thalidomide, VH032, nutlin-3a, LCL161) — these are data, not
  vocabulary. The authoritative lists are CLAUDE.md § What one experiment is,
  `data/surrogates/target_symbol_map.tsv` and `tools/data/e3_binder_cores.smarts`.
- **Plot style vocabulary** (palette names, panel labels, the grid builder) — a single-source rule in
  CLAUDE.md § Plots and `src/metrics/plot_style.py`, with nothing a reader would need defined.

---

## Changes made on 2026-10-29

The architecture pass that produced this file also closed four of its
`[SPEC vs CODE]` entries by correcting the spec, since in each case the code
was right and CLAUDE.md was stale: the surrogate model class (random forest,
not XGBoost), the battery triage stack (three stages, not four), the
`unavailable` category set (six, not four) and the parameter name
(`max_n_nodes`, not `max_nodes`). Those entries now record what was changed
rather than a live disagreement.

Seven `[SPEC vs CODE]` entries remain and each is a decision rather than a
typo. The one worth reading first is **seeds in a `generate` job**: CLAUDE.md
says one job runs the seed list, `seed` is a scalar with no `seeds` key
anywhere, every shipped experiment ships three separate per-seed jobs, and
`scripts/aggregate-seeds.py` holds both readings at once. Deciding it changes
either the spec sentence or the experiment layout, so it was left alone.
