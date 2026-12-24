"""
Scoring functions used during reinforcement learning fine-tuning.

`ScoringFunction` combines one or more component scores into a single scalar
reward per generated molecule.  Two kinds of component exist.

Built-ins, computed directly from the molecule:

  QED                    -- Quantitative Estimate of Drug-likeness (RDKit)
  sa_score               -- Continuous synthetic accessibility ramp (SA 1->1, SA 6->0)
  target_size=<int>      -- Windowed score peaking at a heavy-atom count
  logp_target=<float>    -- Windowed score peaking at a Crippen logP
  <name>_activity        -- A pickled QSAR model listed in `qsar_models`

Oracles, declared by name in the `oracles` config block and referenced from
`score_components`.  These are user-supplied: a surrogate trained on the user's
own data, an AutoDock Vina docking run against a chosen receptor, or an
arbitrary Python callable.  Each carries its own transform onto [0, 1] and a
direction, so "bind this target but avoid that one" is two oracles over the
same kind of quantity with opposite directions.  See :mod:`oracles`.

Components combine either as a product (`score_type: "continuous"`) or as an
AND over per-component thresholds (`score_type: "binary"`), so a molecule must
satisfy every criterion simultaneously to score well.

When an oracle reports predictive uncertainty, that uncertainty can damp the
reward or the gradient contribution per component; see
:mod:`oracles._uncertainty`.
"""

# load general packages and functions
import pickle
from collections import namedtuple
from contextlib import contextmanager

import numpy as np
import sklearn
import torch
from rdkit import DataStructs

# QED and Crippen are imported inside `_register_builtin_oracles`, the only
# place that uses them, now that the unreachable inline branches are gone.


def _load_qsar_model(name: str, path: str) -> sklearn.base.BaseEstimator:
    """Unpickle the scikit-learn classifier behind a `<name>_activity` component."""
    with open(path, "rb") as f:
        model = pickle.load(f)
    if "classifier_sv" not in model:
        raise KeyError(
            f"The QSAR model at {path}, named by score component '{name}', "
            "has no 'classifier_sv' key. Check how the model was saved."
        )
    return model["classifier_sv"]


def _ensure_src_on_path() -> None:
    """
    Make the sibling ``oracles`` package importable.

    `main.py` runs as a script from ``src/graphinvent/``, so ``src`` is not on
    the path, and the editable install does not work from a path containing
    spaces (see AGENTS.md).
    """
    import sys
    from pathlib import Path

    src_dir = str(Path(__file__).resolve().parent.parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


class _BuiltinOracle:
    """
    A built-in property scorer in the shape `CachedOracle` expects.

    Not a subclass of anything: `CachedOracle` only calls the object and reads
    `name` and `supports_uncertainty` off it, so this is the whole contract.
    """

    supports_uncertainty = False

    def __init__(self, name: str, scorer) -> None:
        self.name = name
        self._scorer = scorer

    def __call__(self, smiles_list: list) -> list:
        return self._scorer(smiles_list)


class ScoringFunction:
    """
    Combines multiple property scores into a single RL reward per molecule.

    Each generated molecule is evaluated against the score components listed in
    ``constants.score_components``.  Component scores are normalized to [0, 1],
    then multiplied together (after thresholding) to produce a final scalar.

    The score is set to 0 for molecules that were not properly terminated, are
    chemically invalid, or fail any of the per-component thresholds.
    """

    def __init__(self, constants: namedtuple) -> None:
        """
        Args:
        ----
            constants (namedtuple) : Contains job parameters as well as global
                                     constants.
        """
        self.score_components = constants.score_components  # list
        self.score_type = constants.score_type  # list
        # Only the models a score component actually names are loaded; a stale
        # entry left in the config costs nothing.
        self.qsar_models = {
            name: _load_qsar_model(name, path)
            for name, path in constants.qsar_models.items()
            if name in self.score_components
        }
        self.device = constants.device
        self.max_n_nodes = constants.max_n_nodes
        self.score_thresholds = constants.score_thresholds

        self.n_graphs = None  # placeholder
        self.constants = constants

        assert len(self.score_components) == len(
            self.score_thresholds
        ), "`score_components` and `score_thresholds` do not match."

        # Oracles named in the `oracles` config block.  These are the
        # user-supplied objectives (a trained surrogate, a docking run, an
        # arbitrary callable); `score_components` references them by name.
        self._oracles: dict = {}
        # The composite-score log, which is what the budget curves integrate.
        # Keyed on unique molecules, because AGENTS.md defines an oracle call
        # as one unique molecule submitted and cache hits as free.
        self._composite_seen: set = set()
        self._composite_log: list = []
        # True only inside `unmetered()`. The composite log is the optimization
        # trajectory every budget-indexed metric is integrated over, so a
        # reporting sample must stay out of it for the same reason it must not
        # charge the budget.
        self._unmetered: bool = False
        # Fallback budget counter for components with no external oracle
        # (QED, target_size, logp_target).
        self.n_molecules_scored: int = 0
        # Per-molecule uncertainty from the most recent batch, keyed by
        # component; only populated for oracles that report one.
        self._component_uncertainty: dict = {}
        self._init_oracles()
        self._modulation = self._init_modulation()

    def _init_modulation(self):
        """
        Build the uncertainty-modulation policy from the job config.

        Validated at construction so a malformed spec fails before any
        molecules are generated.
        """
        _ensure_src_on_path()
        from oracles import UncertaintyModulation

        modulation = UncertaintyModulation(
            getattr(self.constants, "uncertainty_modulation", None)
        )
        if modulation.enabled:
            unsupported = [
                name
                for name in modulation.components
                if modulation.is_configured(name)
                and not (
                    name in self._oracles and self._oracles[name].supports_uncertainty
                )
            ]
            if unsupported:
                print(
                    "-- Warning: uncertainty_modulation is configured for "
                    f"{unsupported}, but those components report no uncertainty "
                    "(not an oracle, or a non-ensemble model). They will be "
                    "left unmodulated.",
                    flush=True,
                )
        return modulation

    def reliability_weights_per_component(self) -> dict:
        """
        Reliability weights from the most recent batch, keyed by component.

        Empty when nothing reported an uncertainty, which the callers treat as
        "no modulation" rather than as an error.
        """
        return {
            component: self._modulation.weights_for(component, uncertainties)
            for component, uncertainties in self._component_uncertainty.items()
        }

    def loss_weights(self, n_molecules: int):
        """
        Per-molecule loss weights for the most recent batch.

        Returns None when loss modulation is off or nothing reported an
        uncertainty, so the caller can skip the reweighting entirely.
        """
        if not self._modulation.modulates_loss():
            return None
        reliability = self.reliability_weights_per_component()
        if not reliability:
            return None

        _ensure_src_on_path()
        from oracles import combine_loss_weights, modulate_loss_weights

        combined = combine_loss_weights(reliability, n_molecules)
        return modulate_loss_weights(combined)

    def _init_oracles(self) -> None:
        """
        Build every oracle named in ``constants.oracles``, plus the built-in
        property oracles.

        Constructed eagerly so a missing model file, an unreadable receptor, or
        a typo in a spec fails at job start rather than after the first batch
        of molecules has been generated.
        """
        _ensure_src_on_path()
        from oracles import OracleFactory

        specs = dict(getattr(self.constants, "oracles", None) or {})
        if specs:
            self._oracles = OracleFactory.from_specs(specs)
        self._register_builtin_oracles()
        self._check_components_resolvable()

    def _register_builtin_oracles(self) -> None:
        """
        Wrap the built-in property components in cached oracles.

        AGENTS.md defines an oracle call as one unique molecule submitted to
        the oracle, and when a job is scored on QED then QED *is* the oracle.
        Computing it inline meant it was never counted: `oracle_calls` fell back
        to the number of molecules scored, `optimization_log` stayed empty, and
        every sample-efficiency metric -- `best_at_*`, `top10_mean_at_*`,
        `top100_mean_at_*`, `auc_top10` -- was permanently null. A budget that
        counts nothing also does not bind, so a budget-capped run never stopped
        on its budget.

        `target_size=` is deliberately not routed here. It scores the generated
        graph's node count rather than the molecule, so it is a structural
        constraint rather than something submitted to an oracle, and a
        SMILES-keyed cache would give the wrong answer for a graph that is not
        a molecule.
        """
        from rdkit import Chem
        from rdkit.Chem import QED, Crippen

        from oracles import CachedOracle

        def qed_scorer(smiles_list: list) -> list:
            scores = []
            for smi in smiles_list:
                mol = Chem.MolFromSmiles(smi) if smi else None
                try:
                    scores.append(float(QED.qed(mol)) if mol is not None else 0.0)
                except (ValueError, RuntimeError):
                    scores.append(0.0)
            return scores

        def logp_target_scorer(target: float, window: float = 5.0):
            def scorer(smiles_list: list) -> list:
                scores = []
                for smi in smiles_list:
                    mol = Chem.MolFromSmiles(smi) if smi else None
                    try:
                        value = (
                            Crippen.MolLogP(mol) if mol is not None else target - window
                        )
                    except (ValueError, RuntimeError):
                        value = target - window
                    scores.append(max(0.0, 1.0 - abs(value - target) / window))
                return scores

            return scorer

        def sa_score_scorer(smiles_list: list) -> list:
            from metrics._properties import sa_score as compute_sa

            scores = []
            for smi in smiles_list:
                mol = Chem.MolFromSmiles(smi) if smi else None
                try:
                    sa = float(compute_sa(mol)) if mol is not None else 6.0
                except (ValueError, RuntimeError):
                    sa = 6.0
                # Continuous linear ramp: SA 1.0 -> 1.0, SA 6.0 -> 0.0.
                scores.append(max(0.0, min(1.0, (6.0 - sa) / 5.0)))
            return scores

        for component in self.score_components:
            if component in self._oracles:
                continue
            if component == "QED":
                self._oracles[component] = CachedOracle(
                    _BuiltinOracle("QED", qed_scorer)
                )
            elif component == "sa_score":
                self._oracles[component] = CachedOracle(
                    _BuiltinOracle("sa_score", sa_score_scorer)
                )
            elif component.startswith("logp_target="):
                target = float(component.split("=", 1)[1])
                self._oracles[component] = CachedOracle(
                    _BuiltinOracle(component, logp_target_scorer(target))
                )

    def _check_components_resolvable(self) -> None:
        """
        Fail fast on a score component nothing can compute.

        Without this the run raises `NotImplementedError` from deep inside
        scoring, part-way through the first training step and after the models
        have already been loaded.
        """
        unresolved = [
            component
            for component in self.score_components
            if not self._is_builtin(component) and component not in self._oracles
        ]
        if unresolved:
            declared = sorted(self._oracles) or "none"
            raise ValueError(
                f"Score component(s) {unresolved} are neither built-in nor "
                f"declared in the 'oracles' config block (declared: {declared}). "
                "Built-ins are: QED, sa_score, target_size=<int>, "
                "logp_target=<float>, and <name>_activity with a matching "
                "entry in 'qsar_models'."
            )

    def _is_builtin(self, component: str) -> bool:
        """Whether a component is computed directly rather than by an oracle."""
        return (
            component in ("QED", "sa_score")
            or component.startswith("target_size=")
            or component.startswith("logp_target=")
            or ("activity" in component and component in self.qsar_models)
        )

    @contextmanager
    def unmetered(self):
        """
        Score without charging the budget, for the reporting samples.

        The budget counts molecules scored *during optimization*. `Workflow`
        also samples and scores a batch every `rl_eval_every` steps to report
        the agent's progress, and that batch is not part of what the campaign
        spent: left metered it both inflates the counter and enters the
        composite log, so the oracle call log stops being the authoritative
        record of the spend and the budget curve integrates reporting samples.

        This describes the only caller. The docstring here previously described
        a post-training pass that sampled every saved checkpoint, which does not
        exist in the code -- and because it read as though the accounting were
        already handled, the fact that nothing called this at all went unnoticed.

        The cache still fills, so a molecule scored here is free if the
        optimization meets it later. That is correctness, not accounting: the
        same molecule must receive the same score either way.
        """
        oracles = list(self._oracles.values())
        previous = [o.metering for o in oracles]
        was_unmetered = self._unmetered
        for oracle in oracles:
            oracle.metering = False
        self._unmetered = True
        try:
            yield
        finally:
            for oracle, was in zip(oracles, previous):
                oracle.metering = was
            self._unmetered = was_unmetered

    @property
    def oracle_calls(self) -> int:
        """
        Number of oracle evaluations consumed so far.

        With a cached oracle this is the deduplicated unique-molecule count,
        which is the meaningful unit for a budget: re-proposing a molecule the
        agent has already seen costs nothing.

        With no external oracle there is nothing to meter, so the count of
        unique molecules scored under metering stands in. That used to be
        `n_molecules_scored`, which counts graphs and so counted duplicates and
        reporting samples both -- neither of which is an oracle call by
        AGENTS.md's definition, and the second of which is not optimization
        spend at all.
        """
        if self._oracles:
            return max(o.call_count for o in self._oracles.values())
        return len(self._composite_seen)

    @property
    def optimization_records(self) -> list:
        """
        The full per-molecule optimization record, one dict per unique molecule.

        Keys: ``oracle_calls``, ``score``, ``smiles`` and ``components``, the
        last mapping each score component to its own value for that molecule.
        This is the worker primitive; `optimization_log` is a projection of it.

        It exists because `(calls, score)` alone cannot answer the first
        question anyone asks of a finished campaign -- *which* molecule scored
        0.94 at call 3,200, and which component carried it. A six-component
        geometric mean is zeroed by any one failed component, so a curve that
        dips tells you nothing about which gate closed; `molecules.smi` is a
        fresh sample from the best agent and not the trajectory, so the
        trajectory's molecules were nowhere on disk at all.

        One honest limit: the per-component values here are the desirabilities
        in [0, 1] that reach the composite, which is what the policy trained
        on. They are post-`transform`, so the oracle's native quantity -- the
        pDC50, the docking energy -- is not recoverable from them. That needs
        the oracle to return its raw value alongside the transformed one, which
        it does not yet do.
        """
        return list(self._composite_log)

    @property
    def optimization_log(self) -> list:
        """
        Chronological (cumulative_unique_molecules, composite_score) record.

        This is the curve `auc_top10` and every `*_at_<budget>` integrate, so it
        has to be the score the policy was actually trained on. It used to
        return the log of whichever oracle had the highest call count, which is
        one component of the objective rather than the objective: correct for a
        single-component run and wrong for every multi-objective one. The
        battery campaign's S7 is a geometric mean of six components, so a curve
        over one of them describes nothing.

        The count is unique molecules scored, which is AGENTS.md's definition of
        an oracle call. It is maintained here rather than taken from an oracle
        so that it exists for a built-in component too, where there is no
        external oracle to ask.
        """
        return [
            (record["oracle_calls"], record["score"]) for record in self._composite_log
        ]

    def compute_score_with_components(
        self,
        graphs: list,
        termination: torch.Tensor,
        validity: torch.Tensor,
        uniqueness: torch.Tensor,
    ) -> tuple:
        """
        Computes the overall score and returns per-component scores.

        Args:
        ----
            graphs (list)              : Contains molecular graphs to evaluate.
            termination (torch.Tensor) : Termination status of input molecular graphs.
            validity (torch.Tensor)    : Validity of input molecular graphs.
            uniqueness (torch.Tensor)  : Uniqueness of input molecular graphs.

        Returns:
        -------
            final_score (torch.Tensor)      : Final score per graph, shape (n_graphs,).
            component_scores (dict)         : Maps each score component name to its
                                              raw score tensor before masking.
        """
        self.n_graphs = len(graphs)
        self.n_molecules_scored += len(graphs)
        # Reset per-batch uncertainty before scoring; `get_contributions_to_score`
        # fills it for the oracles that report one.
        self._component_uncertainty = {}
        contributions_to_score = self.get_contributions_to_score(graphs=graphs)

        # Build component dict keyed by score component name
        component_scores = {
            name: contributions_to_score[i]
            for i, name in enumerate(self.score_components)
        }

        if self.score_type == "continuous":
            final_score = contributions_to_score[0]
            for component in contributions_to_score[1:]:
                final_score = final_score * component

        elif self.score_type == "binary":
            component_masks = []
            for idx, score_component in enumerate(contributions_to_score):
                component_mask = torch.where(
                    score_component > self.score_thresholds[idx],
                    torch.ones(self.n_graphs, device=self.device, dtype=torch.uint8),
                    torch.zeros(self.n_graphs, device=self.device, dtype=torch.uint8),
                )
                component_masks.append(component_mask)

            final_score = component_masks[0]
            for mask in component_masks[1:]:
                final_score = final_score * mask
                final_score = final_score.float()

        else:
            raise ValueError(
                f"score_type: {self.score_type} is not a combination rule.\n"
                "Valid values: continuous (components multiply), binary "
                "(components are thresholded and ANDed)."
            )

        # Score modulation: fold predictive reliability into the objective, so
        # a molecule the surrogate cannot vouch for is worth less as a molecule
        # (Medina & Janet, arXiv:2606.24990, Eq. 6).
        if self._modulation.modulates_score():
            reliability = self.reliability_weights_per_component()
            if reliability:
                from oracles import combine_score_weights

                factor = combine_score_weights(reliability, self.n_graphs)
                final_score = final_score * torch.tensor(
                    factor, device=self.device, dtype=torch.float32
                )

        # remove contribution of duplicate molecules to the score
        final_score = final_score * uniqueness

        # remove contribution of invalid molecules to the score
        final_score = final_score * validity

        # remove contribution of improperly-terminated molecules to the score
        final_score = final_score * termination

        self._record_composite(graphs, final_score, component_scores)

        return final_score, component_scores

    def _record_composite(
        self,
        graphs: list,
        final_score: torch.Tensor,
        component_scores: dict,
    ) -> None:
        """
        Append one record per molecule not scored before.

        Called once per batch, after every masking step, so the logged value is
        the reward the policy saw and not an intermediate.

        Nothing is recorded for a sample scored inside `unmetered()`: the log is
        the optimization trajectory, and a reporting sample is not part of it.
        """
        if self._unmetered:
            return
        smiles = self._graphs_to_smiles(graphs)
        scores = final_score.detach().cpu().tolist()
        # One transfer off the device per component for the whole batch, rather
        # than one per molecule per component.
        components = {
            name: tensor.detach().cpu().tolist()
            for name, tensor in component_scores.items()
        }
        for row, (smi, score) in enumerate(zip(smiles, scores)):
            if smi is None or smi in self._composite_seen:
                continue
            self._composite_seen.add(smi)
            # The x value is the budget counter the loop enforces, not a second
            # count maintained here. `len(self._composite_seen)` was a
            # different number: `unmetered()` stops the oracle's counter but
            # still fills its cache, so a molecule first scored in an
            # `rl_eval_every` reporting batch is a free cache hit when
            # optimization meets it later -- `call_count` never counts it while
            # this set does. The two therefore drifted apart by the
            # eval-sample overlap, which a converging agent makes large, and
            # `compute_at_budget_metrics` and `compute_auc_top10` slice and
            # integrate against this axis. So `best_at_10k` could include a
            # molecule scored after the enforced budget, `best_at_1k` was taken
            # over fewer than 1,000 real calls, and `vs_delta_top10_at_*`
            # compared against a screening baseline truncated at the literal
            # budget -- the matched-budget premise the comparison rests on.
            #
            # Every molecule of one batch shares the post-batch count, which
            # the trapezoid integration and the three coarse reported budgets
            # are both far too wide to notice.
            self._composite_log.append(
                {
                    "oracle_calls": self.oracle_calls,
                    "score": float(score),
                    "smiles": smi,
                    "components": {
                        name: float(values[row]) for name, values in components.items()
                    },
                }
            )

    def get_contributions_to_score(self, graphs: list) -> list:
        """
        Returns the different elements of the score.

        Args:
        ----
            graphs (list) : Contains molecular graphs to evaluate.

        Returns:
        -------
            contributions_to_score (list) : Contains elements of the score due to
                                            each scoring function component.
        """
        contributions_to_score = []

        # Canonicalized once for the whole batch rather than once per oracle
        # component. This call used to sit inside the loop below, so the
        # six-component battery reward ran six full passes of MolToSmiles over
        # the batch where one does -- and MolToSmiles is the expensive half for
        # a PROTAC-sized molecule, since the oracles memoize their own
        # canonicalization but not this.
        smiles = self._graphs_to_smiles(graphs)

        for score_component in self.score_components:
            if score_component in self._oracles:
                # First, so a built-in registered as a cached oracle is metered
                # rather than falling through to an inline branch below. A
                # second `elif score_component in self._oracles` branch used to
                # sit after the inline ones, testing the identical condition and
                # therefore unreachable; it was a verbatim copy of this one.
                oracle = self._oracles[score_component]
                if (
                    self._modulation.enabled
                    and self._modulation.is_configured(score_component)
                    and oracle.supports_uncertainty
                ):
                    scores_list, uncertainties = oracle.predict_with_uncertainty(smiles)
                    self._component_uncertainty[score_component] = uncertainties
                else:
                    scores_list = oracle(smiles)
                contributions_to_score.append(
                    torch.tensor(scores_list, device=self.device, dtype=torch.float32)
                )

            elif score_component.startswith("target_size="):
                target_size = int(score_component.split("=", 1)[1])

                assert (
                    target_size < self.max_n_nodes
                ), "Target size must be strictly less than `max_n_nodes` (equal causes division by zero)."
                assert 0 < target_size, "Target size must be greater than 0."

                target_size *= torch.ones(self.n_graphs, device=self.device)
                n_nodes = torch.tensor(
                    [graph.n_nodes for graph in graphs], device=self.device
                )
                max_nodes = self.max_n_nodes
                # Clamped at 0: the unclamped expression is unbounded below, so
                # a 1-atom graph scored -2.0, and with two negative components
                # the product flips positive -- a bad molecule earning a good
                # reward.  A score is a value in [0, 1]; distance beyond the
                # window is "no credit".
                score = torch.clamp(
                    torch.ones(self.n_graphs, device=self.device)
                    - torch.abs(n_nodes - target_size) / (max_nodes - target_size),
                    min=0.0,
                )

                contributions_to_score.append(score)

            # There are no inline `QED` or `logp_target=` branches. `__init__`
            # runs `_register_builtin_oracles`, which wraps both in a
            # `CachedOracle` for every job that names them, and the
            # `score_component in self._oracles` test above is first and
            # therefore always wins. The two branches that used to sit here
            # were a second, slightly different implementation of two live
            # scorers -- the dead QED one built a float64 tensor straight from
            # `graph.molecule` where the live one re-parses the SMILES -- which
            # is the drift the comment on that first branch describes for the
            # duplicate deleted before them.

            elif "activity" in score_component and score_component in self.qsar_models:
                # Membership in `qsar_models` is part of the condition, matching
                # `_is_builtin`.  Matching on the substring alone would capture
                # an oracle named e.g. "EGFR_activity" -- which passes component
                # validation, since it is a declared oracle -- and then raise a
                # KeyError here on the first scored batch.
                mols = [graph.molecule for graph in graphs]
                qsar_model = self.qsar_models[score_component]
                score = self.compute_activity(mols, qsar_model)

                contributions_to_score.append(score)

            else:
                raise ValueError(
                    f"Score component '{score_component}' is not defined. "
                    "Built-ins are QED, target_size=<int>, logp_target=<float>, "
                    "and <name>_activity; anything else must be declared in the "
                    "'oracles' block of the job config."
                )

        return contributions_to_score

    @staticmethod
    def _graphs_to_smiles(graphs: list) -> list:
        """
        Canonical SMILES for each graph, with None for those that fail.

        Oracles take SMILES rather than graphs so that a user-supplied scoring
        function needs to know nothing about GraphINVENT's internals.
        """
        from rdkit.Chem import MolToSmiles

        smiles = []
        for graph in graphs:
            try:
                molecule = graph.molecule
                smiles.append(MolToSmiles(molecule) if molecule else None)
            except (ValueError, RuntimeError, AttributeError, TypeError):
                smiles.append(None)
        return smiles

    def compute_activity(self, mols: list, activity_model: sklearn.svm.SVC) -> list:
        """
        Note: this function may have to be tuned/replicated depending on how
        the activity model is saved.

        Args:
        ----
            mols (list) : Contains `rdkit.Mol` objects corresponding to molecular
                          graphs sampled.
            activity_model (sklearn.svm.classes.SVC) : Pre-trained QSAR model.

        Returns:
        -------
            activity (list) : Contains predicted activities for input molecules.
        """
        # Imported here, not at module scope: graphinvent is importable with only
        # src/graphinvent on the path, and a module-level import of metrics
        # breaks that. Hoisted out of the per-molecule loop, where it was
        # re-executed once per molecule.
        from metrics._core import morgan

        # An invalid graph decoding to None is the one routine case, and it is
        # tested for rather than caught. Catching ValueError, RuntimeError,
        # AttributeError and TypeError around the whole body meant that a
        # surrogate raising on every molecule -- a feature-width mismatch, a
        # pickle from a different sklearn, a model with no `predict_proba` --
        # left every activity at 0.0, so the campaign reported that it never
        # found an active compound instead of reporting that the oracle was
        # broken. The two look identical in `metrics.json`.
        activity = torch.zeros(len(mols), device=self.device)
        scorable = [(idx, mol) for idx, mol in enumerate(mols) if mol is not None]
        if not scorable:
            return activity

        features = np.zeros((len(scorable), 2048))
        for row, (_idx, mol) in enumerate(scorable):
            DataStructs.ConvertToNumpyArray(morgan(mol), features[row])

        # One call for the batch. Per-molecule `predict_proba` on a single
        # 1x2048 row is almost all sklearn validation overhead, and this runs
        # twice per learning step for 200 steps.
        probabilities = activity_model.predict_proba(features)[:, 1]
        activity[[idx for idx, _mol in scorable]] = torch.tensor(
            probabilities, dtype=activity.dtype, device=self.device
        )
        return activity
