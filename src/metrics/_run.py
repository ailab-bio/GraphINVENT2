"""
What each job type writes to results/metrics.json, and the report beside it.

One function per job type rather than one function with a parameter for every
job type's inputs: they need different things, and a signature that accepts all
of them accepts nonsense too.

Every one of these collects, writes metrics.json, then renders report.html from
that file. The report is last, so a failure rendering it cannot cost anything
already saved.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import _budget, _core, _efficiency, _html, _json
from ._core import MissingInput

# AGENTS.md: class_match_rate is the fraction above a stated threshold of the
# maximum ECFP4 Tanimoto to the requested class's training molecules. 0.4 is
# the conventional "same chemical series" floor for ECFP4 and is where a
# warhead analog sits while an unrelated molecule does not; it is a constant
# rather than a config key because no planned experiment varies it, and it is
# emitted as `class_match_threshold` so a reader never has to find it here.
CLASS_MATCH_THRESHOLD = 0.4


def read_smiles(path: str) -> list:
    """
    SMILES from a .smi or tab-separated file, skipping a header and blanks.

    The generated .smi holds one line per valid molecule and nothing for the
    rest, so a blank line is not expected here, but the split files may carry a
    property header and tab-separated columns.
    """
    # Refused rather than attempted. This reads a file line by line and keeps
    # each line's first whitespace- or tab-separated token, which on a
    # connection table returns one "SMILES" per LINE: a three-molecule SDF
    # split came back as 211 entries -- molecule names, the literal `RDKit`,
    # atom symbols and block counts -- and every metric computed against it was
    # a number about nothing. Preprocessing and training read either format
    # (see `parameters.load`), the metrics layer does not yet, and that gap is
    # TODO 90; until it closes this has to be loud.
    if str(path).lower().endswith((".sdf", ".mol")):
        # `MissingInput` and not `ValueError`: the callers that read a split
        # for novelty and FCD catch `MissingInput` and record a categorized
        # null, so a cage job completes with explicit nulls instead of dying
        # after the whole sample has been generated.
        raise MissingInput(
            f"{path} is a connection-table corpus and `read_smiles` reads only "
            "SMILES.\n"
            "The metrics layer is SMILES-based throughout -- FCD's ChemNet, "
            "Murcko scaffolds, ECFP4 similarity -- and most of it needs "
            "rethinking for a metal-organic molecule rather than a reader "
            "change. See TODO 90."
        )
    out: list = []
    try:
        with open(path) as handle:
            for i, line in enumerate(handle):
                token = line.split("\t")[0].split()[0] if line.strip() else ""
                if not token:
                    continue
                if i == 0 and token.upper() == "SMILES":
                    continue
                out.append(token)
    except FileNotFoundError:
        return []
    return out


def read_smiles_with_property(path: str, property_name: str):
    """
    SMILES and one property column from a tab-separated .smi, by header name.

    Returns (smiles, values). A dataset without that column returns empty
    lists, which the caller reports as a missing input rather than a zero.
    """
    try:
        lines = Path(path).read_text().splitlines()
    except FileNotFoundError:
        return [], []
    if not lines:
        return [], []
    header = lines[0].split("\t")
    if header[0].strip().upper() != "SMILES" or property_name not in [
        h.strip() for h in header
    ]:
        return [], []
    column = [h.strip() for h in header].index(property_name)
    smiles: list = []
    values: list = []
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) <= column or not fields[0].strip():
            continue
        try:
            values.append(float(fields[column]))
        except ValueError:
            continue
        smiles.append(fields[0].strip())
    return smiles, values


def read_smiles_with_labels(path: str, class_names: list) -> tuple:
    """
    SMILES and the requested class of each, from a one-hot column block.

    Returns `(smiles, labels)`. A row whose one-hot is not exactly one class is
    carried with a label of None, so a multi-label molecule is visible to the
    caller rather than dropped: `delta_nll` needs it in order to exclude the
    molecule's legitimate alternative classes, and the similarity metrics need
    it excluded.
    """
    try:
        lines = Path(path).read_text().splitlines()
    except FileNotFoundError:
        return [], []
    if not lines:
        return [], []
    header = [h.strip() for h in lines[0].split("\t")]
    if header[0].upper() != "SMILES":
        return [], []
    missing = [name for name in class_names if name not in header]
    if missing:
        return [], []
    columns = {name: header.index(name) for name in class_names}

    smiles: list = []
    labels: list = []
    for line in lines[1:]:
        fields = line.split("\t")
        if not fields or not fields[0].strip():
            continue
        hot = []
        for name, column in columns.items():
            if len(fields) <= column:
                continue
            try:
                if float(fields[column]) > 0.5:
                    hot.append(name)
            except ValueError:
                continue
        smiles.append(fields[0].strip())
        labels.append(hot[0] if len(hot) == 1 else None)
    return smiles, labels


def read_novelty_reference(constants) -> tuple:
    """
    The molecules novelty is measured against, and how many corpora they span.

    Every training split in the checkpoint's lineage, not only the task
    corpus: a transfer-learned model that reproduces a base-corpus molecule
    has not produced a novel molecule, and scoring it as one biases the
    transfer arm of the transfer-versus-scratch comparison.
    """
    paths = list(
        getattr(constants, "novelty_reference_sets", None) or [constants.training_set]
    )
    molecules, found = [], []
    for path in paths:
        # A DECLARED reference that is not on disk raises. `read_smiles`
        # returns [] for a missing file, so a mistyped path or a split that was
        # never built used to give an empty reference set, and an empty
        # reference set made every molecule novel: `novelty` reported 1.0, the
        # best number the funnel can produce, with nothing failing anywhere.
        if not Path(path).exists():
            raise MissingInput(
                f"the novelty reference corpus {path} does not exist. "
                "Novelty is measured against every training split in the "
                "checkpoint's lineage, so a missing one would silently make "
                "every generated molecule novel. Check "
                "`novelty_reference_sets`, or the training split it defaults "
                "to, and build the split if it has not been preprocessed."
            )
        smiles = read_smiles(path)
        if smiles:
            molecules += smiles
            found.append(path)
    return molecules, found


def _isomeric(constants) -> bool:
    """
    Whether this job's molecules should be compared with stereochemistry.

    The graph representation only carries a chiral tag when `use_chirality` is
    set, so comparing isomerically on a flat representation makes every
    generated molecule look novel. One accessor, so the funnel, the condition
    metrics and the report grid cannot disagree about it.
    """
    return bool(getattr(constants, "use_chirality", False))


def _shared_run_fields(constants) -> dict:
    return {
        "job_name": str(constants.job_dir).rstrip("/").split("/")[-1],
        "job_type": constants.job_type,
        "dataset": str(constants.dataset_dir).rstrip("/"),
        "seed": constants.seed,
        "device": constants.device,
    }


def _finish(
    constants,
    metrics: dict,
    unavailable: dict,
    *,
    grid_smiles: list | None = None,
    scored: list | None = None,
    conditions: list | None = None,
    draw=None,
) -> None:
    payload = _json.collect(
        **_shared_run_fields(constants), metrics=metrics, unavailable=unavailable
    )
    path = _json.write(payload, constants.results_dir)
    print(f"* Metrics written to {path}", flush=True)
    # Figures after metrics.json and before the report: the report embeds the
    # PNGs, and anything that fails here has already cost nothing, because the
    # numbers are on disk. A figure whose input is missing says so and is
    # skipped; anything else is a bug and crashes rather than writing a report
    # that quietly has no figures in it.
    if draw is not None:
        for figure in draw(payload["metrics"]):
            print(f"* Figure written to {figure}", flush=True)
    # The report is rendered from the written payload, last, so a failure here
    # cannot cost the metrics, the checkpoints or the molecules.
    report = _html.render(
        payload=payload,
        results_dir=constants.results_dir,
        job_dir=constants.job_dir,
        grid_smiles=grid_smiles,
        scored=scored,
        conditions=conditions,
    )
    print(f"* Report written to {report}", flush=True)


def evaluate_generation(
    constants,
    *,
    generated_smiles: list,
    model=None,
    inference_seconds: float | None = None,
    n_generated_raw: int | None = None,
    per_class_nll: dict | None = None,
) -> None:
    """
    metrics.json and report.html for a `generate` job.

    FCD belongs here and not only in the budget-capped checkpoint evaluation:
    AGENTS.md calls it the headline number for unconditional generation, and
    the test split is its reference set.
    """
    metrics: dict = {}
    unavailable: dict = {}

    training_smiles, reference_corpora = read_novelty_reference(constants)
    test_smiles = read_smiles(constants.test_set)

    core = _core.compute_core_metrics(
        generated_smiles,
        n_sampled=constants.n_samples,
        training_smiles=training_smiles,
        isomeric=_isomeric(constants),
        property_window=getattr(constants, "property_window", None),
        seed=int(getattr(constants, "seed", 0) or 0),
    )
    unavailable.update(core.pop("_filter_unavailable", {}))
    metrics.update(core)

    # Which corpora novelty was measured against. A novelty of 0.9 against one
    # corpus and against three are different numbers.
    # The CORPUS name, not the split directory's. Reference paths look like
    # `data/datasets/<name>/split_<type>/train.smi`, so `parent.name` gave
    # `split_warhead_scaffold` for every entry and a transfer lineage recorded
    # `["split_warhead_scaffold", "split_warhead_scaffold"]` -- which cannot
    # distinguish the base corpus from the task corpus, the one thing this
    # field exists to say.
    metrics["novelty_reference_corpora"] = [
        str(Path(p).parents[1].name) for p in reference_corpora
    ]
    metrics["novelty_n_reference_molecules"] = len(training_smiles)

    # How many graphs the generator actually produced before truncation to
    # n_samples. A batch can come back larger than batch_size, so this is
    # normally above n_sampled; the gap is what used to push validity over 1.0.
    if n_generated_raw is not None:
        metrics["validity_n_generated_raw"] = int(n_generated_raw)

    # Whole-PROTAC synthesizability, for bifunctional datasets only. The
    # per-molecule scores come back so the triage stack can reuse them rather
    # than paying for a second pass.
    retrotac_by_smiles = _retrotac_metrics(
        constants, generated_smiles, metrics, unavailable
    )

    # fcd, against the test split.
    from ._unconditional import _compute_fcd

    if test_smiles:
        # Both sides through the same canonicalization with the same isomeric
        # flag. ChemNet reads SMILES characters, so a flattened generated set
        # against a raw stereo-bearing reference is a distribution shift rather
        # than a comparison.
        isomeric = _isomeric(constants)
        result = _compute_fcd(
            [
                s
                for s in _core.canonical_smiles(generated_smiles, isomeric=isomeric)
                if s
            ],
            [s for s in _core.canonical_smiles(test_smiles, isomeric=isomeric) if s],
        )
        metrics["fcd"] = result["value"]
        metrics["fcd_n_generated"] = result["n_generated"]
        metrics["fcd_n_reference"] = result["n_reference"]
        if result["value"] is None:
            unavailable["fcd"] = result["reason"]
        elif result["biased"]:
            # A supporting field in `metrics`, not an entry in `unavailable`.
            # `fcd` is not null here, and `unavailable` is keyed by metric, so
            # an `fcd_comparability` entry with no `fcd_comparability` metric
            # beside it broke any reader that loops the one and indexes the
            # other -- which the HTML report and the cross-seed aggregator both
            # do.
            metrics["fcd_comparability"] = (
                f"computed from {result['n_generated']} generated against "
                f"{result['n_reference']} reference molecules, which is above "
                "the floor but below the 10,000 published values use. "
                "Comparable between our own runs, not to a published number."
            )
    else:
        metrics["fcd"] = None
        metrics["fcd_n_generated"] = 0
        metrics["fcd_n_reference"] = 0
        # `not_configured`, not `not_applicable_to_job_type`: FCD is applicable
        # to a generate job -- it is AGENTS.md's headline unconditional number
        # -- and the reason it is missing is that nobody pointed the job at a
        # test split.
        unavailable["fcd"] = f"not_configured: no test split at {constants.test_set}"

    # Whole-sample component metrics, for bifunctional datasets only.
    _component_metrics(constants, generated_smiles, metrics, unavailable)

    # Conditional metrics: only when this checkpoint was conditioned and the
    # job said what to ask of it. Which set is defined depends on what the
    # condition is. `condition_classes` declares the condition to be a class
    # label, and AGENTS.md gives the continuous metrics no definition in that
    # case: a success rate within a tolerance of 1.0 on a one-hot column
    # measures whether the model echoed its own input.
    conditions_for_report: list = []
    requested_conditions = getattr(constants, "sample_conditions", None)
    if getattr(constants, "condition_dim", 0) > 0 and requested_conditions:
        if getattr(constants, "condition_classes", None):
            metrics.update(
                _categorical_condition_metrics(
                    constants,
                    generated_smiles,
                    unavailable,
                    per_class_nll=per_class_nll,
                )
            )
        else:
            metrics.update(
                _condition_metrics(
                    constants,
                    generated_smiles,
                    requested_conditions,
                    unavailable,
                    conditions_for_report,
                )
            )

    # `_blocked` is not called here. Its whole body is under
    # `if goal_directed`, so this call did nothing, and a `generate` job is not
    # a goal-directed one.

    _efficiency_metrics(
        metrics,
        unavailable,
        model=model,
        inference_seconds=inference_seconds,
        n_sampled=constants.n_samples,
    )

    unique_valid = sorted(
        {
            s
            for s in _core.canonical_smiles(
                generated_smiles, isomeric=_isomeric(constants)
            )
            if s
        }
    )

    # Triage, and every metric again over what survives it. Both sets are
    # reported and neither replaces the other: the unfiltered set says what the
    # model produces, which is what a generative result is, and the filtered
    # set says what survives triage, which is what a project would carry
    # forward. A paper quoting only the filtered numbers describes the filter;
    # one quoting only the unfiltered numbers describes something nobody would
    # make.
    _filtered_metrics(
        constants,
        unique_valid,
        metrics,
        unavailable,
        training_smiles=training_smiles,
        retrotac_by_smiles=retrotac_by_smiles,
    )

    def draw(written: dict) -> list:
        from . import _figures

        paths = _figures.generate_figures(
            constants.results_dir,
            written,
            unique_valid,
            # Canonicalized and sorted, which is the form `_core` keyed its
            # max-similarity memo on. Passing the raw list meant the figure's
            # reference digest differed from the metric's, so the whole
            # training-similarity computation ran a second time instead of
            # reading the values already in hand.
            sorted(
                {
                    s
                    for s in _core.canonical_smiles(
                        training_smiles, isomeric=_isomeric(constants)
                    )
                    if s
                }
            ),
            test_smiles,
        )
        if getattr(constants, "condition_dim", 0) > 0:
            paths += _figures.conditional_figures(
                constants.results_dir, written, conditions_for_report
            )
        return paths

    _finish(
        constants,
        metrics,
        unavailable,
        grid_smiles=unique_valid,
        conditions=conditions_for_report or None,
        draw=draw,
    )


def requested_per_molecule(constants, property_name: str, n_molecules: int) -> list:
    """
    The value requested of each generated molecule, in generation order.

    A stratified run asks for a different value per batch, so the request is
    not a single scalar and `condition_coverage_<property>` needs to know which
    molecule was asked for what. `results/condition_requests.json` records one
    request per batch and `.valid` records each written molecule's index in the
    generated set, so the two together recover it.

    Returns [] when the job did not stratify, and the caller then uses the
    single configured value. But a file that EXISTS and cannot be used raises:
    returning [] for a corrupt `condition_requests.json`, or for a
    `molecules.valid` that does not line up, sent the caller down the
    single-scalar branch, so every molecule was scored against one value it was
    never asked for. `condition_success_rate_<property>` and
    `condition_mae_<property>` then came out as numbers, and
    `condition_coverage_<property>` collapsed into whichever decile that value
    falls in, with nothing in metrics.json recording it -- the failure was
    invisible in exactly the case where a number comes out.
    """
    requests_path = Path(constants.results_dir) / "condition_requests.json"
    valid_path = Path(constants.results_dir) / "molecules.valid"
    if not requests_path.exists() or not valid_path.exists():
        return []
    try:
        requests = json.loads(requests_path.read_text())
        indices = [int(line) for line in valid_path.read_text().split()]
    except (json.JSONDecodeError, ValueError) as error:
        raise MissingInput(
            f"{requests_path} or {valid_path} exists but could not be read "
            f"({error}). They record which value was requested of each "
            "generated molecule, so without them every conditional metric "
            "would be scored against a value no molecule was asked for."
        ) from error
    if not requests:
        raise MissingInput(
            f"{requests_path} exists and records no request, so there is "
            "nothing to say what was asked of each generated molecule."
        )
    if len(indices) != n_molecules:
        raise MissingInput(
            f"{valid_path} lists {len(indices)} valid molecules while the "
            f"sample holds {n_molecules}. The two are parallel by construction "
            "-- one line per written molecule -- so a mismatch means one of "
            "them is from a different run, and pairing them would score each "
            "molecule against another molecule's request."
        )

    batch_size = max(1, int(constants.batch_size))
    out: list = []
    for index in indices:
        request = requests[min(index // batch_size, len(requests) - 1)]
        value = request.get(property_name)
        out.append(float(value) if value is not None else None)
    return out


def _condition_metrics(
    constants, generated_smiles, requested_conditions, unavailable, out_conditions
) -> dict:
    """
    `condition_success_rate_<property>` and `condition_coverage_<property>`,
    with the unconditional baseline when one is declared.
    """
    from ._conditions import compute_continuous_condition_metrics
    from ._properties import PROPERTY_REGISTRY

    tolerances = getattr(constants, "condition_tolerance", None) or {}
    baseline_dir = getattr(constants, "baseline_results_dir", None)
    baseline_smiles = read_smiles(f"{baseline_dir}") if baseline_dir else []
    if baseline_smiles:
        _check_baseline_comparable(constants, baseline_dir)
        # Canonicalized and deduplicated exactly as the conditional sample is
        # below. It used to be the raw file contents, so the metric was over
        # unique valid molecules while its baseline was over the raw sample --
        # duplicates and unparseable lines included. A mode-collapsed
        # unconditional baseline was then weighted by its own duplicates, and
        # the conditional-minus-baseline gap, which AGENTS.md calls the entire
        # claim, carried a bias nothing recorded.
        baseline_smiles = list(
            dict.fromkeys(
                s
                for s in _core.canonical_smiles(
                    baseline_smiles, isomeric=_isomeric(constants)
                )
                if s
            )
        )

    results: dict = {}
    # In generation order, not sorted, because each molecule's requested value
    # is looked up by its position. Deduplicated while keeping the first
    # occurrence: AGENTS.md denominates every other property rate over unique
    # valid molecules, and counting duplicates would let a model lift the rate
    # by repeating one on-target molecule.
    ordered = [
        s
        for s in _core.canonical_smiles(generated_smiles, isomeric=_isomeric(constants))
        if s
    ]
    seen: set = set()
    keep_positions: list = []
    achieved_smiles: list = []
    for position, smi in enumerate(ordered):
        if smi in seen:
            continue
        seen.add(smi)
        keep_positions.append(position)
        achieved_smiles.append(smi)
    from rdkit import Chem

    def unavailable_group(name: str, category: str, reason: str) -> None:
        """
        Record the whole continuous group for one property as a categorized
        null.

        Every bail-out used to set only `condition_success_rate_<property>`, so
        a property that could not be measured left `condition_mae_` and
        `condition_coverage_` absent from metrics.json rather than present and
        null. A key that is missing cannot be told from a key nobody defined,
        which is what the envelope exists to prevent.
        """
        for metric in (
            f"condition_success_rate_{name}",
            f"condition_mae_{name}",
            f"condition_coverage_{name}",
        ):
            results[metric] = None
            unavailable[metric] = f"{category}: {reason}"

    for name, requested_value in requested_conditions.items():
        fn = PROPERTY_REGISTRY.get(name.lower())
        if fn is None:
            unavailable_group(
                name,
                "not_applicable_to_job_type",
                f"no property function named {name}, so the achieved value "
                f"cannot be computed; known: {', '.join(sorted(PROPERTY_REGISTRY))}. "
                "A one-hot class label is a categorical condition, and the "
                "continuous metrics have no definition for it.",
            )
            continue
        tolerance = tolerances.get(name) if isinstance(tolerances, dict) else tolerances
        if tolerance is None:
            unavailable_group(
                name,
                "not_applicable_to_job_type",
                f"condition_tolerance is unset for {name}; the metric is "
                "defined as the fraction within a tolerance of the requested "
                "value",
            )
            continue

        achieved = []
        for smi in achieved_smiles:
            mol = Chem.MolFromSmiles(smi)
            achieved.append(fn(mol) if mol is not None else None)

        per_molecule = requested_per_molecule(constants, name, len(ordered))
        if per_molecule:
            requested = [per_molecule[i] for i in keep_positions]
        elif isinstance(requested_value, (int, float)):
            # The job asked one value of everything, so every molecule shares it.
            requested = [float(requested_value)] * len(achieved)
        else:
            # A sentinel such as `from_train` means the value differs per batch
            # and is recoverable only from results/condition_requests.json
            # together with molecules.valid. When those do not line up, there
            # is no requested value to compare against, and coercing the
            # sentinel to a float raised instead of saying so.
            unavailable_group(
                name,
                "not_applicable_to_job_type",
                f"sample_conditions.{name} is '{requested_value}', so the "
                "value asked of each molecule comes from "
                "results/condition_requests.json, and that could not be "
                "matched to the generated molecules. It needs one request per "
                "batch and a molecules.valid whose length equals the number "
                "of valid molecules.",
            )
            continue
        for smi, want, got in zip(achieved_smiles, requested, achieved):
            if got is not None and want is not None:
                out_conditions.append((smi, float(want), float(got)))

        _, training_values = read_smiles_with_property(constants.training_set, name)
        if not training_values:
            unavailable[f"condition_coverage_{name}"] = (
                f"not_configured: the training split at {constants.training_set} "
                f"carries no {name} column, so its deciles are unknown"
            )
        try:
            results.update(
                compute_continuous_condition_metrics(
                    name,
                    requested,
                    achieved,
                    float(tolerance),
                    training_values,
                    baseline_requested=(
                        [float(requested_value)] * len(baseline_smiles)
                        if baseline_smiles and isinstance(requested_value, (int, float))
                        else None
                    ),
                    # Parsed once per molecule, not twice, and the whole list
                    # is built once per property rather than rebuilt inside the
                    # expression: `Chem.MolFromSmiles(s)` appeared in both the
                    # test and the value, so two conditioned properties cost
                    # four passes over the baseline sample.
                    baseline_achieved=(
                        [
                            (fn(mol) if mol is not None else None)
                            for mol in (Chem.MolFromSmiles(s) for s in baseline_smiles)
                        ]
                        if baseline_smiles
                        else None
                    ),
                )
            )
        except MissingInput as error:
            unavailable_group(name, "insufficient_sample", " ".join(str(error).split()))
        reason = results.pop("_coverage_unavailable_reason", None)
        if reason:
            unavailable[f"condition_coverage_{name}"] = reason
        if not baseline_smiles:
            baseline_reason = (
                "not_configured: no unconditional baseline sample is declared; set "
                "baseline_results_dir to the .smi of the same model trained "
                "without conditioning and sampled the same way"
            )
            for baseline_key in (
                f"baseline_condition_success_rate_{name}",
                f"baseline_condition_mae_{name}",
            ):
                results[baseline_key] = None
                unavailable[baseline_key] = baseline_reason
    return results


def _requested_labels(constants, class_names: list, n_molecules: int) -> list:
    """
    The class asked of each generated molecule, in generation order.

    A stratified categorical run cycles the one-hot across batches, so the
    request is not one class for the whole sample and every per-class number
    depends on recovering which molecule was asked for what.
    `results/condition_requests.json` holds one request per batch and
    `molecules.valid` each written molecule's index, which together give the
    per-molecule answer; a job that asked one class of everything falls back to
    that class.
    """
    from ._conditions import requested_label

    per_class = {
        name: requested_per_molecule(constants, name, n_molecules)
        for name in class_names
    }
    if all(per_class[name] for name in class_names):
        out: list = []
        for index in range(n_molecules):
            one_hot = {name: per_class[name][index] for name in class_names}
            out.append(requested_label(one_hot, class_names))
        return out

    # `all_classes` is recoverable only from condition_requests.json together
    # with molecules.valid, and we are here because those did not line up --
    # usually because the run produced no valid molecule at all. There is no
    # class to fall back to, so every molecule is unlabelled and the caller
    # reports the block as a categorized null rather than attributing the whole
    # sample to one class.
    one_hot = getattr(constants, "sample_conditions", None)
    if not isinstance(one_hot, dict):
        return [None] * n_molecules
    return [requested_label(one_hot, class_names)] * n_molecules


def _categorical_condition_metrics(
    constants,
    generated_smiles: list,
    unavailable: dict,
    *,
    per_class_nll: dict | None = None,
) -> dict:
    """
    The categorical conditional block: the macro-averaged metrics, the
    per-class breakdown, and both baselines.

    AGENTS.md's continuous metrics have no definition for a class label, so
    this replaces them rather than running alongside: a success rate within a
    tolerance of 1.0 on a one-hot column measures whether the model echoed its
    own input, not whether it generated that class's chemistry.
    """
    from ._components import (
        compute_class_warhead_metrics,
        warhead_records,
    )
    from ._conditions import (
        categorical_block,
        delta_nll,
        posthoc_filter_baseline,
    )

    class_names = list(getattr(constants, "condition_classes", None) or [])
    isomeric = _isomeric(constants)
    results: dict = {}

    # Read ONCE for the three `categorical_block` calls below. Each of them
    # used to call `read_novelty_reference` itself, so the reference corpora
    # were read off disk three times per job on top of the whole-sample read.
    # On a PROTAC transfer lineage that is the 1,298,401-molecule synthetic
    # library plus the 21,407 real degraders, four times -- a few hundred
    # megabytes of `.smi` and, since `categorical_block` canonicalizes what it
    # is given, several minutes of RDKit per extra pass.
    novelty_reference = read_novelty_reference(constants)[0]

    ordered = [
        s for s in _core.canonical_smiles(generated_smiles, isomeric=isomeric) if s
    ]
    labels = _requested_labels(constants, class_names, len(ordered))

    # Deduplicated keeping the first occurrence, as the continuous path does:
    # every rate here is over unique valid molecules, and counting duplicates
    # would let a model lift class_match_rate by repeating one on-class
    # molecule.
    seen: set = set()
    sample_smiles: list = []
    sample_labels: list = []
    for smi, label in zip(ordered, labels):
        if smi in seen:
            continue
        seen.add(smi)
        sample_smiles.append(smi)
        sample_labels.append(label)

    train_smiles, train_labels = read_smiles_with_labels(
        constants.training_set, class_names
    )
    training_by_label: dict = {name: [] for name in class_names}
    for smi, label in zip(train_smiles, train_labels):
        if label in training_by_label:
            training_by_label[label].append(smi)

    test_smiles, test_labels = read_smiles_with_labels(constants.test_set, class_names)
    reference_pool = [
        (smi, label) for smi, label in zip(test_smiles, test_labels) if label
    ]

    # delta_nll first, and outside everything that depends on the generated
    # sample. It is a property of the model and the held-out split: it asks
    # whether a test molecule of class p is more likely under condition p
    # than under the competing conditions, and a run that generated nothing
    # valid still has that number. Reporting it as unavailable because the
    # sample was empty would hide the one measurement that survived.
    #
    # It needs the model's NLL for a held-out molecule under each candidate
    # class, which is k forward passes per molecule. The generation phase
    # computes it and hands it over, because metrics/ holds no model.
    if per_class_nll and per_class_nll.get("per_molecule"):
        results["delta_nll"] = delta_nll(
            {int(k): v for k, v in per_class_nll["per_molecule"].items()},
            per_class_nll["true_labels"],
            alternative_labels={
                int(k): set(v)
                for k, v in (per_class_nll.get("alternatives") or {}).items()
            },
        )
        results["delta_nll_n_molecules"] = len(per_class_nll["per_molecule"])
        results["delta_nll_n_alternatives_excluded"] = int(
            per_class_nll.get("n_alternatives_excluded", 0)
        )
        if results["delta_nll"] is None:
            unavailable["delta_nll"] = (
                "insufficient_sample: no held-out molecule had both its own "
                "class and a competing class to compare against"
            )
    else:
        results["delta_nll"] = None
        unavailable["delta_nll"] = (
            "insufficient_sample: delta_nll needs the model's NLL for each "
            "held-out molecule under each class in the panel, and the "
            "generation phase produced none. It requires a test split carrying "
            "the class columns and a preprocessed test HDF5."
        )

    def group_unavailable(category: str, reason: str) -> dict:
        """
        Every sample-dependent key in the block as a categorized null.

        It updates `results` and returns it rather than returning only the
        nulls: returning a fresh dictionary discarded `delta_nll` and its two
        supporting fields, which are computed above and do not depend on the
        sample at all.
        """
        for key in (
            "class_match_median",
            "class_match_rate",
            "class_selectivity_margin",
            "delta_nll",
            "warhead_novelty_in_class",
            *[f"knn_purity_{k}" for k in (5, 10, 20)],
        ):
            if results.get(key) is not None:
                continue
            results[key] = None
            unavailable[key] = f"{category}: {reason}"
        return results

    if not class_names:
        return group_unavailable(
            "not_applicable_to_job_type",
            "condition_classes is unset, so the panel's classes are unknown",
        )
    if not any(training_by_label.values()):
        return group_unavailable(
            "insufficient_sample",
            f"the training split at {constants.training_set} carries no "
            f"single-label molecule for any of {class_names}; the categorical "
            "metrics are all measured against that class's training chemistry",
        )
    if not any(label for label in sample_labels):
        return group_unavailable(
            "insufficient_sample",
            f"none of the {len(sample_smiles)} unique valid molecules could be "
            "attributed to a requested class. Every categorical metric is "
            "per-class, so there is nothing to compute. A run that produced no "
            "valid molecule lands here, as does one whose "
            "results/condition_requests.json and molecules.valid do not line up.",
        )
    if not reference_pool:
        unavailable["knn_reference_pool_size"] = (
            "insufficient_sample: the test split at "
            f"{constants.test_set} carries no labeled molecule, so there is "
            "no held-out pool for knn_purity"
        )

    threshold = float(
        getattr(constants, "class_match_threshold", CLASS_MATCH_THRESHOLD)
    )
    metrics, block_unavailable, per_class = categorical_block(
        sample_smiles,
        sample_labels,
        class_names,
        training_by_label,
        reference_pool,
        threshold=threshold,
        training_smiles=novelty_reference,
        isomeric=isomeric,
    )
    results.update(metrics)
    unavailable.update(block_unavailable)

    # The per-class warhead table, for a bifunctional dataset. This is the half
    # of warhead_* that is conditional: the whole-sample half is in
    # _component_metrics and stays whole-sample.
    warhead_rows: dict = {}
    if getattr(constants, "bifunctional", False):
        warheads_by_label: dict = {name: [] for name in class_names}
        try:
            for name in class_names:
                for record in warhead_records(
                    _subsample(training_by_label[name], constants)
                ):
                    if record["status"] == "ok":
                        warheads_by_label[name].append(record["warhead"])
            # One seeded subsample over the whole sample, partitioned by class.
            # `sample_smiles` is the unique valid canonical sample, so this is
            # byte for byte the draw `_component_metrics` already decomposed
            # and every molecule here is an on-disk cache hit: the per-class
            # table costs no decomposition at all.
            #
            # Subsampling per class instead drew up to COMPONENT_SAMPLE_SIZE
            # for every class -- three times the one documented budget on a
            # three-class panel, the whole sample on a panel of five or more --
            # and drew molecules the whole-sample pass had not drawn, so the
            # cache could not absorb them either. At the measured 0.483 s per
            # molecule pooled that was about 50 minutes of splitter time
            # instead of none, for rates a 2,000-molecule draw already pins to
            # well under a percentage point.
            subsample = set(_subsample(sample_smiles, constants))
            for name in class_names:
                molecules = [
                    smi
                    for smi, label in zip(sample_smiles, sample_labels)
                    if label == name
                ]
                records = warhead_records([s for s in molecules if s in subsample])
                row, row_unavailable = compute_class_warhead_metrics(
                    records,
                    warheads_by_label[name],
                    n_unique_valid=len(set(molecules)),
                    isomeric=isomeric,
                    # The conditional half of warhead_*: the whole panel's
                    # training warheads, because a selectivity margin is the
                    # on-class similarity minus the best off-class one.
                    training_warheads_by_label=warheads_by_label,
                    class_match_threshold=threshold,
                    requested_class=name,
                )
                warhead_rows[name] = row
                # The row's keys are already AGENTS.md's names, so the class
                # suffix is all that is added. Prefixing them a second time
                # produced warhead_warhead_usable_rate_<class>.
                for key, value in row.items():
                    results[f"{key}_{name}"] = value
                for key, reason in row_unavailable.items():
                    unavailable[f"{key}_{name}"] = reason

            # Only `warhead_novelty_in_class` gets a macro-average under its
            # bare name. The other four rates already have that name at the
            # whole-sample level, computed over the whole sample rather than as
            # a mean over classes, and two different numbers under one key is
            # the thing the flat dictionary cannot survive. Their per-class
            # values are there with the suffix; their panel-level value is the
            # whole-sample one.
            # The three conditional warhead keys get one too, for the same
            # reason: they have no whole-sample twin, because "the match to the
            # requested class" is only defined per class.
            for key in (
                "warhead_novelty_in_class",
                "warhead_class_match_median",
                "warhead_class_match_rate",
                "warhead_class_selectivity_margin",
            ):
                sampled = [
                    name
                    for name, row in warhead_rows.items()
                    if row.get(key) is not None
                ]
                # Macro-average over the whole panel or not at all, as with the
                # whole-molecule keys: one class's value under the panel's name
                # is not the panel's number.
                if len(sampled) == len(class_names) and class_names:
                    results[key] = float(
                        sum(warhead_rows[name][key] for name in sampled) / len(sampled)
                    )
                else:
                    results[key] = None
                    unavailable[key] = (
                        f"insufficient_sample: {key} is the macro-average over "
                        f"the panel {class_names}, and only {sampled} produced "
                        "a value. The per-class keys carry what was measured."
                    )
            # `component_sample_size` and `component_sample_seed` are not set
            # here. `_component_metrics` runs first and writes the size it
            # actually decomposed, `min(COMPONENT_SAMPLE_SIZE, len(sample))`;
            # this block's dict is merged over that one, so setting the bare
            # constant here overwrote a measured value with a wrong one and
            # every bifunctional conditional job reported 2,000 whatever it had
            # decomposed -- in a field whose only purpose is to let a reader
            # denominate the rates beside it.
        except MissingInput as error:
            reason = _forwarded(error, "optional_tool_missing")
            for name in class_names:
                for key in (
                    "split_success_rate",
                    "warhead_usable_rate",
                    "warhead_uniqueness",
                    "warhead_diversity",
                    "warhead_novelty_in_class",
                    "warhead_class_match_median",
                    "warhead_class_match_rate",
                    "warhead_class_selectivity_margin",
                ):
                    results[f"{key}_{name}"] = None
                    unavailable[f"{key}_{name}"] = reason
            for key in (
                "warhead_novelty_in_class",
                "warhead_class_match_median",
                "warhead_class_match_rate",
                "warhead_class_selectivity_margin",
            ):
                results[key] = None
                unavailable[key] = reason

    # Baseline 1: the training molecules of the requested label, sampled to the
    # same N per class. The retrieval ceiling.
    import random as _random

    rng = _random.Random(int(getattr(constants, "seed", 0) or 0))
    counts = {
        name: sum(1 for label in sample_labels if label == name) for name in class_names
    }
    lookup_smiles: list = []
    lookup_labels: list = []
    for name in class_names:
        pool = training_by_label[name]
        want = min(counts[name], len(pool))
        for smi in rng.sample(pool, want) if want else []:
            lookup_smiles.append(smi)
            lookup_labels.append(name)
    if lookup_smiles:
        lookup, lookup_unavailable, lookup_per_class = categorical_block(
            lookup_smiles,
            lookup_labels,
            class_names,
            training_by_label,
            reference_pool,
            threshold=threshold,
            training_smiles=novelty_reference,
            isomeric=isomeric,
        )
        for key, value in lookup.items():
            results[f"baseline_lookup_{key}"] = value
        for key, reason in lookup_unavailable.items():
            unavailable[f"baseline_lookup_{key}"] = reason
    else:
        lookup_per_class = {}
        results["baseline_lookup_class_selectivity_margin"] = None
        unavailable["baseline_lookup_class_selectivity_margin"] = (
            "insufficient_sample: no training molecule carries any class in the "
            "panel, so there is nothing to draw the lookup baseline from"
        )

    # Baseline 2: the unconditional model sampled the same way and reranked per
    # class. This is the one that can falsify the conditional claim.
    baseline_dir = getattr(constants, "baseline_results_dir", None)
    baseline_smiles = read_smiles(f"{baseline_dir}") if baseline_dir else []
    posthoc_per_class: dict = {}
    if baseline_smiles:
        _check_baseline_comparable(constants, baseline_dir)
        try:
            posthoc_smiles, posthoc_labels = posthoc_filter_baseline(
                baseline_smiles, class_names, training_by_label, counts
            )
            posthoc, posthoc_unavailable, posthoc_per_class = categorical_block(
                posthoc_smiles,
                posthoc_labels,
                class_names,
                training_by_label,
                reference_pool,
                threshold=threshold,
                training_smiles=novelty_reference,
                isomeric=isomeric,
            )
            for key, value in posthoc.items():
                results[f"baseline_posthoc_{key}"] = value
            for key, reason in posthoc_unavailable.items():
                unavailable[f"baseline_posthoc_{key}"] = reason
        except MissingInput as error:
            results["baseline_posthoc_class_selectivity_margin"] = None
            unavailable["baseline_posthoc_class_selectivity_margin"] = (
                "insufficient_sample: " + " ".join(str(error).split())
            )
    else:
        for key in (
            "baseline_posthoc_class_match_median",
            "baseline_posthoc_class_match_rate",
            "baseline_posthoc_class_selectivity_margin",
        ):
            results[key] = None
            unavailable[key] = (
                "not_configured: the post-hoc filter baseline needs "
                "an unconditional sample from the same architecture to rerank; "
                "set baseline_results_dir to its molecules.smi. Without it the "
                "conditional numbers cannot be falsified, only reported."
            )

    # The per-class table in full, beside metrics.json rather than inside it.
    table = {
        "class_panel": class_names,
        "class_match_threshold": threshold,
        "conditional": per_class,
        "baseline_lookup": lookup_per_class,
        "baseline_posthoc": posthoc_per_class,
        "warheads": warhead_rows,
    }
    path = Path(constants.results_dir) / "condition_per_class.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")
    return results


def _subsample(smiles: list, constants) -> list:
    """
    At most `COMPONENT_SAMPLE_SIZE` molecules, drawn with the job's own seed.

    Decomposition costs seconds per molecule, so a component rate over a full
    10,000-molecule sample is hours of wall clock for a number that a seeded
    2,000-molecule subsample pins to well under a percentage point. The size
    and seed are reported next to the rates.
    """
    import random as _random

    from ._components import COMPONENT_SAMPLE_SIZE

    unique = sorted(set(s for s in smiles if s))
    if len(unique) <= COMPONENT_SAMPLE_SIZE:
        return unique
    return _random.Random(int(getattr(constants, "seed", 0) or 0)).sample(
        unique, COMPONENT_SAMPLE_SIZE
    )


def evaluate_goal_directed(
    constants,
    *,
    generated_smiles: list,
    n_generated: int,
    scores: list,
    optimization_log: list,
    model=None,
    train_wall_clock_s: float | None = None,
    stalled_under_budget: bool = False,
) -> None:
    """
    metrics.json and report.html for a `goal_directed` job.

    No core metric table. `validity`, `uniqueness`, `novelty`, `vun`,
    `internal_diversity`, `scaffold_diversity`, `sa_score_*` and the component
    block are not emitted here, and that is deliberate. `generated_smiles` is
    the optimization trajectory -- every learning step's batch, so at the shipped
    settings roughly 51,200 molecules drawn from 200 different policies -- while
    `AGENTS.md` takes generation-quality metrics from "a fresh sample from the
    best agent, because that is the model you would deploy", says training jobs
    do not compute the core metric table, and says no experiment reports metrics
    from a trajectory. Because the `metrics` block is flat and the key names are
    fixed by their definitions, emitting them here put numbers that mean one
    thing under names that mean another, and `scripts/aggregate-seeds.py`
    aggregates every key it finds, so they landed in `aggregate.json` beside the
    sample values with nothing marking the difference. Each experiment's
    `instructions.md` names the `generate` job that produces the core table.

    What belongs here is what spending oracle calls means: the budget-indexed
    metrics, the top-100 metrics, `success_rate`, the baseline comparisons and
    model efficiency.
    """
    metrics: dict = {}
    unavailable: dict = {}

    # Unique valid molecules with their best score, which is the denominator
    # AGENTS.md gives success_rate.
    best_by_smiles: dict = {}
    for smi, score in zip(
        _core.canonical_smiles(generated_smiles, isomeric=_isomeric(constants)), scores
    ):
        if smi is None:
            continue
        if smi not in best_by_smiles or score > best_by_smiles[smi]:
            best_by_smiles[smi] = float(score)
    scored = sorted(best_by_smiles.items())

    retrotac_by_smiles = _retrotac_metrics(
        constants, generated_smiles, metrics, unavailable
    )

    threshold = _success_threshold(constants)
    metrics.update(
        _budget.compute_set_level_metrics(
            scored,
            threshold,
            retrotac_by_smiles=retrotac_by_smiles or None,
        )
    )
    metrics["success_threshold"] = threshold
    # The words behind the threshold. AGENTS.md requires it as a supporting
    # field, five job configs set it, and nothing carried it into metrics.json,
    # so a table showed a success rate with no statement of what was counted.
    definition = getattr(constants, "success_definition", None)
    metrics["success_definition"] = definition or None
    if not definition:
        unavailable["success_definition"] = (
            "not_implemented: this experiment's config does not set "
            "success_definition, so nothing records in words what success_rate "
            "counted"
        )

    # top100_warhead_scaffold_count, for a bifunctional dataset only. Emitted
    # nowhere else, as with the retrotac_* keys: off a bifunctional dataset
    # there is nothing to decompose, and a key reporting null for every
    # drug-like run would say nothing. The whole-molecule
    # top100_scaffold_count stays beside it and is expected to be
    # uninformative there, which is the reason this key exists.
    if getattr(constants, "bifunctional", False):
        from ._components import compute_top100_warhead_scaffolds

        try:
            warhead_scaffolds = compute_top100_warhead_scaffolds(
                [smi for smi, _ in _budget.top100(scored)]
            )
            metrics.update(warhead_scaffolds)
            if warhead_scaffolds["top100_warhead_scaffold_count"] is None:
                unavailable["top100_warhead_scaffold_count"] = (
                    "insufficient_sample: PROTAC-Splitter decomposed none of "
                    f"the {min(len(scored), 100)} highest-scoring molecules, "
                    "so there are no target-binding components to count "
                    "scaffolds over"
                )
        except MissingInput as error:
            split_reason = _forwarded(error, "optional_tool_missing")
            for key in (
                "top100_warhead_scaffold_count",
                "top100_split_success_rate",
            ):
                metrics[key] = None
                unavailable[key] = split_reason

    try:
        metrics.update(_budget.compute_at_budget_metrics(optimization_log))
        metrics["auc_top10"] = _budget.compute_auc_top10(
            optimization_log, finish=not stalled_under_budget, budget=10000
        )
        # Reported alongside `auc_top10` because Saturn's published PMO figures
        # use a 1,000-call budget; integrated over the same trajectory.
        max_calls = max((calls for calls, _ in optimization_log), default=0)
        metrics["auc_top10_at_1k"] = _budget.compute_auc_top10(
            optimization_log,
            finish=not (stalled_under_budget and max_calls < 1000),
            budget=1000,
        )
        calls_hit = _budget.compute_calls_to_threshold(optimization_log, threshold)
        metrics["calls_to_threshold"] = calls_hit
        if calls_hit is None:
            unavailable["calls_to_threshold"] = (
                "undefined_for_this_run: top-10 mean score did not reach "
                f"success_threshold ({threshold}) within the oracle budget"
            )
    except MissingInput as error:
        reason = _forwarded(error, "not_configured")
        for label in _budget.BUDGETS:
            for key in (
                f"best_at_{label}",
                f"top10_mean_at_{label}",
                f"top100_mean_at_{label}",
            ):
                metrics[key] = None
                unavailable[key] = reason
        for key in ("auc_top10", "auc_top10_at_1k", "calls_to_threshold"):
            metrics[key] = None
            unavailable[key] = reason

    _screening_baseline(constants, metrics, unavailable)
    _external_baseline(constants, metrics, unavailable)

    # The surrogate pair and the applicability-domain check.
    _surrogate_pair_metrics(constants, scored, metrics, unavailable)

    _blocked(
        metrics,
        unavailable,
        goal_directed=True,
        bifunctional=bool(getattr(constants, "bifunctional", False)),
    )

    _efficiency_metrics(
        metrics, unavailable, model=model, train_wall_clock_s=train_wall_clock_s
    )

    def draw(written: dict) -> list:
        from . import _figures

        return _figures.goal_directed_figures(
            constants.results_dir,
            written,
            str(Path(constants.logs_dir) / "score.log"),
            optimization_log,
        )

    _finish(
        constants,
        metrics,
        unavailable,
        grid_smiles=[smi for smi, _ in scored],
        scored=scored,
        draw=draw,
    )


def evaluate_training(
    constants,
    *,
    model=None,
    train_wall_clock_s: float | None = None,
    nll: dict | None = None,
    uc_jsd: float | None = None,
) -> None:
    """
    metrics.json and report.html for an `unconditional` or `conditional` job.

    A training job samples molecules only to score itself, so the molecule-level
    tables belong to the `generate` job that follows it. What belongs here is
    the model: its size, what it cost, and the likelihood numbers.

    `nll_train`, `nll_validation` and `nll_test` are per molecule, summed
    over construction actions -- the molecule's negative log-likelihood under
    the model, not a per-action or per-token average. They are comparable
    across the three splits of one dataset, which is what the three keys are
    for, and not across datasets whose molecules differ in size.
    """
    metrics: dict = {}
    unavailable: dict = {}

    _efficiency_metrics(
        metrics, unavailable, model=model, train_wall_clock_s=train_wall_clock_s
    )

    for key in ("nll_train", "nll_validation", "nll_test"):
        value = (nll or {}).get(key)
        metrics[key] = value
        if value is None:
            unavailable[key] = (
                "not_applicable_to_job_type: per-split NLL is computed by a "
                "generate job with sample_mode: evaluate, not during training"
            )
    metrics["uc_jsd"] = uc_jsd
    if uc_jsd is None:
        unavailable["uc_jsd"] = (
            "not_applicable_to_job_type: uc_jsd is computed by a generate job "
            "with sample_mode: evaluate"
        )

    # The fraction of training examples trained with the condition dropped.
    # Supporting field, not a metric: the unconditional baseline of every
    # conditional number is only a real measurement when this is non-zero, so
    # a reader comparing two runs has to be able to see it without opening the
    # config.
    if getattr(constants, "condition_dim", 0) > 0:
        metrics["condition_dropout"] = float(
            getattr(constants, "condition_dropout", 0.0) or 0.0
        )

    _epochs_to_match(constants, metrics, unavailable)

    def draw(_written: dict) -> list:
        from . import _figures

        # A transfer job overlays the from-scratch control, which is the only
        # way the transfer claim is legible: the same final loss reached in
        # fewer epochs is the claim, and one curve cannot show it. The control
        # is the job named by `control_job_dir`, if the experiment declared one.
        control = getattr(constants, "control_job_dir", None)
        return _figures.training_figure(
            constants.results_dir,
            str(Path(constants.logs_dir) / "convergence.log"),
            control_log=(
                str(Path(control) / "logs" / "convergence.log") if control else None
            ),
        )

    _finish(constants, metrics, unavailable, draw=draw)


def _epochs_to_match(constants, metrics: dict, unavailable: dict) -> None:
    """
    `epochs_to_match`: the first epoch at which this run's validation loss
    reaches the control's FINAL validation loss.

    This is the transfer claim's whole content -- "reaches the control's final
    validation loss in fewer epochs and ends below it" -- and it had no
    implementation anywhere, while the manuscript quoted it for all three
    programs. Without it the claim rests on a reader's eye on a figure that was
    also not drawing the control, because `control_job_dir` was unset.

    Null, with its reason, when no control is declared or its log is not
    readable. Null and explicitly reported when this run never reaches the
    control's final loss, which is a real outcome for a transfer arm that is no
    better than from-scratch training and must not read as a missing number.

    The parser is `_figures._read_convergence` rather than a second one here:
    two parsers for one log file is how the two drift apart.
    """
    from ._figures import _read_convergence

    control = getattr(constants, "control_job_dir", None)
    if not control:
        metrics["epochs_to_match"] = None
        unavailable["epochs_to_match"] = (
            "not_configured: this job declares no control_job_dir, so there is "
            "no from-scratch curve to match. Set it on the transfer arm to the "
            "scratch control's job directory; it is also what overlays the "
            "control on the training figure."
        )
        return

    ours = _read_convergence(Path(constants.logs_dir) / "convergence.log").get(
        "validation"
    )
    theirs = _read_convergence(Path(control) / "logs" / "convergence.log").get(
        "validation"
    )
    if not ours or not theirs:
        metrics["epochs_to_match"] = None
        unavailable["epochs_to_match"] = (
            f"insufficient_sample: needs a validation-loss series from both "
            f"this job and the control at {control}; one of the two "
            "convergence logs is missing or carries none."
        )
        return

    target = theirs["y"][-1]
    metrics["epochs_to_match_target_loss"] = target
    metrics["epochs_to_match_control_epochs"] = int(theirs["x"][-1])
    for epoch, loss in zip(ours["x"], ours["y"]):
        if loss <= target:
            metrics["epochs_to_match"] = int(epoch)
            return

    metrics["epochs_to_match"] = None
    unavailable["epochs_to_match"] = (
        f"undefined_for_this_run: this run's validation loss never reached the "
        f"control's final {target:.4f} (best {min(ours['y']):.4f} at epoch "
        f"{int(ours['x'][ours['y'].index(min(ours['y']))])}). That is a real "
        "outcome and not a missing measurement: on this pair, transfer did not "
        "beat training from scratch."
    )


def evaluate_model_scoring(
    constants,
    *,
    nll: dict,
    uc_jsd: float | None,
    model=None,
) -> None:
    """metrics.json and report.html for `generate` with `sample_mode: evaluate`."""
    metrics: dict = dict(nll)
    metrics["uc_jsd"] = uc_jsd
    unavailable: dict = {}
    _efficiency_metrics(metrics, unavailable, model=model)
    _finish(constants, metrics, unavailable)


def _check_baseline_comparable(constants, baseline_smi_path: str) -> None:
    """
    Fail unless the baseline sample was drawn the same way as this one.

    A baseline drawn at a different sample size or under a different seed
    silently changes every conditional comparison, and nothing else in the
    pipeline would notice: the numbers stay plausible and the conclusion moves.
    """
    baseline_metrics = Path(baseline_smi_path).parent / "metrics.json"
    if not baseline_metrics.exists():
        raise ValueError(
            f"baseline_results_dir points at {baseline_smi_path}, but there is "
            f"no metrics.json beside it at {baseline_metrics}.\n"
            "The baseline has to be a completed generate job, so its sample "
            "size and seed can be checked against this one."
        )
    baseline = json.loads(baseline_metrics.read_text())
    their_n = baseline["metrics"].get("n_sampled")
    their_seed = baseline["run"].get("seed")
    if their_n != constants.n_samples or their_seed != constants.seed:
        raise ValueError(
            "The unconditional baseline was not sampled like this job, so the "
            "conditional comparison would not be like for like.\n"
            f"  this job: n_samples={constants.n_samples}, seed={constants.seed}\n"
            f"  baseline: n_samples={their_n}, seed={their_seed}\n"
            f"  baseline: {baseline_metrics}\n"
            "Re-run the baseline generate job with the same n_samples and seed."
        )


def _efficiency_metrics(
    metrics: dict,
    unavailable: dict,
    *,
    model=None,
    train_wall_clock_s: float | None = None,
    inference_seconds: float | None = None,
    n_sampled: int | None = None,
) -> None:
    """
    The four model-efficiency keys, always all four.

    An undefined one records null with its reason rather than being left out,
    because an absent key cannot be told apart from a metric nobody attempted.
    """
    metrics["n_parameters"] = None if model is None else _efficiency.n_parameters(model)
    if model is None:
        unavailable["n_parameters"] = (
            "not_applicable_to_job_type: no model in scope for this job"
        )

    metrics["peak_memory_mb"] = _efficiency.peak_memory_mb()

    metrics["train_wall_clock_s"] = (
        None if train_wall_clock_s is None else float(train_wall_clock_s)
    )
    if train_wall_clock_s is None:
        unavailable["train_wall_clock_s"] = (
            "not_applicable_to_job_type: this job type does not train a model"
        )

    metrics["inference_s_per_10k"] = (
        _efficiency.inference_s_per_10k(inference_seconds, n_sampled)
        if inference_seconds is not None and n_sampled
        else None
    )
    if metrics["inference_s_per_10k"] is None:
        unavailable["inference_s_per_10k"] = (
            "not_applicable_to_job_type: this job type does not sample "
            "molecules, so there is no generation time to rescale"
        )


# The whole-sample component keys, so an unavailable block can name all of
# them with one reason rather than leaving a reader to guess which are defined.
COMPONENT_KEYS = (
    "split_success_rate",
    "warhead_usable_rate",
    "e3_recognizable_rate",
    "warhead_validity",
    "warhead_uniqueness",
    "warhead_novelty",
    "warhead_internal_diversity",
    "warhead_scaffold_diversity",
    "warhead_sa_score_mean",
    "warhead_sa_score_median",
)

# The core table's keys, for the `_filtered` twin of each. AGENTS.md requires
# every sample metric to be reported twice, before and after triage, and every
# null to carry a reason -- so when triage cannot run, these have to be
# categorized nulls. They used to be simply ABSENT: each of `_filtered_metrics`'
# early returns wrote at most two keys and returned, so a battery job, where
# the stack always raises `MissingStage`, emitted `triage_pass_rate` and
# `triage_stages` and nothing else. A reader cannot tell an absent key from one
# nobody implemented, which is the whole point of the envelope.
CORE_FILTERED_KEYS = (
    "validity",
    "uniqueness",
    "novelty",
    "vun",
    "near_duplicate_rate",
    "internal_diversity",
    "scaffold_diversity",
    "sa_score_mean",
    "sa_score_median",
    "filter_pass_rate",
    "Ro5_pass_rate",
    "property_window_rate",
)


def _forwarded(error: Exception, category: str) -> str:
    """
    A `MissingInput` message turned into an `unavailable` reason, with its
    category.

    Every `unavailable` reason must start with `"<category>: "`, because
    `_json._categorize` raises on one that does not -- deliberately, since a
    missing prefix is this repository's bug rather than a condition of the data.
    No `raise MissingInput(...)` in `src/metrics/` or `src/oracles/` carries a
    prefix, though, so every site that forwarded one produced exactly the
    reason that raises. And `_json.collect` runs after the whole sample has been
    generated and scored, so the job wrote no metrics.json, no figures and no
    report at all. Confirmed on the nine committed
    `battery_conditional/jobs/generate_*` configs, none of which declares
    `baseline_results_dir`, and reachable on every absent-PROTAC-Splitter and
    absent-RetroTAC path -- the one AGENTS.md's arrival checklist promises will
    "record an explicit null with the reason and the job still completes".

    The category is passed in because `MissingInput` covers both an absent
    optional tool and an undeclared input, and only the call site knows which.
    """
    if category not in _json.CATEGORIES:
        raise ValueError(
            f"{category!r} is not an unavailable category. "
            f"Use one of: {', '.join(_json.CATEGORIES)}."
        )
    return f"{category}: " + " ".join(str(error).split())


def _null_group(metrics: dict, unavailable: dict, keys, reason: str) -> None:
    """
    Record every key in `keys` as a null carrying one reason.

    `reason` must already carry its `"<category>: "` prefix; `_json._categorize`
    raises on one that does not.
    """
    for key in keys:
        metrics[key] = None
        unavailable[key] = reason


def _filtered_metrics(
    constants,
    unique_valid: list,
    metrics: dict,
    unavailable: dict,
    *,
    training_smiles: list,
    retrotac_by_smiles: dict | None = None,
) -> None:
    """
    The triage pass rates, and the core and component tables recomputed over
    what survives.

    Every surviving key carries a `_filtered` suffix, so the two sets are
    unmistakable in one table. The denominator stays `n_samples`, which is what
    makes `validity_filtered` read as "the fraction of the sample that both
    parsed and survived triage" rather than as a rate over a set whose size
    depends on the filter.

    Not everything has a filtered twin, and the ones that do not are model
    properties rather than sample properties: `nll_*`, `uc_jsd`, the efficiency
    keys and `delta_nll` do not change when molecules are removed from a
    sample they were never computed over.
    """
    from ._filters import TRIAGE_STAGES, MissingStage, triage

    stack = getattr(constants, "triage_stack")
    bifunctional = stack == "bifunctional"

    # The set that enters triage. For a bifunctional dataset the warhead SA
    # gate needs a decomposition, decomposition costs seconds per molecule, and
    # the warheads are therefore served from the seeded component subsample.
    # Triage used to run over the full unique-valid list anyway, so on a
    # 10,000-molecule sample about 8,000 molecules reached the warhead stage
    # with no entry in the dictionary and failed it for want of one: the stage
    # rate and `triage_pass_rate` were capped near 0.2 and every `_filtered`
    # rate was understated roughly fivefold. Worse, the diagnostic inverted --
    # `split_success_rate` is computed over the subsample and stayed healthy,
    # so a dictionary miss read as the chemistry failure it was not.
    #
    # So the bifunctional stack triages exactly the molecules the warheads
    # cover, and the filtered denominators are that subsample rather than
    # `n_samples`. `triage_n_entered` records it, so a `_filtered` rate is
    # always readable against the set it was computed over.
    triage_input = _subsample(unique_valid, constants) if bifunctional else unique_valid

    # The warhead of each molecule, for the bifunctional SA gate. Served from
    # the splitter cache, which the component metrics have already filled.
    warhead_by_smiles: dict = {}
    if bifunctional and triage_input:
        from ._components import warhead_records

        try:
            for record in warhead_records(triage_input):
                if record["status"] == "ok":
                    warhead_by_smiles[record["molecule"]] = record["warhead"]
        except MissingInput as error:
            reason = _forwarded(error, "optional_tool_missing")
            _null_group(
                metrics,
                unavailable,
                ("triage_pass_rate", *(f"{k}_filtered" for k in CORE_FILTERED_KEYS)),
                reason,
            )
            return

    try:
        kept, rates = triage(
            triage_input,
            stack=stack,
            retrotac_by_smiles=retrotac_by_smiles,
            warhead_by_smiles=warhead_by_smiles,
        )
    except MissingStage as error:
        # A declared stage this code cannot compute. Every filtered key is a
        # categorized null naming what is missing; none of them is a number
        # from a stack this dataset did not declare.
        _null_group(
            metrics,
            unavailable,
            ("triage_pass_rate", *(f"{k}_filtered" for k in CORE_FILTERED_KEYS)),
            "not_implemented: " + " ".join(str(error).split()),
        )
        # The stages that DID run keep their pass rates. They are real
        # measurements over the whole sample, and discarding them meant the
        # battery stack paid for a fluorine scan of up to 60,000 molecules and
        # reported nothing from it.
        metrics.update(error.rates)
        metrics["triage_stages"] = list(TRIAGE_STAGES[stack])
        return
    metrics.update(rates)

    if not kept:
        # Null, not 0.0. A non-null value carrying an `insufficient_sample`
        # reason left a reader unable to tell whether the 0.0 was a
        # measurement, and the envelope's contract is that a null and a reason
        # go together.
        _null_group(
            metrics,
            unavailable,
            (f"{k}_filtered" for k in CORE_FILTERED_KEYS),
            "insufficient_sample: no unique valid molecule survived triage "
            f"({' then '.join(rates['triage_stages'])}), which on a weak model "
            "is a real outcome rather than a bug",
        )
        return

    # Consistent denominator across all triage stacks: `validity_filtered` is
    # the fraction of sampled molecules that are unique, valid, and survive
    # triage. On non-bifunctional stacks `triage_input` IS `unique_valid`, so
    # `len(kept) / n_samples` computes that directly. On the bifunctional stack
    # triage runs over the seeded subsample `triage_input` of `unique_valid`, so
    # multiplying by `len(unique_valid) / n_samples` gives the unbiased
    # estimator `(len(kept) / len(triage_input)) * (len(unique_valid) / n_samples)`
    # = `triage_pass_rate * validity * uniqueness` rather than returning
    # `triage_pass_rate` under the `validity_filtered` key.
    core = _core.compute_core_metrics(
        kept,
        n_sampled=len(triage_input) if bifunctional else constants.n_samples,
        training_smiles=training_smiles,
        isomeric=_isomeric(constants),
        property_window=getattr(constants, "property_window", None),
        seed=int(getattr(constants, "seed", 0) or 0),
    )
    if bifunctional and constants.n_samples > 0:
        scale = len(unique_valid) / constants.n_samples
        if core.get("validity") is not None:
            core["validity"] = core["validity"] * scale
        if core.get("valid_unique_novel") is not None:
            core["valid_unique_novel"] = core["valid_unique_novel"] * scale
    for key, reason in core.pop("_filter_unavailable", {}).items():
        unavailable[f"{key}_filtered"] = reason
    for key, value in core.items():
        metrics[f"{key}_filtered"] = value

    if bifunctional:
        from ._components import compute_component_metrics

        try:
            kept_sample = _subsample(kept, constants)
            component, _ = compute_component_metrics(
                kept_sample,
                n_sampled=len(kept_sample),
                training_warheads=_training_warheads(constants),
                isomeric=_isomeric(constants),
            )
        except MissingInput as error:
            _null_group(
                metrics,
                unavailable,
                (f"{key}_filtered" for key in COMPONENT_KEYS),
                _forwarded(error, "optional_tool_missing"),
            )
            return
        for key, reason in component.pop("_warhead_unavailable", {}).items():
            unavailable[f"{key}_filtered"] = reason
        for key, value in component.items():
            metrics[f"{key}_filtered"] = value


def _training_warheads(constants) -> list:
    """
    The reference warheads `warhead_novelty` is measured against.

    Derived by decomposing the training split rather than read from a file, so
    there is nothing to keep in sync and no way for the reference set to be the
    one a previous dataset version produced. On a bifunctional dataset the
    `warhead_scaffold` split has already decomposed every training molecule, so
    the splitter cache serves this and it costs nothing.

    The WHOLE training split, not a subsample of it. `AGENTS.md` subsamples the
    generated sample, because decomposition costs seconds per molecule; it does
    not subsample a novelty reference, and novelty is defined against the
    training split itself. Capping this at `COMPONENT_SAMPLE_SIZE` left about
    12% of the training warheads on a 17,000-molecule split, and since 51.5% of
    warheads are shared across molecules, a generated warhead that does exist in
    training was often absent from the reference and counted as novel. That
    biased `warhead_novelty` and `warhead_near_duplicate_rate` upward -- toward
    the conclusion the experiment is testing for -- and nothing in
    `metrics.json` recorded the reference size, so it was not visible either.
    """
    from ._components import warhead_records

    records = warhead_records(read_smiles(constants.training_set))
    return [r["warhead"] for r in records if r["status"] == "ok"]


def _component_metrics(constants, generated_smiles, metrics, unavailable) -> None:
    """
    `split_success_rate`, `warhead_usable_rate`, `warhead_*` and
    `e3_recognizable_rate` over the whole sample, for bifunctional datasets.

    Gated on `bifunctional`, which is what gates every metric in AGENTS.md's
    component section. On a drug-like dataset the keys are absent rather than
    null: a warhead is not defined for a molecule that has no components, and a
    null would read as a decomposition that failed.

    The sample is subsampled to `COMPONENT_SAMPLE_SIZE` unique valid molecules
    with the job's own seed, because decomposition costs seconds per molecule.
    The size and the seed are reported next to the rates, since a rate over a
    subsample is a different number from a rate over the sample.
    """
    if not getattr(constants, "bifunctional", False):
        return

    from ._components import COMPONENT_SAMPLE_SIZE, compute_component_metrics

    sample = _subsample(
        _core.canonical_smiles(generated_smiles, isomeric=_isomeric(constants)),
        constants,
    )
    if not sample:
        for key in COMPONENT_KEYS:
            metrics[key] = None
            unavailable[key] = (
                "insufficient_sample: no unique valid molecule to decompose"
            )
        return

    try:
        # Inside the try, not above it. `_training_warheads` decomposes the
        # training set, so it raises `MissingInput` exactly as
        # `compute_component_metrics` does. With the call one line higher, a
        # bifunctional job on a machine where `tools/install.sh` has not run
        # crashed here instead of recording the `optional_tool_missing` nulls
        # this block exists to write, and lost the whole job's metrics rather
        # than the component block. `_filtered_metrics` always had it inside.
        training_warheads = _training_warheads(constants)
        component, records = compute_component_metrics(
            sample,
            n_sampled=len(sample),
            training_warheads=training_warheads,
            isomeric=_isomeric(constants),
        )
    except MissingInput as error:
        reason = _forwarded(error, "optional_tool_missing")
        for key in COMPONENT_KEYS:
            metrics[key] = None
            unavailable[key] = reason
        return

    unavailable.update(component.pop("_warhead_unavailable", {}))
    metrics.update(component)
    metrics["component_sample_size"] = min(COMPONENT_SAMPLE_SIZE, len(sample))
    metrics["component_sample_seed"] = int(getattr(constants, "seed", 0) or 0)
    # Supporting field for `warhead_novelty`, the same way
    # `novelty_n_reference_molecules` supports `novelty`: a novelty rate is not
    # interpretable without the size of the set it was measured against.
    metrics["warhead_novelty_n_reference_warheads"] = len(training_warheads)
    if not training_warheads:
        for key in ("warhead_novelty", "warhead_near_duplicate_rate"):
            metrics[key] = None
            unavailable[key] = (
                "insufficient_sample: no training molecule decomposed into a "
                f"usable warhead, from the split at {constants.training_set}, "
                "so a generated warhead has nothing to be novel against"
            )

    # The per-molecule record, beside metrics.json. Both denominators and every
    # processing failure are recoverable from it without re-running the
    # splitter, which costs hours.
    path = Path(constants.results_dir) / "component_records.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2) + "\n")


def _retrotac_metrics(constants, generated_smiles, metrics, unavailable) -> dict:
    """
    `retrotac_mean`/`retrotac_median`, for bifunctional datasets only.

    Gated on `bifunctional` because the score has no meaning off the
    distribution it was fitted to: RetroTAC predicts a route-derived score for
    PROTAC-sized molecules, and running it over drug-like output would produce
    a number that looks comparable and is not. SA score is reported either way
    and remains the measure for molecular glues and every drug-like dataset.

    Returns the score per molecule so the goal-directed quality gate can reuse
    it. An empty dict means RetroTAC did not run.
    """
    if not getattr(constants, "bifunctional", False):
        return {}

    unique_valid = sorted(
        {
            s
            for s in _core.canonical_smiles(
                generated_smiles, isomeric=_isomeric(constants)
            )
            if s
        }
    )
    if not unique_valid:
        for key in ("retrotac_mean", "retrotac_median"):
            metrics[key] = None
            unavailable[key] = "insufficient_sample: no unique valid molecule to score"
        return {}

    from ._retrotac import compute_retrotac_metrics

    try:
        aggregate, per_molecule = compute_retrotac_metrics(unique_valid)
    except MissingInput as error:
        reason = _forwarded(error, "optional_tool_missing")
        for key in ("retrotac_mean", "retrotac_median"):
            metrics[key] = None
            unavailable[key] = reason
        return {}

    metrics.update(aggregate)
    for key, value in aggregate.items():
        if value is None:
            unavailable[key] = (
                "insufficient_sample: RetroTAC scored none of the unique "
                "valid molecules"
            )
    return per_molecule


def _screening_baseline(constants, metrics: dict, unavailable: dict) -> None:
    """
    `vs_baseline_top10_at_*` and `vs_delta_top10_at_*`.

    The screening baseline is produced by `scripts/screen-library.py`, which
    spends the same oracle and the same budget on a declared library under the
    same seeds. This reads its output and subtracts: the delta is the headline
    comparison, because a generative method that does not beat random library
    screening at matched budget has not demonstrated anything.
    """
    path = getattr(constants, "screening_baseline_results", None)
    if not path:
        for label in _budget.BUDGETS:
            for key in (f"vs_baseline_top10_at_{label}", f"vs_delta_top10_at_{label}"):
                metrics[key] = None
                unavailable[key] = (
                    "not_configured: this experiment declares no "
                    "screening library. Run scripts/screen-library.py against "
                    "one and set screening_baseline_results to its output."
                )
        return

    # A declared baseline that has not been run yet is not a broken config: the
    # screen is a separate step and this job may legitimately run first. It
    # records a categorized null naming the command, rather than crashing a
    # generate job over a baseline it does not itself produce. A file that
    # exists and cannot be parsed still raises, because that is corruption.
    if not Path(path).exists():
        for label in _budget.BUDGETS:
            for key in (f"vs_baseline_top10_at_{label}", f"vs_delta_top10_at_{label}"):
                metrics[key] = None
                unavailable[key] = (
                    f"not_configured: this experiment declares "
                    f"screening_baseline_results: {path}, which has not been "
                    "written yet. Run `python scripts/screen-library.py "
                    "<this job dir> --library <library.smi>`; it is a random "
                    "draw plus surrogate calls at milliseconds each, so it "
                    "needs no allocation."
                )
        return

    try:
        payload = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"screening_baseline_results {path} could not be read: {error}.\n"
            "It is written by scripts/screen-library.py. Remove the key to "
            "report the comparison as unavailable rather than wrong."
        ) from error

    # AGENTS.md: "that job's `screening_baseline_results` key points at the file
    # and the metrics layer computes the `vs_*` keys from it". This read them
    # out of the file instead, so the two sides of the subtraction below came
    # from different code. Computed here now, from the scores the screen
    # recorded, by the same function that produced `top10_mean_at_*`.
    baseline = _budget.screening_baseline_metrics(payload.get("per_seed", {}))
    run = payload.get("run", {})
    metrics["screening_library"] = run.get("library")
    metrics["screening_library_size"] = run.get("library_size")
    # Two supporting fields that decide how the comparison reads. The library is
    # usually the surrogate's own training data, so the screen is scored
    # in-sample while the generator is scored out-of-sample, which biases the
    # margin against the generator by an amount nobody had measured. And where
    # the library is smaller than the budget the screen is exhaustive rather
    # than matched, which is a different baseline under the same name.
    metrics["screening_surrogate_training_overlap"] = run.get(
        "surrogate_training_overlap"
    )
    metrics["screening_exhaustive"] = run.get("exhaustive")
    for label in _budget.BUDGETS:
        key = f"vs_baseline_top10_at_{label}"
        entry = baseline.get(key)
        value = entry.get("mean") if isinstance(entry, dict) else entry
        metrics[key] = value
        ours = metrics.get(f"top10_mean_at_{label}")
        if value is None or ours is None:
            metrics[f"vs_delta_top10_at_{label}"] = None
            unavailable[f"vs_delta_top10_at_{label}"] = (
                "insufficient_sample: needs both the generative and the "
                f"screening top-10 mean at {label}"
            )
            if value is None:
                unavailable[key] = (
                    f"insufficient_sample: the screening baseline reports no "
                    f"top-10 mean at {label}"
                )
        else:
            metrics[f"vs_delta_top10_at_{label}"] = ours - value


def _success_threshold(constants) -> float:
    """
    The score at or above which a molecule counts as a success.

    AGENTS.md defines `success_rate` against `success_threshold`, so that is
    the key read here. It used to read `score_thresholds[0]`, which is the RL
    reward-shaping threshold and a different quantity that merely happens to
    share the default value of 0.5.

    It is not inherited and has no default. `AGENTS.md` sets
    `success_threshold` per experiment "because a number nobody chose is worse
    than no number", and every score component is a desirability in [0, 1], so
    the 0.0 this used to fall back to made `success_rate` exactly 1.0 for every
    molecule -- a perfect-looking number produced by an unset key.
    """
    configured = getattr(constants, "success_threshold", None)
    if configured is None:
        raise MissingInput(
            "This goal-directed job does not set `success_threshold`, so there "
            "is no score at which a molecule counts as a success. It is set per "
            "experiment and never inherited, alongside the `success_definition` "
            "string that states in words what is being counted. Add both to the "
            "experiment's experiment.yaml."
        )
    return float(configured)


def _blocked(
    metrics: dict,
    unavailable: dict,
    *,
    goal_directed: bool = False,
    bifunctional: bool = False,
) -> None:
    """
    The one metric that records a reason rather than a number when nothing
    survived the quality gates.

    `quality_filtered_top10_mean` is computed in
    `_budget.compute_set_level_metrics`, which returns None when nothing
    survives the filters -- a real outcome for a reward-hacked run, so it gets
    a reason rather than being left bare.
    """
    if goal_directed and metrics.get("quality_filtered_top10_mean") is None:
        # The gate named is the gate applied. `_budget` gates a bifunctional
        # run on RetroTAC and never touches SA score, so quoting "an SA score
        # below 4.5" sent the reader after the wrong number -- and with
        # `QUALITY_RETROTAC_MIN` currently uncalibrated and RetroTAC untested
        # on aarch64, an all-None RetroTAC dict is the likeliest way a
        # bifunctional run reaches this null.
        gate = (
            f"a RetroTAC score of at least {_budget.QUALITY_RETROTAC_MIN}"
            if bifunctional
            else f"an SA score below {_budget.QUALITY_SA_MAX}"
        )
        metrics["quality_filtered_top10_mean"] = None
        unavailable.setdefault(
            "quality_filtered_top10_mean",
            "insufficient_sample: no unique valid molecule passed the "
            f"structural filters with {gate}",
        )


def _external_baseline(constants, metrics: dict, unavailable: dict) -> None:
    """
    `r4_baseline_top10_at_*` / `r4_delta_top10_at_*` (REINVENT4) and
    `s_baseline_top10_at_*` / `s_delta_top10_at_*` (Saturn).

    Emitted only when the job configures `reinvent_baseline_results` /
    `saturn_baseline_results` or lives under `benchmark_sample_efficiency`,
    where external optimizer arms belong. Program experiments carry virtual
    screening alone, so these keys are not emitted on them.
    """
    import json

    is_benchmark = "benchmark_sample_efficiency" in str(
        getattr(constants, "job_dir", "")
    )
    for prefix, key_name, tool_label in (
        ("r4", "reinvent_baseline_results", "REINVENT4"),
        ("s", "saturn_baseline_results", "Saturn"),
    ):
        path_str = getattr(constants, key_name, None)
        if not path_str:
            if not is_benchmark:
                continue
            reason = (
                f"not_configured: set `{key_name}` to the {tool_label} "
                "baseline JSON to populate external optimizer comparisons"
            )
            for label in _budget.BUDGETS:
                for k in (
                    f"{prefix}_baseline_top10_at_{label}",
                    f"{prefix}_delta_top10_at_{label}",
                ):
                    metrics[k] = None
                    unavailable[k] = reason
            continue
        path = Path(path_str)
        if not path.exists():
            reason = (
                f"optional_tool_missing: {tool_label} baseline file not found "
                f"at {path}"
            )
            for label in _budget.BUDGETS:
                for k in (
                    f"{prefix}_baseline_top10_at_{label}",
                    f"{prefix}_delta_top10_at_{label}",
                ):
                    metrics[k] = None
                    unavailable[k] = reason
            continue
        payload = json.loads(path.read_text())
        for label in _budget.BUDGETS:
            bkey = f"{prefix}_baseline_top10_at_{label}"
            dkey = f"{prefix}_delta_top10_at_{label}"
            entry = payload.get(bkey) or payload.get(f"top10_mean_at_{label}")
            val = entry.get("mean") if isinstance(entry, dict) else entry
            metrics[bkey] = val
            ours = metrics.get(f"top10_mean_at_{label}")
            if val is None or ours is None:
                metrics[dkey] = None
                unavailable[dkey] = (
                    f"insufficient_sample: needs both GraphINVENT2 and "
                    f"{tool_label} top-10 mean at {label}"
                )
                if val is None:
                    unavailable[bkey] = (
                        f"insufficient_sample: {tool_label} baseline reports no "
                        f"top-10 mean at {label}"
                    )
            else:
                metrics[dkey] = float(ours) - float(val)


def _surrogate_pair_metrics(
    constants, scored: list, metrics: dict, unavailable: dict
) -> None:
    """
    `eval_oracle_top10_mean`, `top100_outside_domain_rate`, and
    `top100_surrogate_uncertainty_mean`.

    These are the exploitation detectors: rescoring the top-10 with an
    independent evaluation oracle, checking Tanimoto applicability domain of
    the top-100 against the optimization surrogate's training set, and measuring
    cross-validation fold-model disagreement (`predict_with_uncertainty`) over
    the top-100 molecules.
    """
    from ._baselines import applicability_domain_metrics, evaluation_surrogate_metrics

    top100 = [smi for smi, _ in _budget.top100(scored)]
    top10 = top100[:10]

    # Fold-disagreement uncertainty over top-100 from the optimization oracles
    # themselves (training-set-independent reward-hacking detector).
    oracle_specs = getattr(constants, "oracles", None) or {}
    if not oracle_specs or not top100:
        metrics["top100_surrogate_uncertainty_mean"] = None
        unavailable["top100_surrogate_uncertainty_mean"] = (
            "not_configured: no optimization oracle with uncertainty support is "
            "declared in `oracles:`"
            if not oracle_specs
            else "insufficient_sample: no scored molecules in top-100"
        )
    else:
        try:
            from oracles import OracleFactory

            per_comp_means: dict[str, float] = {}
            for comp_name, spec in oracle_specs.items():
                oracle = OracleFactory.create(comp_name, spec)
                if getattr(oracle, "supports_uncertainty", False):
                    _, stds = oracle.predict_with_uncertainty(top100)
                    valid_stds = [float(s) for s in stds if s is not None]
                    if valid_stds:
                        per_comp_means[comp_name] = float(
                            sum(valid_stds) / len(valid_stds)
                        )
            if per_comp_means:
                metrics["top100_surrogate_uncertainty_mean"] = float(
                    sum(per_comp_means.values()) / len(per_comp_means)
                )
                if len(per_comp_means) > 1:
                    for comp_name, val in per_comp_means.items():
                        metrics[f"top100_uncertainty_{comp_name}"] = val
            else:
                metrics["top100_surrogate_uncertainty_mean"] = None
                unavailable["top100_surrogate_uncertainty_mean"] = (
                    "not_configured: none of the declared `oracles:` support "
                    "predictive uncertainty (`predict_with_uncertainty`)"
                )
        except (MissingInput, FileNotFoundError, ImportError) as error:
            metrics["top100_surrogate_uncertainty_mean"] = None
            unavailable["top100_surrogate_uncertainty_mean"] = (
                f"optional_tool_missing: could not load optimization oracle(s) "
                f"for uncertainty ({type(error).__name__}: "
                f"{' '.join(str(error).split())[:120]})"
            )

    oracle_spec = getattr(constants, "evaluation_oracle", None)
    if not oracle_spec:
        metrics["eval_oracle_top10_mean"] = None
        unavailable["eval_oracle_top10_mean"] = (
            "not_configured: this experiment declares no "
            "evaluation surrogate. Set `evaluation_oracle` to the pickle that "
            "surrogate_<program>_evaluation produced; it is never the reward, "
            "so it is a separate key from anything in `oracles:`."
        )
    else:
        try:
            from oracles import OracleFactory

            oracle = OracleFactory.create("evaluation", oracle_spec)
            metrics.update(evaluation_surrogate_metrics(top10, oracle))
        except (MissingInput, FileNotFoundError, ImportError) as error:
            # A genuinely absent artifact or dependency. Everything else
            # propagates: this used to catch bare Exception, so an
            # `evaluation_oracle` block with no `output:` -- which defaults to
            # `proba` and calls predict_proba on a RandomForestRegressor --
            # recorded the key as a missing optional tool, and the exploitation
            # detector reported its own misconfiguration as an absent
            # dependency. A configuration error is not a missing tool.
            metrics["eval_oracle_top10_mean"] = None
            unavailable["eval_oracle_top10_mean"] = (
                f"optional_tool_missing: the evaluation surrogate at "
                f"{oracle_spec} could not be loaded "
                f"({type(error).__name__}: {' '.join(str(error).split())[:120]})"
            )

    training_set = getattr(constants, "surrogate_training_set", None)
    surrogate_smiles = read_smiles(str(training_set)) if training_set else []
    if not surrogate_smiles:
        metrics["top100_outside_domain_rate"] = None
        unavailable["top100_outside_domain_rate"] = (
            "not_configured: this experiment declares no "
            "`surrogate_training_set`, which is the set the OPTIMIZATION "
            "surrogate was fitted on, not the generative model's training "
            "split."
        )
        return
    try:
        metrics.update(
            applicability_domain_metrics(
                top100,
                surrogate_smiles,
                similarity_floor=float(
                    getattr(constants, "applicability_similarity_floor", 0.3)
                ),
            )
        )
    except MissingInput as error:
        metrics["top100_outside_domain_rate"] = None
        unavailable["top100_outside_domain_rate"] = "insufficient_sample: " + " ".join(
            str(error).split()
        )
