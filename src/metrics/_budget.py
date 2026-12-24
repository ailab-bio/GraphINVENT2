"""
Goal-directed metrics: oracle score statistics at fixed budgets, and the
diversity and quality checks that detect reward hacking.

Two different inputs are needed here and they are not interchangeable.

The budget-indexed metrics (`best_at_*`, `top10_mean_at_*`, `top100_mean_at_*`,
`auc_top10`) need the oracle call curve: the chronological list of
(cumulative_call_count, score). Only an oracle routed through
``oracles.CachedOracle`` produces one, because only the cache knows which
submissions were new molecules and which were free hits.

The set-level metrics (`success_rate`, `top100_scaffold_count`,
`top100_internal_diversity`) need only the scored molecules, so they work for
any scoring function.
"""

from __future__ import annotations

import numpy as np

from ._core import MissingInput, bemis_murcko
from ._internal_diversity import compute_internal_diversity

# AGENTS.md tabulates these three budgets for the at-budget statistics.
BUDGETS = {"1k": 1000, "5k": 5000, "10k": 10000}

# AGENTS.md: quality_filtered_top10_mean keeps molecules below this SA score.
# Correct for drug-like molecules and molecular glues; 93.8% of drug-like ZINC
# molecules pass it.
QUALITY_SA_MAX = 4.5

# The same gate for bifunctional molecules, where SA score reads size as
# difficulty and so cannot be used at the whole-PROTAC level.
#
# Approved 2026-10-18. Deliberately not the paper's 0.7: RetroTAC's
# authors state that 0.7 is "a reporting convention, not a calibrated decision
# boundary", and measured on 500 real TPD-DB degraders -- compounds that were
# made and tested -- only 18.8% reach 0.7, against 41.4% that pass SA < 4.5.
# Adopting 0.7 would therefore make the headline goal-directed score *stricter*
# than the gate it replaces, and reject four fifths of demonstrably real
# chemistry.
#
# 0.30 is chosen to match the permissiveness of the SA gate on the corpus each
# one is appropriate for: SA < 4.5 passes 93.8% of drug-like ZINC molecules,
# and retrotac >= 0.30 passes 94.0% of real degraders. That makes the two gates
# reject comparable tails rather than comparable numbers.
# TWO THINGS MAKE THIS NUMBER PROVISIONAL, not one. It was matched to 94.0% of
# real degraders under the SUPERSEDED single GNN refit, which the published
# 27-member ensemble replaced on 2026-11-14, so it is already uncalibrated
# against the model that runs today. And a NEWER retrained ensemble is expected
# (flagged 2026-12-18 in src/metrics/_retrotac.py), which would make it two
# models stale. A different predictor has a different spread, so neither the
# floor nor the matched-permissiveness argument above transfers by assumption.
# Re-measure on a degrader sample and record the number with the model it was
# measured against. Until then, report no bifunctional
# `quality_filtered_top10_mean`, `retrotac_pass_rate` or triage rate.
QUALITY_RETROTAC_MIN = 0.30


def _top_mean(scores: list, k: int) -> float | None:
    """Mean of the k highest scores, or of all of them when fewer than k exist."""
    if not scores:
        return None
    return float(np.mean(sorted(scores, reverse=True)[:k]))


def screening_baseline_metrics(per_seed: dict) -> dict:
    """
    The `vs_baseline_top10_at_*` keys, from the screen's raw per-seed scores.

    The two sides of `vs_delta_top10_at_*` used to be computed by separately
    maintained code. `scripts/screen-library.py` had its own `top_mean` beside
    `_top_mean` here, and its own aggregation that divided by `n` -- a
    POPULATION standard deviation -- while `scripts/aggregate-seeds.py`
    deliberately uses the sample SD and records why: pstdev understates it by
    22% at n = 3, which makes the non-overlap rule anti-conservative. The
    reasoning was written down in one file and contradicted in the other, and
    AGENTS.md's "the metrics layer computes the `vs_*` keys from it" was not
    true of the code -- `_run` read them out of the JSON and subtracted.

    So the screen now reports the scores it drew and nothing derived, and the
    top-k mean, the budget truncation and the SD convention each have one
    implementation, here, shared with the generative side.

    `per_seed` maps a seed to `{"scores": [...], ...}`, in draw order, because
    an at-budget statistic is over the first `budget` molecules drawn.
    """
    import statistics

    out: dict = {}
    seeds = sorted(per_seed)
    for label, budget in BUDGETS.items():
        values = []
        for seed in seeds:
            scores = per_seed[seed].get("scores")
            if scores is None:
                raise MissingInput(
                    f"The screening baseline's seed {seed} records no `scores` "
                    "list.\nThis file was written by a version of "
                    "scripts/screen-library.py that pre-computed the at-budget "
                    "statistics itself, with a population SD. Re-run the "
                    "screen; the comparison cannot be recomputed from the "
                    "summary it used to write."
                )
            within = scores[: min(budget, len(scores))]
            value = _top_mean(within, 10)
            if value is not None:
                values.append(value)
        key = f"vs_baseline_top10_at_{label}"
        if not values:
            out[key] = None
            continue
        out[key] = {
            "mean": float(np.mean(values)),
            # Sample SD, as `aggregate-seeds.py` uses over seeds. One
            # convention on both sides of the comparison.
            "std": float(statistics.stdev(values)) if len(values) > 1 else None,
            "std_kind": "sample (statistics.stdev)",
            "per_seed": {str(seed): v for seed, v in zip(seeds, values)},
        }
    return out


def top100(scored: list) -> list:
    """
    The 100 highest-scoring (smiles, score) pairs, ties broken by SMILES.

    One definition of "the top 100", because several metrics are computed over
    it and they have to be computed over the *same* hundred molecules:
    `top100_scaffold_count` and `top100_internal_diversity` here, and
    `top100_warhead_scaffold_count` in `_components`, which needs the molecules
    themselves in order to decompose them.
    """
    return sorted(scored, key=lambda pair: (-pair[1], pair[0]))[:100]


def compute_at_budget_metrics(optimization_log: list) -> dict:
    """
    Oracle score statistics at the budgets AGENTS.md tabulates.

    Parameters
    ----------
    optimization_log
        Chronological (cumulative_oracle_calls, score) pairs, as written to
        ``results/optimization_log.jsonl``.

    Raises
    ------
    MissingInput
        When the log is empty. A goal-directed run whose score components are
        all built-in property functions produces no log, because those are
        evaluated inline and never reach the oracle cache that counts calls.
    """
    if not optimization_log:
        raise MissingInput(
            "The oracle call curve is empty, so no at-budget metric can be "
            "computed.\nIt is written to results/optimization_log.jsonl by a "
            "scoring function whose components go through oracles.CachedOracle. "
            "Built-in components (QED, target_size, logp_target) are evaluated "
            "inline and are never counted as oracle calls."
        )

    results: dict = {}
    for label, budget in BUDGETS.items():
        within = [score for calls, score in optimization_log if calls <= budget]
        results[f"best_at_{label}"] = float(max(within)) if within else None
        results[f"top10_mean_at_{label}"] = _top_mean(within, 10)
        results[f"top100_mean_at_{label}"] = _top_mean(within, 100)
    return results


def top10_curve(optimization_log: list, *, n_points: int = 60) -> list:
    """
    `(oracle_calls, top-10 mean)` sampled along the whole trajectory.

    The budget figure's input. It lives here, beside
    `compute_at_budget_metrics`, and uses the same `_top_mean`, so the curve
    and the three tabulated `top10_mean_at_*` values cannot disagree: a figure
    computing its own version of a reported metric is a second implementation
    of it, and the two drift.

    Sampled at `n_points` evenly spaced budgets rather than at every call,
    because a 10,000-call log makes 10,000 prefix scans and the curve is smooth.
    """
    if not optimization_log:
        return []
    calls = [c for c, _ in optimization_log]
    highest = max(calls)
    if highest <= 0:
        return []
    step = max(1, highest // max(1, n_points))
    points: list = []
    for budget in range(step, highest + step, step):
        within = [score for c, score in optimization_log if c <= budget]
        value = _top_mean(within, 10)
        if value is not None:
            points.append((min(budget, highest), value))
    return points


def compute_auc_top10(
    optimization_log: list, *, finish: bool, budget: int = 10000
) -> float:
    """
    `auc_top10` (budget=10000) or `auc_top10_at_1k` (budget=1000): area under
    the top-10 mean against oracle calls, up to `budget`.

    Delegates to the PMO implementation in ``oracles``; this exists so the
    metric has one call site with AGENTS.md's name and budget on it.

    `finish` says whether the run actually spent its budget. It extends the
    curve flat to the budget and normalizes by it, which credits the last
    top-10 mean for every call the run did not make -- right for a completed
    run and wrong for one that stopped short. It has no default on purpose:
    with `finish=True` baked in, a run that mode-collapsed and exited through
    the stall guard at 2,500 of 10,000 calls had its last value extended over
    the 7,500 it never spent and reported an `auc_top10` indistinguishable
    from a run that held that value for the whole budget -- while the stall
    message told the reader to treat the budget as 2,500. A caller must now
    say which it is.
    """
    if not optimization_log:
        raise MissingInput(
            "The oracle call curve is empty, so auc_top10 cannot be computed. "
            "See compute_at_budget_metrics for why."
        )
    from oracles import compute_auc_top_k

    return float(
        compute_auc_top_k(optimization_log, k=10, budget=budget, finish=finish)
    )


def compute_set_level_metrics(
    scored: list,
    success_threshold: float,
    *,
    subsample: int = 10000,
    retrotac_by_smiles: dict | None = None,
) -> dict:
    """
    The goal-directed metrics that need only scored molecules.

    Parameters
    ----------
    scored
        (canonical_smiles, score) for each unique valid molecule. The
        denominator of `success_rate` is this list's length, per AGENTS.md.
    success_threshold
        A molecule succeeds at or above this score.
    retrotac_by_smiles
        RetroTAC score per canonical SMILES, for a bifunctional dataset. When
        given, `quality_filtered_top10_mean` gates on it instead of on SA
        score, because SA score reads a PROTAC's size as difficulty. None means
        the dataset is not bifunctional and the SA gate applies.
    """
    results: dict = {}
    if not scored:
        return {
            "success_rate": None,
            "top100_scaffold_count": None,
            "top100_internal_diversity": None,
            "quality_filtered_top10_mean": None,
        }

    scores = [s for _, s in scored]
    n_unique_valid = len(scored)
    results["success_rate"] = (
        sum(1 for s in scores if s >= success_threshold) / n_unique_valid
    )

    # The top 100 by score. This is where reward hacking shows: overall
    # diversity stays high while the winning set collapses onto one scaffold,
    # so these two are reported over the top 100 and not over everything.
    top100_smiles = [smi for smi, _ in top100(scored)]
    # Falsy, not just None: RDKit returns an empty SMILES for a molecule with no
    # ring system, and counting that as a scaffold adds a phantom one to the
    # tally whenever an acyclic molecule reaches the top 100.
    scaffolds = {s for s in (bemis_murcko(smi) for smi in top100_smiles) if s}
    results["top100_scaffold_count"] = len(scaffolds)
    results["top100_internal_diversity"] = (
        compute_internal_diversity(sorted(top100_smiles), max_mols=subsample)[
            "internal_diversity"
        ]
        if len(top100_smiles) >= 2
        else None
    )

    # quality_filtered_top10_mean, which AGENTS.md calls the headline
    # goal-directed score. A plain top-10 mean rewards a model that found ten
    # unmakeable molecules the oracle happens to like, which is the default
    # outcome of RL against a cheap surrogate. Restricting to molecules that
    # pass the structural alerts and sit below the SA ceiling is what makes the
    # number mean "ten compounds someone could actually order".
    from rdkit import Chem

    from ._filters import passes_filters_smiles
    from ._properties import sa_score

    # Highest-scoring first, stopping at ten. The top-10 mean of the qualified
    # set is the mean of the ten highest-scoring qualified molecules, so
    # filtering the whole set first and then taking its top ten did the alert
    # matching and the SA scoring over every unique molecule of the trajectory
    # to find ten -- tens of thousands of molecules at roughly 2.5 ms each, and
    # 60,000 for `battery_goal_directed`. Ties have equal scores, so order
    # among them cannot change the mean.
    #
    # `passes_filters_smiles` rather than `passes_filters`: the first is
    # memoized and the second is not, and the same molecules are filtered again
    # by the core table and the triage stack.
    qualified: list = []
    for smi, score in sorted(scored, key=lambda pair: (-pair[1], pair[0])):
        if len(qualified) == 10:
            break
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        if not passes_filters_smiles(smi):
            continue
        if retrotac_by_smiles is None:
            if sa_score(mol) >= QUALITY_SA_MAX:
                continue
        else:
            # A molecule RetroTAC could not score is not silently kept: it has
            # no synthesizability evidence, so it fails the gate like any other
            # molecule without one.
            value = retrotac_by_smiles.get(smi)
            if value is None or value < QUALITY_RETROTAC_MIN:
                continue
        qualified.append(score)
    results["quality_filtered_top10_mean"] = _top_mean(qualified, 10)
    return results


def compute_calls_to_threshold(
    optimization_log: list, threshold: float
) -> int | None:
    """
    First cumulative unique oracle call count at which the top-10 mean score
    reaches or exceeds *threshold*, or ``None`` if never reached within the log.
    """
    if not optimization_log:
        return None
    top10: list[float] = []
    for calls, score in sorted(optimization_log, key=lambda pair: pair[0]):
        s = float(score)
        if len(top10) < 10:
            top10.append(s)
            top10.sort(reverse=True)
        elif s > top10[-1]:
            top10[-1] = s
            top10.sort(reverse=True)
        if len(top10) >= 10 and (sum(top10) / 10.0) >= threshold:
            return int(calls)
    return None
