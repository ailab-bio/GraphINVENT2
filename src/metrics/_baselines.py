"""
Two of the comparisons a generative result has to survive: the evaluation
surrogate and the applicability-domain check.

Each needs an input that does not exist in the repository yet, so each raises
`MissingInput` naming exactly what it is waiting for. The interfaces are here
so that whoever supplies the input does not also have to design them.

This docstring claimed the virtual screening baseline as well until
2026-10-29, and it is not here: the screen is `scripts/screen-library.py`,
whose at-budget statistics are computed by `_budget.screening_baseline_metrics`
and read by `_run._screening_baseline`.
"""

from __future__ import annotations

from ._budget import _top_mean
from ._core import MissingInput, ecfp4


def evaluation_surrogate_metrics(
    top10_smiles: list,
    evaluation_oracle=None,
) -> dict:
    """
    `eval_oracle_top10_mean`: the same top-10 molecules rescored by the
    evaluation oracle.

    Superseded design, described here as it stood. This paragraph said
    CLAUDE.md "trains two surrogates", an optimization surrogate on train and
    validation and an evaluation surrogate refitted on everything, and read the
    gap between them on optimized molecules as exploitation. CLAUDE.md now
    specifies one pooled ensemble per property per program, so there is no gap
    to read: the reward-hacking detector is fold-model disagreement for a
    regression reward and `top100_outside_domain_rate` for a classifier
    reward. This key therefore has no producer under the current design and
    records a categorized null unless an experiment declares an
    `evaluation_oracle` of its own, which only `protac_selectivity` does.

    Parameters
    ----------
    evaluation_oracle
        A callable taking a list of SMILES and returning scores. This is the
        second surrogate, not the one that produced the reward.
    """
    if evaluation_oracle is None:
        raise MissingInput(
            "eval_oracle_top10_mean needs the evaluation surrogate: the same "
            "featurization and model class as the optimization surrogate, "
            "refitted on all data including the test split, used only to score "
            "final molecules.\n"
            "No surrogate pair is trained yet. Supply a callable taking a list "
            "of SMILES and returning scores."
        )
    if not top10_smiles:
        return {"eval_oracle_top10_mean": None}
    scores = list(evaluation_oracle(list(top10_smiles)))
    return {"eval_oracle_top10_mean": _top_mean(scores, 10)}


def applicability_domain_metrics(
    top100_smiles: list,
    surrogate_training_smiles: list | None,
    *,
    similarity_floor: float,
) -> dict:
    """
    `top100_outside_domain_rate`: the fraction of the top 100 whose maximum
    ECFP4 Tanimoto to the surrogate's training set falls below `similarity_floor`.

    This catches the same failure as the surrogate pair from a direction neither
    surrogate shares, since both have the same blind spots: a molecule far from
    everything the surrogate ever saw has a score that is an extrapolation.

    Parameters
    ----------
    surrogate_training_smiles
        The molecules the optimization surrogate was fitted on. Not the
        generative model's training split, which is a different set.
    similarity_floor
        The stated floor. Recorded in the output, since the rate is meaningless
        without it.
    """
    if not surrogate_training_smiles:
        raise MissingInput(
            "top100_outside_domain_rate needs the optimization surrogate's own "
            "training set, to measure how far the top-scoring molecules sit "
            "from anything it has seen.\n"
            "No surrogate is trained yet. Supply its training SMILES."
        )
    from rdkit import Chem, DataStructs

    reference_fps = []
    for smi in surrogate_training_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            reference_fps.append(ecfp4(mol))
    if not reference_fps:
        raise MissingInput(
            "top100_outside_domain_rate: none of the surrogate's training "
            "SMILES could be parsed."
        )

    outside = 0
    compared = 0
    for smi in top100_smiles:
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            continue
        compared += 1
        sims = DataStructs.BulkTanimotoSimilarity(ecfp4(mol), reference_fps)
        if not sims or max(sims) < similarity_floor:
            outside += 1
    return {
        "top100_outside_domain_rate": outside / compared if compared else None,
        # `<metric>_<field>`, which is the form CLAUDE.md requires of a
        # supporting field. It used to be `outside_domain_similarity_floor`,
        # which is neither that form nor in the closed list, so nothing tied it
        # to the rate it parameterizes.
        "top100_outside_domain_rate_floor": similarity_floor,
    }
