"""
Core metrics, reported for every setting.

The funnel -- validity, uniqueness, novelty -- composes sequentially on the
surviving subset, so each stage's denominator is the previous stage's numerator.
The denominators are in the variable names here on purpose: every one of these
numbers is a ratio, and the only way to read the code is to know what it is a
ratio of.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ._internal_diversity import compute_internal_diversity
from ._properties import sa_score

# Where the external tools of tools/README.md are installed. The repository's
# own `tools/` by default, and GRAPHINVENT_TOOLS when it is set, which is how
# the Apptainer image of container/graphinvent.def points this at the copy baked
# into the image: the repository is bind-mounted there and carries no
# interpreters. Read here, by both `_components` and `_retrotac`, so there is
# one answer to where PROTAC-Splitter is rather than two that can disagree.
TOOLS = Path(
    os.environ.get("GRAPHINVENT_TOOLS") or Path(__file__).resolve().parents[2] / "tools"
)

# Morgan radius 2, 2048 bits: ECFP4, as AGENTS.md's definitions specify.
ECFP4_RADIUS = 2
ECFP4_BITS = 2048

# AGENTS.md: near_duplicate_rate counts a generated molecule as a near duplicate
# when its maximum ECFP4 Tanimoto to any training molecule exceeds this.
NEAR_DUPLICATE_THRESHOLD = 0.9


class MissingInput(Exception):
    """
    A metric's input is absent. The message says which and where from.

    One class, here, because the envelope's whole value is that a null carries
    its reason: `_run` has to catch the right exception at every seam or the
    job dies instead of recording why a key is null. This was five identical
    classes in `_budget`, `_components`, `_conditions`, `_retrotac` and
    `_baselines`, aliased at ten catch sites in `_run`, one function importing
    two of them into a single scope. Catching the wrong one of five failed
    neither at import nor at type-check -- only on the one run where the tool
    was actually missing. `_filters.MissingStage` stays separate: a declared
    stage that is not implemented is a different condition with a different
    `unavailable` category.
    """


# One generator per (radius, bits), built on demand. Rebuilding it per molecule
# is pure waste on a 10,000-molecule sample, and `GetMorganGenerator` is not
# cheap.
_GENERATORS: dict = {}


def morgan(mol, radius: int = ECFP4_RADIUS, bits: int = ECFP4_BITS):
    """
    A Morgan fingerprint as a packed RDKit bit vector.

    The single implementation. Four call sites used
    `AllChem.GetMorganFingerprintAsBitVect`, which RDKit now deprecates with a
    warning per molecule -- a 10,000-molecule sample printed ten thousand
    lines -- and which is a second implementation of the fingerprint every
    similarity number in this repository depends on.
    """
    from rdkit.Chem import rdFingerprintGenerator

    key = (radius, bits)
    if key not in _GENERATORS:
        _GENERATORS[key] = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=bits
        )
    return _GENERATORS[key].GetFingerprint(mol)


def ecfp4(mol):
    """ECFP4 fingerprint: Morgan at radius 2 over 2048 bits, which is the
    fingerprint AGENTS.md names for every similarity metric."""
    return morgan(mol)


def canonical_smiles(smiles_or_mols: list, *, isomeric: bool = True) -> list:
    """
    Canonical SMILES of each input that RDKit parses and sanitizes, in order.

    Entries RDKit rejects become None, so the result stays aligned with the
    input and the caller can still count them.

    `isomeric` must match the chemistry the model can express. With
    `use_chirality: false` the graph representation carries no chiral tag, so a
    generated molecule is always flat while a training molecule read from disk
    is not. Comparing the two isomerically then means a flat string can never
    equal a stereo-specified one, and `novelty` reads 1.0 for a model that has
    memorized its training set perfectly: measured on TPD-DB, where 64% of
    PROTACs carry stereochemistry, that pinned the whole funnel.
    """
    from rdkit import Chem

    out: list = []
    for item in smiles_or_mols:
        if item is None:
            out.append(None)
            continue
        mol = Chem.MolFromSmiles(item) if isinstance(item, str) else item
        if mol is None:
            out.append(None)
            continue
        # When `isomeric` is True, keep tetrahedral atom chirality (which the
        # graph encodes under `use_chirality: true`) but strip E/Z double-bond
        # stereo (which the graph cannot represent). Leaving `/` and `\` on
        # reference SMILES while generated molecules never carry them would
        # falsely inflate novelty on every E/Z-bearing training compound.
        if isomeric:
            if not isinstance(item, str):
                mol = Chem.Mol(mol)
            for bond in mol.GetBonds():
                if bond.GetStereo() != Chem.BondStereo.STEREONONE:
                    bond.SetStereo(Chem.BondStereo.STEREONONE)
        # No try/except around MolToSmiles. A molecule that parsed and
        # sanitized has a SMILES, so a failure here is a bug in this code or in
        # RDKit, not an invalid generation -- and swallowing it turned that bug
        # into a silently lower `validity`, which is the one number a reader
        # would never think to distrust.
        smi = Chem.MolToSmiles(mol, isomericSmiles=isomeric)
        out.append(smi or None)
    return out


def bemis_murcko(smiles: str) -> str | None:
    """
    Bemis-Murcko scaffold SMILES.

    The empty string for a molecule with no ring system, which is what RDKit
    returns and is a real answer rather than a failure; callers that count
    scaffolds test for falsiness so the ring-free case does not become a
    phantom scaffold.

    Not wrapped in a try/except. Every caller passes a SMILES that
    `canonical_smiles` already parsed and sanitized, so a raise here is a defect
    rather than an unsupported molecule, and returning None for it silently
    lowered `scaffold_diversity` instead.
    """
    from rdkit.Chem.Scaffolds import MurckoScaffold

    return MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles)


# Per-molecule maxima already computed against a given reference set, keyed by
# that set's digest. Every sampling job computes the core table twice, once
# over the sample and once over the subset that survives triage, and the second
# call asks for maxima the first already produced. Measured at reporting scale
# this is the single most expensive metric in the repository, so the memo turns
# the filtered pass from a second full computation into a dictionary lookup.
#
# Bounded because a long-running process would otherwise accumulate one entry
# per molecule ever scored; a job computes two passes over at most N molecules,
# so the bound only ever evicts across jobs in the same process.
_MAX_SIMILARITY_MEMO: dict = {}
_MEMO_LIMIT = 200_000


def _reference_digest(reference_smiles: list) -> str:
    """A stable identity for a reference set, so a changed set misses the memo."""
    import hashlib

    digest = hashlib.blake2b(digest_size=16)
    for smi in reference_smiles:
        digest.update(smi.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def max_similarity_to_reference(query_smiles: list, reference_smiles: list) -> list:
    """
    For each query molecule, its maximum ECFP4 Tanimoto to any reference molecule.

    `BulkTanimotoSimilarity` over packed bit vectors, not a Python loop over
    pairs: the reference set is the whole training split, so the pair count is
    the product of two large numbers and the only affordable version of this is
    the one that stays inside RDKit's C++ for the inner loop. A numpy
    packed-bit implementation was tried and measured 2.8x slower, because the
    broadcast materializes a gigabyte per chunk and the work is memory-bound
    rather than arithmetic-bound.

    Results are memoized per molecule against the reference set's digest.
    """
    from rdkit import Chem, DataStructs

    key = _reference_digest(reference_smiles)
    memo = _MAX_SIMILARITY_MEMO.setdefault(key, {})
    pending = [s for s in dict.fromkeys(query_smiles) if s and s not in memo]

    if pending:
        reference_fps = []
        for smi in reference_smiles:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                reference_fps.append(ecfp4(mol))
        if not reference_fps:
            return [None] * len(query_smiles)
        for smi in pending:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            sims = DataStructs.BulkTanimotoSimilarity(ecfp4(mol), reference_fps)
            memo[smi] = max(sims) if sims else 0.0
        if len(memo) > _MEMO_LIMIT:
            # Reassigning the key replaces the entry, so the `pop` that used to
            # precede this was a no-op. This bounds the entries per reference
            # set and not the number of reference sets, so a process
            # scoring against several corpora still grows; nothing in this
            # repository does, since a job has one novelty reference.
            _MAX_SIMILARITY_MEMO[key] = {s: memo[s] for s in list(memo)[-_MEMO_LIMIT:]}

    return [memo.get(s) if s else None for s in query_smiles]


def compute_core_metrics(
    generated: list,
    n_sampled: int,
    training_smiles: list,
    *,
    subsample: int = 10000,
    isomeric: bool = True,
    property_window: dict | None = None,
    seed: int = 0,
) -> dict:
    """
    The core metric table from AGENTS.md, for one sample of generated molecules.

    Parameters
    ----------
    generated
        The generated molecules, as SMILES or RDKit Mols. Invalid entries may
        be present or absent; `n_sampled` is what fixes the denominator.
    n_sampled
        N: how many molecules the model was asked for. Every "fraction of N"
        in the funnel divides by this, not by the length of `generated`.
    training_smiles
        The training split, the reference set for novelty and for
        near_duplicate_rate.
    subsample
        Cap for the pairwise internal-diversity computation.
    isomeric
        Whether to compare molecules with stereochemistry. Pass the job's
        `use_chirality`, so the funnel is computed at the level of chemistry
        the model can actually express; see `canonical_smiles`.

    Returns
    -------
    dict of the AGENTS.md core keys, plus `n_sampled` and the funnel counts so
    a reader can reconstruct every denominator.
    """
    smiles_or_none = canonical_smiles(generated, isomeric=isomeric)
    valid_smiles = [s for s in smiles_or_none if s is not None]
    n_valid = len(valid_smiles)

    # You cannot have more valid molecules than you sampled. If this fires, the
    # generated list was not truncated to n_samples before being measured, and
    # every rate below is divided by the wrong denominator: validity would come
    # out above 1.0. A batch can come back larger than batch_size, so this is a
    # reachable state rather than a theoretical one, and it is latent on a
    # low-validity model -- it only shows once the model is good, which is to
    # say on exactly the runs worth reporting. Raise rather than report a rate
    # above one.
    if n_valid > n_sampled:
        raise ValueError(
            f"{n_valid} valid molecules from n_sampled={n_sampled}. The "
            "generated list was not truncated to n_samples before being "
            "measured, so every funnel rate would divide by the wrong "
            "denominator. See Workflow.sample_molecules."
        )

    # Funnel stage 1: valid / N.
    validity = n_valid / n_sampled if n_sampled else 0.0

    # Funnel stage 2: unique canonical SMILES among valid / valid.
    unique_valid_smiles = sorted(set(valid_smiles))
    n_unique_valid = len(unique_valid_smiles)
    uniqueness = n_unique_valid / n_valid if n_valid else 0.0

    # Funnel stage 3: unique valid absent from the training split / unique valid.
    # The training side is canonicalized too, or a molecule the model copied and
    # wrote differently would count as novel.
    training_canonical = {
        s for s in canonical_smiles(training_smiles, isomeric=isomeric) if s
    }
    novel_smiles = [s for s in unique_valid_smiles if s not in training_canonical]
    n_novel = len(novel_smiles)
    novelty = n_novel / n_unique_valid if n_unique_valid else 0.0

    # The funnel composite: unique, valid and novel over N. Equal to the product
    # of the three stages above, computed from the counts so it does not inherit
    # their rounding.
    vun = n_novel / n_sampled if n_sampled else 0.0

    results: dict = {
        "validity": validity,
        "uniqueness": uniqueness,
        "novelty": novelty,
        "vun": vun,
        "n_sampled": n_sampled,
        "n_valid": n_valid,
        "n_unique_valid": n_unique_valid,
        "n_unique_valid_novel": n_novel,
    }

    # Novelty against nothing is not novelty. With an empty reference every
    # molecule is absent from it, so `novelty` came out 1.0 and `vun` came out
    # at the uniqueness rate -- the best numbers the funnel can report, handed
    # to a reader as measurements. The only trace was
    # `novelty_n_reference_molecules: 0`, and `near_duplicate_rate`, the metric
    # that would have exposed it, is the one that goes null. These are
    # categorized nulls instead, which is what the envelope is for.
    if not training_canonical:
        reason = (
            "insufficient_sample: the novelty reference corpus is empty, so "
            "there is nothing to be novel against. Check "
            "`novelty_reference_sets`, or the training split it defaults to."
        )
        for key in ("novelty", "vun"):
            results[key] = None
            results.setdefault("_filter_unavailable", {})[key] = reason

    # near_duplicate_rate: over unique valid molecules, the fraction whose
    # nearest training neighbor is closer than the threshold. This is the metric
    # that separates a model with high novelty from a model that memorized and
    # then added a methyl.
    if training_canonical and unique_valid_smiles:
        max_sims = max_similarity_to_reference(
            unique_valid_smiles, sorted(training_canonical)
        )
        scored = [s for s in max_sims if s is not None]
        results["near_duplicate_rate"] = (
            sum(1 for s in scored if s > NEAR_DUPLICATE_THRESHOLD) / len(scored)
            if scored
            else 0.0
        )
        # The threshold and the denominator, as supporting fields. The rate is
        # a step function of the cut and the cut is calibrated for drug-like
        # space: leave-one-out on the committed degrader corpus gives a median
        # maximum ECFP4 Tanimoto of 0.905 with 50-55% above 0.9, against 0%
        # for ZINC250k and 0% for Batt-SLM. So a model that reproduces the
        # degrader training distribution perfectly reports about 0.55 here,
        # and the number is unreadable across programs without the cut beside
        # it. The per-corpus leave-one-out line is the baseline to plot it
        # against and is not computed here.
        results["near_duplicate_rate_threshold"] = NEAR_DUPLICATE_THRESHOLD
        results["near_duplicate_rate_n_scored"] = len(scored)
    else:
        results["near_duplicate_rate"] = None
        results["near_duplicate_rate_threshold"] = NEAR_DUPLICATE_THRESHOLD
        results["near_duplicate_rate_n_scored"] = 0

    # internal_diversity: mean pairwise Tanimoto distance over unique valid.
    if n_unique_valid >= 2:
        diversity = compute_internal_diversity(
            unique_valid_smiles, max_mols=subsample, seed=seed
        )
        results["internal_diversity"] = diversity["internal_diversity"]
        # Supporting fields: `AGENTS.md` requires the subsample size and seed
        # wherever a metric is subsampled, and this is the one metric in the
        # core table that subsamples.
        results["internal_diversity_sample_size"] = diversity["n_molecules"]
        results["internal_diversity_sample_seed"] = seed
    else:
        results["internal_diversity"] = None

    # scaffold_diversity: unique Bemis-Murcko scaffolds / unique valid.
    if n_unique_valid:
        computed = [bemis_murcko(smi) for smi in unique_valid_smiles]
        # Falsy, not just None: RDKit returns an empty SMILES for a molecule with
        # no ring system, and counting that as a scaffold adds one phantom
        # scaffold to the tally. `_budget.top100_scaffold_count` and
        # `_components` already exclude it, so counting it here made two keys
        # over the same molecules disagree by one -- visible in
        # `protac_goal_directed/jobs/smoke_rl`, where 34 unique valid molecules
        # report `n_scaffolds` 4 against `top100_scaffold_count` 3. On a corpus
        # that is half acyclic the phantom group also absorbs half the sample
        # into a single "scaffold", so `scaffold_diversity` reads as near
        # collapse for a perfectly diverse set of solvents.
        scaffolds = {s for s in computed if s}
        n_no_ring_system = sum(1 for s in computed if s == "")
        results["scaffold_diversity"] = len(scaffolds) / n_unique_valid
        results["n_scaffolds"] = len(scaffolds)
        # Supporting field: with it, a low `scaffold_diversity` can be read as
        # "mostly acyclic" rather than "collapsed onto one scaffold".
        results["n_no_ring_system"] = n_no_ring_system
    else:
        results["scaffold_diversity"] = None
        results["n_scaffolds"] = 0
        results["n_no_ring_system"] = 0

    # filter_pass_rate, Ro5_pass_rate, property_window_rate -- same denominator.
    from ._filters import compute_filter_metrics, compute_property_window_rate

    filter_metrics, filter_unavailable = compute_filter_metrics(unique_valid_smiles)
    window_metrics, window_unavailable = compute_property_window_rate(
        unique_valid_smiles, property_window or {}
    )
    filter_metrics.update(window_metrics)
    filter_unavailable.update(window_unavailable)
    results.update(filter_metrics)
    # Merged, not assigned: the novelty block above may already have put its
    # own reason here, and assigning dropped it.
    results.setdefault("_filter_unavailable", {}).update(filter_unavailable)

    # Synthetic accessibility over unique valid molecules.
    from rdkit import Chem

    sa_values = []
    n_unscored = 0
    for smi in unique_valid_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            sa_values.append(sa_score(mol))
        except Exception:
            # Counted rather than dropped. The mean was taken over whatever
            # happened to score, with no record of the denominator, so a run
            # where a third of the molecules failed read as better than one
            # where none did.
            n_unscored += 1
    results["sa_score_n_unscored"] = n_unscored
    if sa_values:
        results["sa_score_mean"] = float(np.mean(sa_values))
        results["sa_score_median"] = float(np.median(sa_values))
    else:
        results["sa_score_mean"] = None
        results["sa_score_median"] = None

    return results
