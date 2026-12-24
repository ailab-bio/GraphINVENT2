"""
Structural-alert and property-window filters.

`filter_pass_rate` is MCF and PAINS only, which is what AGENTS.md defines.
MOSES's own `get_all_metrics` filter additionally requires every atom to be in
an allowed element set and the molecule to be a single fragment; we deliberately
do not include those two, so our number is not MOSES's number and should not be
compared to one without saying so.

Sources:
  MCF   22 SMARTS vendored from the MOSES project's `moses/metrics/mcf.csv`,
        kept in `tools/data/mcf.csv` with its provenance in tools/README.md.
        Polykovskiy et al., Front. Pharmacol. 11:565644 (2020).
  PAINS RDKit's own FilterCatalog, Baell & Holloway, J. Med. Chem. 53:2719
        (2010).
"""

from __future__ import annotations

import csv
from functools import lru_cache

from ._core import TOOLS

# tools/data/, not src/: it is externally sourced data, inventoried in
# tools/README.md alongside every other external dependency.
MCF_PATH = TOOLS / "data" / "mcf.csv"

# Lipinski et al., Adv. Drug Deliv. Rev. 46:3 (2001).
RO5_LIMITS = {"mw": 500.0, "logp": 5.0, "hbd": 5, "hba": 10}


@lru_cache(maxsize=1)
def _mcf_patterns() -> tuple:
    """The MCF SMARTS, compiled once."""
    from rdkit import Chem

    if not MCF_PATH.exists():
        raise FileNotFoundError(
            f"{MCF_PATH} is missing, so filter_pass_rate cannot be computed.\n"
            "It is the MCF SMARTS set vendored from MOSES; run tools/install.sh."
        )
    patterns = []
    with open(MCF_PATH) as handle:
        for row in csv.DictReader(handle):
            query = Chem.MolFromSmarts(row["smarts"])
            if query is None:
                raise ValueError(f"MCF entry {row['names']} is not valid SMARTS")
            patterns.append(query)
    return tuple(patterns)


@lru_cache(maxsize=1)
def _pains_catalog():
    """RDKit's PAINS filter catalog, built once."""
    from rdkit.Chem import FilterCatalog
    from rdkit.Chem.FilterCatalog import FilterCatalogParams

    params = FilterCatalogParams()
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog.FilterCatalog(params)


def passes_filters(mol) -> bool:
    """True when the molecule matches no MCF pattern and no PAINS alert."""
    if any(mol.HasSubstructMatch(query) for query in _mcf_patterns()):
        return False
    return not _pains_catalog().HasMatch(mol)


@lru_cache(maxsize=200_000)
def passes_filters_smiles(smiles: str) -> bool:
    """
    `passes_filters`, memoized on the SMILES.

    A sampling job asks this of the same molecule at least three times: once in
    triage, once for `filter_pass_rate` over the sample, and once for
    `filter_pass_rate_filtered` over the survivors. Measured at reporting scale
    the alert scan is about five seconds a pass, and the answer cannot change
    between them.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    return bool(mol is not None and passes_filters(mol))


def ro5_violations(mol) -> int:
    """
    How many of Lipinski's four criteria the molecule violates.

    MW <= 500, logP <= 5, HBD <= 5, HBA <= 10; Lipinski et al., Adv. Drug
    Deliv. Rev. 46:3 (2001).
    """
    from rdkit.Chem import Crippen, Descriptors, Lipinski

    violations = 0
    violations += Descriptors.MolWt(mol) > RO5_LIMITS["mw"]
    violations += Crippen.MolLogP(mol) > RO5_LIMITS["logp"]
    violations += Lipinski.NumHDonors(mol) > RO5_LIMITS["hbd"]
    violations += Lipinski.NumHAcceptors(mol) > RO5_LIMITS["hba"]
    return int(violations)


def passes_ro5(mol) -> bool:
    """
    True when the molecule violates at most one of Lipinski's criteria.

    This is the rule as written: Lipinski et al., Adv. Drug Deliv. Rev. 46:3
    (2001) state that poor absorption is more likely when *two or more*
    criteria are violated, so a single violation is a pass. Much of the
    generative-modeling literature instead reports all-four-satisfied, which is
    stricter; our number is not that number and is not comparable to it.
    """
    return ro5_violations(mol) <= 1


def compute_filter_metrics(unique_valid_smiles: list) -> tuple:
    """
    `filter_pass_rate` and `Ro5_pass_rate` over the unique valid molecules,
    which is the denominator AGENTS.md gives both.

    Returns (metrics, unavailable) so the caller can record why a metric is
    null rather than guessing.
    """
    from rdkit import Chem

    metrics: dict = {}
    unavailable: dict = {}

    # Parsed once. Building `parsed` and then `mols` from it called
    # MolFromSmiles twice on every molecule of the sample, in this function and
    # in the one below, each of which runs twice per job -- four redundant
    # passes over 10,000 molecules.
    pairs = [(smi, Chem.MolFromSmiles(smi)) for smi in unique_valid_smiles]
    parsed = [smi for smi, mol in pairs if mol is not None]
    mols = [mol for _, mol in pairs if mol is not None]
    if not mols:
        metrics["filter_pass_rate"] = None
        metrics["Ro5_pass_rate"] = None
        unavailable["filter_pass_rate"] = (
            "insufficient_sample: no unique valid molecules to filter"
        )
        unavailable["Ro5_pass_rate"] = (
            "insufficient_sample: no unique valid molecules to filter"
        )
    else:
        metrics["filter_pass_rate"] = sum(
            1 for smi in parsed if passes_filters_smiles(smi)
        ) / len(mols)
        metrics["Ro5_pass_rate"] = sum(1 for mol in mols if passes_ro5(mol)) / len(mols)

    return metrics, unavailable


def compute_property_window_rate(unique_valid_smiles: list, bounds: dict) -> tuple:
    """
    `property_window_rate`: the fraction of unique valid molecules whose every
    named property falls inside its stated numeric window.

    This replaces `bRo5_pass_rate`, which was ill-posed. "Beyond Rule of 5"
    names the region compounds fall *into* by exceeding Ro5, not an envelope
    they stay *within*, so a pass rate against it has no definition. One
    parameterized window generalizes instead: Ro5 bounds for drug-like
    datasets, a degrader window for bifunctionals, the property set of the
    objective for the battery program. The bounds are echoed into metrics.json
    beside the value as `property_window_rate_bounds`, because the rate means
    nothing without them and a table that omits them cannot be compared with
    another.

    `bounds` is {property_name: [low, high]}, where either end may be null for
    an open interval.
    """
    from rdkit import Chem

    from ._properties import PROPERTY_REGISTRY

    metrics: dict = {"property_window_rate_bounds": bounds or None}
    unavailable: dict = {}

    if not bounds:
        metrics["property_window_rate"] = None
        unavailable["property_window_rate"] = (
            "not_configured: no property_window is set for this "
            "experiment, and the rate is undefined without explicit bounds"
        )
        return metrics, unavailable

    unknown = sorted(set(bounds) - set(PROPERTY_REGISTRY))
    if unknown:
        raise ValueError(
            f"property_window names {unknown}, which are not property "
            f"functions. Known: {', '.join(sorted(PROPERTY_REGISTRY))}."
        )

    mols = [m for m in (Chem.MolFromSmiles(smi) for smi in unique_valid_smiles) if m]
    if not mols:
        metrics["property_window_rate"] = None
        unavailable["property_window_rate"] = (
            "insufficient_sample: no unique valid molecules to measure"
        )
        return metrics, unavailable

    # Each property is evaluated once per molecule. Testing the two bounds as
    # separate expressions computed it twice whenever both are set, which is
    # the usual case and which logP and TPSA are the expensive members of.
    inside = 0
    for mol in mols:
        for name, (low, high) in bounds.items():
            value = PROPERTY_REGISTRY[name](mol)
            if (low is not None and value < low) or (high is not None and value > high):
                break
        else:
            inside += 1
    metrics["property_window_rate"] = inside / len(mols)
    return metrics, unavailable


# The triage stack, in the order it is applied. Named in the output so a
# reader never has to infer which gates a `_filtered` number passed.
TRIAGE_STAGES = {
    "drug_like": ("structural_alerts", "synthesizability"),
    "bifunctional": ("structural_alerts", "retrotac", "warhead_synthesizability"),
    # No structural-alert stage, and that is a deliberate departure from the
    # stack as first specified. MCF and PAINS encode assay-interference and
    # mammalian-toxicity liabilities for a compound that will enter an animal,
    # and they carry no meaning for an electrolyte solvent. Measured here:
    # they reject 7 of the 15 reference solvents in this program's own
    # oracle-validation set -- DMF, DEF, methyl and ethyl formate,
    # dimethoxymethane, diethoxymethane and 1,1-dimethoxyethane -- and 18.9%
    # of a 2,000-molecule sample of the real Batt-SLM training corpus. MCF7
    # (`[#6&!H0]=[#8]`) takes the formates and formamides and MCF19
    # (`[#6&!H0](-&!@[#8])-&!@[#8]`) takes the acyclic acetals, which are the
    # leading non-fluorinated weakly-solvating chemotype and the chemistry
    # this campaign searches for.
    #
    # The published funnel has no such stage either: its `S_f3` term is an
    # element exclusion, and its verification stages are permittivity, SA
    # score, maximum Tanimoto, CPI, then literature and manual checks (SI
    # section 5). Including an alert stage would make our funnel
    # un-comparable to the published one, which is the comparison the battery
    # claim rests on.
    # `synthesizability` added 2026-12-15. The published funnel has an SA-score
    # stage -- SI section 5 lists permittivity, SA score, maximum Tanimoto, CPI,
    # then the literature and manual checks -- and this stack omitted it, so our
    # funnel was missing a gate the comparison depends on. It is whole-molecule
    # SA, as for the drug-like and surfactant stacks: an electrolyte solvent is
    # small and structurally simple, so none of the reasons the bifunctional and
    # cage stacks move the gate onto a fragment apply.
    #
    # It is NOT inert at this size. Measured on a seeded 3,000-molecule sample
    # of the real Batt-SLM corpus: median SA 3.44, and `sa_score < 4.5` passes
    # 91.87%, so it rejects 8.13% of molecules that were actually selected as
    # solvents. That is close to the 93.93% it passes on drug-like ZINC, which
    # is the matched-permissiveness figure AGENTS.md quotes.
    #
    # It runs SECOND rather than in the published position after permittivity,
    # because permittivity is not computable here and a stack stops at its first
    # blocker: ordered the published way, the SA gate would never run and would
    # report nothing. This is the same convention the surfactant and cage stacks
    # use -- compute what is computable, then stop loudly -- and it means the
    # per-stage denominators differ from the published funnel's. Say so when
    # quoting them.
    "battery_solvent": (
        "no_fluorine",
        "synthesizability",
        "dielectric_constant",
        "chelation_propensity",
    ),
    # No structural-alert stage, for the reason the battery stack has none:
    # MCF and PAINS encode liabilities for a compound entering an animal and a
    # catalytic host is not one. No whole-molecule SA stage either, for the
    # reason the bifunctional stack moves SA to the warhead and more so -- SA
    # score reads size as difficulty and a cage is three to four times a
    # PROTAC -- so the gate moves to the ligand, where the fragment is
    # drug-sized and SA behaves.
    "coordination_cage": (
        "assembles",
        "enclosed_cavity",
        "ligand_synthesizability",
    ),
    # No structural-alert stage, for the reason the battery stack has none: MCF
    # and PAINS encode assay-interference and mammalian-toxicity liabilities for
    # a compound that will enter an animal, and a detergent is not one.
    #
    # SA score DOES apply at the whole-molecule level here, unlike the
    # bifunctional and cage stacks, and it is first. A surfactant is small and
    # structurally simple -- a head group on an alkyl chain -- so SA behaves on
    # it the way it behaves on a drug-like molecule, and none of the reasons to
    # move the gate elsewhere apply. It runs before `amphiphilicity` because it
    # is the cheap screen of the two, which is the same ordering the battery and
    # cage stacks use: run what is computable, then stop loudly.
    "surfactant": (
        "synthesizability",
        "amphiphilicity",
    ),
}

# Surfactant amphiphilicity gate: requires BOTH an apolar tail (at least six
# contiguous acyclic sp3 carbons, or a C4+ perfluoroalkyl chain) AND a polar
# headgroup spanning anionic (sulfate, sulfonate, carboxylate, phosphate),
# cationic (quaternary/protonated ammonium, pyridinium, imidazolium),
# zwitterionic (betaine/amine oxide), and nonionic (oligo-ethoxylate, polyol,
# alkanolamide) surfactant families.
_SURFACTANT_TAIL_SMARTS = (
    "[CX4;R0][CX4;R0][CX4;R0][CX4;R0][CX4;R0][CX4;R0]",
    "[CX4;R0](F)(F)[CX4;R0](F)(F)[CX4;R0](F)(F)[CX4;R0](F)(F)",
)
_SURFACTANT_HEAD_SMARTS = (
    # Anionic: sulfate, sulfonate, carboxylate, phosphate/phosphonate
    "[SX4](=[OX1])(=[OX1])([OX2,OX1-])",
    "[CX3](=[OX1])[OX2H1,OX1-]",
    "[PX4](=[OX1])([OX2,OX1-])([OX2,OX1-])",
    # Cationic / zwitterionic: quaternary or protonated N, amine oxide
    "[NX4+;!$([N+](=O)[O-])]",
    "[nX3+]",
    "[NX4+]([OX1-])",
    # Nonionic: oligo-ethoxylate, vicinal polyol/sugar, amide/alkanolamide
    "[OX2][CX4][CX4][OX2]",
    "[OX2H][CX4][CX4][OX2H]",
    "[CX3](=[OX1])[NX3]",
)
_SURFACTANT_TAIL_PATTERNS = None
_SURFACTANT_HEAD_PATTERNS = None


def _is_amphiphilic(mol) -> bool:
    """True when `mol` carries both an apolar tail and a polar headgroup."""
    global _SURFACTANT_TAIL_PATTERNS, _SURFACTANT_HEAD_PATTERNS
    from rdkit import Chem

    if _SURFACTANT_TAIL_PATTERNS is None:
        _SURFACTANT_TAIL_PATTERNS = [
            Chem.MolFromSmarts(s) for s in _SURFACTANT_TAIL_SMARTS
        ]
        _SURFACTANT_HEAD_PATTERNS = [
            Chem.MolFromSmarts(s) for s in _SURFACTANT_HEAD_SMARTS
        ]
    has_tail = any(mol.HasSubstructMatch(p) for p in _SURFACTANT_TAIL_PATTERNS if p)
    has_head = any(mol.HasSubstructMatch(p) for p in _SURFACTANT_HEAD_PATTERNS if p)
    return has_tail and has_head

# The two battery property stages that cannot be computed, and why. They are
# raised rather than skipped, so a battery `_filtered` number is a categorized
# null and never a number produced by some other dataset's stack.
#
# dielectric_constant: the published gate is epsilon < 10 from LF-MLR-DC-200,
# a linear fit of permittivity against squared dipole moment below 4.0 D with
# an MLR ensemble above it (SI section 2.5). The architecture is specified and
# the fitted coefficients appear only in raster Figure S15, so the published
# stage cannot be reproduced; a refit against the 87 published DC_Pred outputs
# would be a substituted model and must be reported as one.
#
# chelation_propensity: the gate is cpi < 0.5 from the coefficients committed
# at tools/data/cpi_logistic_coefficients.txt, which are implementable -- but
# the four features (maximum O/N solvent-accessible surface area and the
# Boltzmann-weighted counts of 1,3-, 1,4- and 1,5-O pairs) are computed over 50
# ETKDG conformers with MMFF optimization per molecule, which is seconds to
# tens of seconds each and does not fit a 60,000-molecule funnel on the laptop
# path. It needs the same subsample-and-cache treatment the decomposition has.
_BATTERY_STAGE_BLOCKERS = {
    "dielectric_constant": (
        "the epsilon < 10 gate needs LF-MLR-DC-200, whose architecture is in "
        "SI section 2.5 and whose fitted coefficients are published only in "
        "raster Figure S15; no substitute model is declared"
    ),
    "chelation_propensity": (
        "the cpi < 0.5 gate needs the four conformer-averaged features behind "
        "tools/data/cpi_logistic_coefficients.txt, which cost 50 ETKDG "
        "embeddings and MMFF optimizations per molecule and have no cached "
        "implementation here"
    ),
}


# Metals a cage vertex may be, mirroring `DATIVE_ACCEPTORS` in
# parameters/config.py and `CAGE_METALS` in scripts/cage-create-dataset.py.
CAGE_METALS = frozenset({"Fe", "Co", "Ni", "Zn", "Cu", "Mn", "Ru", "Pd", "Pt", "Ga"})

# Coordination numbers each metal may show, as the dataset builder enforces.
CAGE_COORDINATION = {
    "Fe": (4, 6),
    "Co": (4, 6),
    "Ni": (4, 6),
    "Zn": (4, 6),
    "Cu": (2, 6),
    "Mn": (4, 6),
    "Ru": (6, 6),
    "Pd": (4, 4),
    "Pt": (4, 4),
    "Ga": (4, 6),
}

# A cage needs at least this many metal vertices to be an assembly rather than
# a mononuclear complex. Two rather than four, because the program's corpus is
# M4L6 but the gate should not assume the stoichiometry it is trying to measure.
MIN_CAGE_METALS = 2

# The two cage stages that cannot be computed, and why. Raised rather than
# skipped, so a cage `_filtered` number is a categorized null instead of a
# number some other stack produced.
_CAGE_STAGE_BLOCKERS = {
    "enclosed_cavity": (
        "the >= 50 A^3 gate is a property of a 3D structure and a generated "
        "cage is a 2D graph, so it needs an embedding first; ETKDG on a "
        "400-atom metal-organic cage is unmeasured and may need stk or an xTB "
        "optimization, which is TODO 92"
    ),
    "ligand_synthesizability": (
        "the sa_score < 4.5 gate applies to each ligand after the metals are "
        "stripped, and nothing here extracts ligands from a cage graph; it is "
        "computable from the graph and sits behind enclosed_cavity, so it is "
        "unreachable until that is resolved"
    ),
}


class MissingStage(RuntimeError):
    """
    A declared triage stage that this code cannot compute.

    Carries `rates`, the pass rates of the stages that DID run before the gap.
    The battery stack scans the whole sample for fluorine and then raises, so
    without this the one battery stage that is implemented reported nothing and
    the scan -- up to 60,000 molecules parsed, at `battery_goal_directed`'s
    sample size -- was spent for nothing. It is also where AGENTS.md's "the
    battery triage stack's stage rates are not emitted" was true.
    """

    def __init__(self, message: str, rates: dict | None = None) -> None:
        super().__init__(message)
        self.rates = dict(rates or {})


def triage(
    unique_valid_smiles: list,
    *,
    stack: str,
    retrotac_by_smiles: dict | None = None,
    warhead_by_smiles: dict | None = None,
) -> tuple:
    """
    The molecules that survive triage, and the pass rate at each stage.

    Returns `(kept, rates)`. `rates` carries one `<stage>_pass_rate` per stage,
    each denominated over the molecules that *reached* that stage, plus
    `triage_pass_rate` end to end over the unique valid molecules and
    `triage_stages` naming the stack in order.

    Three stacks, selected by name from `stack`. It used to be two, selected on
    the `bifunctional` boolean, which had no third value: a battery experiment
    sets `bifunctional: false` and so ran the drug-like stack in silence, where
    MCF/PAINS alerts reject DMF, DEF, the formates and the acyclic acetals the
    solvent campaign is searching for.

    Synthesizability is not one measurement, which is why the first two stacks
    differ. A drug-like molecule is gated on its own SA score. A bifunctional
    one cannot be: SA score reads a PROTAC's size as difficulty and rejects
    chemistry that demonstrably exists, so the whole molecule is gated on
    RetroTAC and the SA gate moves to the warhead, where the fragment is
    drug-sized and SA behaves. The battery stack is not a synthesizability
    question at all; it is the property funnel the solvent campaign is judged
    on, and two of its four stages raise `MissingStage` because they cannot be
    computed -- see `_BATTERY_STAGE_BLOCKERS`.

    A molecule with no RetroTAC score or no usable warhead fails that stage
    rather than passing it. The stage rates make that visible: a collapsing
    `warhead_synthesizability_pass_rate` with a collapsing
    `split_success_rate` beside it is a decomposition problem, not a chemistry
    one.
    """
    from rdkit import Chem

    from ._budget import QUALITY_RETROTAC_MIN, QUALITY_SA_MAX
    from ._properties import sa_score

    if stack not in TRIAGE_STAGES:
        raise ValueError(
            f"triage_stack: {stack!r} is not a triage stack.\n"
            f"Valid values: {', '.join(sorted(TRIAGE_STAGES))}."
        )
    bifunctional = stack == "bifunctional"
    stages = TRIAGE_STAGES[stack]
    rates: dict = {"triage_stages": list(stages)}
    kept = [smi for smi in unique_valid_smiles if smi]
    n_entered = len(kept)

    def record(stage: str, survivors: list, reached: int) -> list:
        rates[f"{stage}_pass_rate"] = len(survivors) / reached if reached else None
        rates[f"{stage}_n_reached"] = reached
        return survivors

    if "structural_alerts" in stages:
        reached = len(kept)
        survivors = [smi for smi in kept if passes_filters_smiles(smi)]
        kept = record("structural_alerts", survivors, reached)

    if bifunctional:
        reached = len(kept)
        scores = retrotac_by_smiles or {}
        kept = record(
            "retrotac",
            [
                s
                for s in kept
                if (scores.get(s) is not None and scores[s] >= QUALITY_RETROTAC_MIN)
            ],
            reached,
        )
        reached = len(kept)
        warheads = warhead_by_smiles or {}
        survivors = []
        for smi in kept:
            warhead = warheads.get(smi)
            mol = Chem.MolFromSmiles(warhead) if warhead else None
            if mol is not None and sa_score(mol) < QUALITY_SA_MAX:
                survivors.append(smi)
        kept = record("warhead_synthesizability", survivors, reached)
    elif stack == "coordination_cage":
        # `assembles`: one connected component carrying at least
        # MIN_CAGE_METALS metal vertices, each at a coordination number its
        # element supports. This is the gate whose absence produced
        # Ahmad (2024)'s result -- a cage that comes back as four fragments is
        # not a cage -- and it is computable from the 2D graph alone.
        reached = len(kept)
        survivors = []
        for smi in kept:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            if len(Chem.GetMolFrags(mol)) != 1:
                continue
            metals = [a for a in mol.GetAtoms() if a.GetSymbol() in CAGE_METALS]
            if len(metals) < MIN_CAGE_METALS:
                continue
            if all(
                CAGE_COORDINATION[atom.GetSymbol()][0]
                <= atom.GetDegree()
                <= CAGE_COORDINATION[atom.GetSymbol()][1]
                for atom in metals
            ):
                survivors.append(smi)
        kept = record("assembles", survivors, reached)

        blocked = "; ".join(
            f"{stage}: {reason}" for stage, reason in _CAGE_STAGE_BLOCKERS.items()
        )
        raise MissingStage(
            "the coordination_cage triage stack stops after assembles, because "
            f"{len(_CAGE_STAGE_BLOCKERS)} of its stages are not implemented -- "
            f"{blocked}. Every cage `_filtered` metric is null until they are, "
            "rather than a number produced by another dataset's stack.",
            rates,
        )
    elif stack == "battery_solvent":
        # An element-exclusion check, which nothing in src/ implemented: the
        # campaign is defined as *non*-fluorinated and about 20% of the
        # Batt-SLM corpus is fluorinated, so with no gate the funnel's own
        # defining criterion was never applied.
        reached = len(kept)
        survivors = []
        for smi in kept:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None and not any(
                atom.GetSymbol() == "F" for atom in mol.GetAtoms()
            ):
                survivors.append(smi)
        kept = record("no_fluorine", survivors, reached)

        # Whole-molecule SA score, the published funnel's own gate. Second
        # rather than in its published position, because the stage that would
        # precede it there is not computable; see TRIAGE_STAGES.
        reached = len(kept)
        survivors = []
        for smi in kept:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None and sa_score(mol) < QUALITY_SA_MAX:
                survivors.append(smi)
        kept = record("synthesizability", survivors, reached)

        blocked = "; ".join(
            f"{stage}: {reason}" for stage, reason in _BATTERY_STAGE_BLOCKERS.items()
        )
        raise MissingStage(
            "the battery_solvent triage stack stops after synthesizability, "
            f"because {len(_BATTERY_STAGE_BLOCKERS)} of its stages are not "
            f"implemented -- {blocked}. Every battery `_filtered` metric is "
            "null until they are, rather than a number produced by another "
            "dataset's stack.",
            rates,
        )
    elif stack == "surfactant":
        # Whole-molecule SA score, then structural amphiphilicity (apolar tail
        # + polar headgroup). No MCF/PAINS alerts because a surfactant is not a
        # mammalian drug candidate.
        reached = len(kept)
        survivors = []
        for smi in kept:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None and sa_score(mol) < QUALITY_SA_MAX:
                survivors.append(smi)
        kept = record("synthesizability", survivors, reached)

        reached = len(kept)
        survivors = []
        for smi in kept:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None and _is_amphiphilic(mol):
                survivors.append(smi)
        kept = record("amphiphilicity", survivors, reached)
    else:
        reached = len(kept)
        survivors = []
        for smi in kept:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None and sa_score(mol) < QUALITY_SA_MAX:
                survivors.append(smi)
        kept = record("synthesizability", survivors, reached)

    rates["triage_pass_rate"] = len(kept) / n_entered if n_entered else None
    rates["triage_n_entered"] = n_entered
    rates["triage_sa_max"] = QUALITY_SA_MAX
    if bifunctional:
        rates["triage_retrotac_min"] = QUALITY_RETROTAC_MIN
    return kept, rates
