#!/usr/bin/env python3
"""
Virtual screening baseline: spend an oracle budget on a declared library.

    python scripts/screen-library.py experiments/<exp>/jobs/<rl_job> \
        --library data/datasets/tpddb_protac/train.smi --seeds 1 2 3

A generative method that does not beat random library screening at matched
budget has not demonstrated anything, so this runs for every optimization
experiment. It draws molecules uniformly at random from the library, scores
them through the same `oracles.CachedOracle` the optimization job uses, and
writes the at-budget statistics in the same `metrics.json` shape, so the
comparison needs no special casing later.

The oracle, the budget and the seeds come from the optimization job's own
resolved configuration, which is what "matched" means: the same scoring
components, the same cache semantics where one oracle call is one unique
canonical SMILES, and the same seed list.

The output goes to `<job_dir>/results/screening_<library>.json` and is read by
the optimization job through `screening_baseline_results`.

It records the raw scores it drew, per seed, in draw order. Every at-budget
statistic is computed from them by `src/metrics/_budget.py`, which is the same
code that computes the generative arm's, because `vs_delta_top10_at_*` is a
subtraction between the two and used to be a subtraction between two
separately maintained implementations that disagreed on the standard
deviation.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "src"), str(REPO / "src" / "graphinvent")]

BUDGETS = {"1k": 1000, "5k": 5000, "10k": 10000}


def read_library(path: Path) -> list:
    """Canonical SMILES from a .smi or TSV, header and blanks skipped."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out, seen = [], set()
    for i, line in enumerate(path.read_text().splitlines()):
        token = line.split("\t")[0].split()[0] if line.strip() else ""
        if not token or (i == 0 and token.upper() == "SMILES"):
            continue
        mol = Chem.MolFromSmiles(token)
        if mol is None:
            continue
        # Deduplicated on the canonical form, because an oracle call is one
        # unique molecule and a library with duplicates would otherwise buy
        # fewer distinct molecules than its size suggests.
        canonical = Chem.MolToSmiles(mol)
        if canonical not in seen:
            seen.add(canonical)
            out.append(canonical)
    return out


def build_oracle(params: dict):
    """The optimization job's complete scoring function, including built-ins."""
    from oracles import CachedOracle, OracleFactory
    from rdkit import Chem
    from rdkit.Chem import QED, Crippen

    class _BuiltinScreenOracle:
        supports_uncertainty = False

        def __init__(self, name: str, fn):
            self.name = name
            self._fn = fn

        def __call__(self, smiles_list: list) -> list:
            return self._fn(smiles_list)

    def _qed(smiles_list: list) -> list:
        out = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi) if smi else None
            try:
                out.append(float(QED.qed(mol)) if mol is not None else 0.0)
            except (ValueError, RuntimeError):
                out.append(0.0)
        return out

    def _sa_score(smiles_list: list) -> list:
        from metrics._properties import sa_score as compute_sa

        out = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi) if smi else None
            try:
                sa = float(compute_sa(mol)) if mol is not None else 6.0
            except (ValueError, RuntimeError):
                sa = 6.0
            out.append(max(0.0, min(1.0, (6.0 - sa) / 5.0)))
        return out

    def _logp_target(target: float, window: float = 5.0):
        def _fn(smiles_list: list) -> list:
            out = []
            for smi in smiles_list:
                mol = Chem.MolFromSmiles(smi) if smi else None
                try:
                    val = Crippen.MolLogP(mol) if mol is not None else target - window
                except (ValueError, RuntimeError):
                    val = target - window
                out.append(max(0.0, 1.0 - abs(val - target) / window))
            return out

        return _fn

    specs = params.get("oracles") or {}
    components = list(params.get("score_components") or [])
    if not components:
        raise SystemExit("This job declares no score_components.")

    cached = {}
    missing = []
    for name in components:
        if name in specs:
            cached[name] = CachedOracle(OracleFactory.create(name, specs[name]))
        elif name == "QED":
            cached[name] = CachedOracle(_BuiltinScreenOracle("QED", _qed))
        elif name == "sa_score":
            cached[name] = CachedOracle(_BuiltinScreenOracle("sa_score", _sa_score))
        elif name.startswith("logp_target="):
            target = float(name.split("=", 1)[1])
            cached[name] = CachedOracle(
                _BuiltinScreenOracle(name, _logp_target(target))
            )
        else:
            missing.append(name)
    if missing:
        raise SystemExit(
            f"Score component(s) {missing} are neither declared in `oracles` "
            "nor supported built-ins (QED, sa_score, logp_target=<float>).\n"
            "Silently dropping a component would score the virtual screening "
            "baseline on a different objective from the RL agent."
        )
    named = components

    # `score_type` is a behavior-selecting key, so it is validated here against
    # what this script implements rather than assumed. It was never read at
    # all: every real rl_* job happens to set `continuous` with a single
    # component, where product, AND and mean coincide, so the omission cost
    # nothing -- and a second component, or a job inheriting the `binary`
    # default from config/defaults.yaml, would have made the screen score a
    # different objective from the one the policy trains on and the delta wrong
    # in silence.
    score_type = params.get("score_type")
    if score_type not in ("continuous", "binary"):
        raise SystemExit(
            f"score_type: {score_type} is not a combination rule.\n"
            "Valid values: continuous (components multiply), binary "
            "(components are thresholded and ANDed).\n"
            "The screen has to combine components exactly as "
            "ScoringFunction does, or it is not a matched baseline."
        )
    thresholds = list(params.get("score_thresholds") or [])
    if score_type == "binary" and len(thresholds) != len(named):
        raise SystemExit(
            f"score_type: binary needs one threshold per component: "
            f"{len(named)} components ({named}) and {len(thresholds)} "
            "thresholds.\nThe generative arm thresholds each component before "
            "ANDing them, so the screen cannot do otherwise."
        )

    def score(smiles: list) -> list:
        # Exactly ScoringFunction's two rules: `continuous` multiplies the
        # components, so one failed component zeroes the product, and `binary`
        # thresholds each and ANDs the masks.
        per_component = [[float(v) for v in cached[name](smiles)] for name in named]
        if score_type == "binary":
            per_component = [
                [1.0 if v > thresholds[i] else 0.0 for v in column]
                for i, column in enumerate(per_component)
            ]
        totals = [1.0] * len(smiles)
        for column in per_component:
            for i, value in enumerate(column):
                totals[i] *= value
        return totals

    return score, cached


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "job_dir",
        type=Path,
        help="the optimization job whose oracle and budget to match",
    )
    ap.add_argument("--library", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--budget", type=int, default=10000)
    args = ap.parse_args()

    from parameters import config

    params = config.resolve(args.job_dir)
    library = read_library(args.library)
    print(f"* Library {args.library}: {len(library)} unique molecules", flush=True)
    if len(library) < args.budget:
        print(
            f"  the budget is {args.budget} and the library holds "
            f"{len(library)}, so the whole library is screened and the "
            "at-budget points above its size repeat the final value.",
            flush=True,
        )

    # How much of this library the surrogate was fitted on. At minimum the
    # library is a random matched-size sample from the training and validation
    # splits, which is also where the surrogate's labels come from, so the
    # screen is scored in-sample while the generator is scored out-of-sample.
    # That biases the margin against the generator, and the size of the bias
    # was never reported. Canonical SMILES on both sides, since a raw-string
    # comparison would miss every molecule written differently.
    overlap = None
    training_set = params.get("surrogate_training_set")
    if training_set and Path(training_set).exists():
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")

        def canonical(smiles):
            mol = Chem.MolFromSmiles(smiles)
            return Chem.MolToSmiles(mol) if mol is not None else None

        fitted_on = set()
        for line in Path(training_set).read_text().splitlines()[1:]:
            field = line.split("\t")[0].strip()
            if field:
                fitted_on.add(canonical(field))
        fitted_on.discard(None)
        library_canonical = [canonical(s) for s in library]
        shared = sum(1 for s in library_canonical if s is not None and s in fitted_on)
        overlap = shared / len(library) if library else None
        print(
            f"* {shared} of {len(library)} library molecules "
            f"({overlap:.1%}) are rows the surrogate was fitted on, so that "
            "fraction of the screen is scored in-sample.",
            flush=True,
        )
    else:
        print(
            "* surrogate_training_set is not declared or not on disk, so the "
            "in-sample fraction of this screen is unmeasured and the "
            "comparison records a null for it.",
            flush=True,
        )

    per_seed: dict = {}
    for seed in args.seeds:
        score, cached = build_oracle(params)
        order = list(library)
        random.Random(seed).shuffle(order)
        drawn = order[: args.budget]
        print(f"* seed {seed}: scoring {len(drawn)} molecules", flush=True)
        scores = score(drawn)
        calls = max(o.call_count for o in cached.values())
        # The scores this screen drew, in draw order, and nothing derived from
        # them. The at-budget statistics are computed by src/metrics/_budget.py,
        # which is the one place that computes them for the generative arm too;
        # this script had its own `top_mean` and its own population SD beside
        # them, so the two sides of `vs_delta_top10_at_*` disagreed on both.
        per_seed[seed] = {
            "n_screened": len(drawn),
            "oracle_calls": calls,
            "scores": scores,
        }
        print(f"  oracle calls {calls}, {len(scores)} scores recorded", flush=True)

    from metrics import _budget

    aggregate = _budget.screening_baseline_metrics(per_seed)
    for label in BUDGETS:
        entry = aggregate.get(f"vs_baseline_top10_at_{label}")
        if isinstance(entry, dict):
            print(
                f"* top-10 mean at {label}: {entry['mean']:.4f} (SD {entry['std']})",
                flush=True,
            )

    out_dir = args.job_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"screening_{args.library.stem}.json"
    out.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run": {
                    "kind": "virtual_screening_baseline",
                    "matched_job": str(args.job_dir),
                    "library": str(args.library),
                    "library_size": len(library),
                    "budget": args.budget,
                    "seeds": args.seeds,
                    "draw": "uniform at random, without replacement",
                    # The fraction of this library the surrogate was fitted
                    # on, and whether the budget bound at all. A screen of a
                    # library smaller than the budget is exhaustive, which is
                    # a different baseline from a matched one.
                    "surrogate_training_overlap": overlap,
                    "surrogate_training_set": (
                        str(training_set) if training_set else None
                    ),
                    "exhaustive": len(library) <= args.budget,
                },
                "metrics": aggregate,
                "per_seed": per_seed,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(f"* Wrote {out}", flush=True)
    print(
        "  Point the optimization job's screening_baseline_results at it to "
        "get vs_delta_top10_at_*.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
