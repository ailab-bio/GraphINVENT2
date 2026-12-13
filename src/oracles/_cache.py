"""Cached oracle wrapper with deduplication and call counting."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._base import BaseOracle


class CachedOracle:
    """
    Wraps any oracle with result caching, deduplication, and call counting.

    Oracle calls are only made for SMILES strings not seen before; previously
    evaluated molecules are returned from the in-memory cache without
    incrementing the call counter.  This matches the PMO benchmark protocol of
    counting unique molecule evaluations only.

    Parameters
    ----------
    oracle : BaseOracle
        The oracle to wrap.

    Examples
    --------
    >>> from oracles import OracleFactory
    >>> spec = {"type": "python", "target": "mymodule:score"}
    >>> cached = OracleFactory.create_cached("my_target", spec)   # doctest: +SKIP
    >>> scores = cached(["CCO", "c1ccccc1"])                      # doctest: +SKIP
    >>> cached.call_count                                         # doctest: +SKIP
    2
    """

    @staticmethod
    @lru_cache(maxsize=500_000)
    def _key(smiles: str) -> str:
        """
        Canonical form of *smiles*, which is what the cache is keyed on.

        Two spellings of one molecule have to collapse to one key, or the same
        compound is submitted twice and the oracle-call count -- the
        authoritative record of the budget spent -- counts it twice. An
        unparseable string is used as given; it will score zero either way.

        Memoized because this is called once per molecule per component per
        step, and an RL run re-proposes the same molecules constantly. Measured
        on 1,000 real degraders at 208 us a call: six components over ten steps
        is 12.5 s, so a 200-step campaign spends about four minutes doing
        nothing but re-deriving strings it already had. The function is pure,
        so the memo cannot change a score.
        """
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol) if mol is not None else smiles

    def __init__(self, oracle: "BaseOracle") -> None:
        self._oracle = oracle
        self._cache: dict[str, float] = {}
        self._uncertainty_cache: dict[str, float] = {}
        self._call_count: int = 0
        # Chronological log of (cumulative_call_count, score) for newly evaluated molecules
        self._optimization_log: list[tuple[int, float]] = []
        # Whether a new molecule moves the budget counter. The budget counts
        # molecules scored during optimization; the sample drawn from each
        # budget checkpoint afterward is scored for reporting and is not
        # charged. A 10,000-call run produces three such samples, so left
        # metered the counter would finish at four times the budget it was
        # supposed to respect.
        self.metering: bool = True

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def __call__(self, smiles: list) -> list:
        """
        Score a list of SMILES, using the cache for previously seen molecules.

        Parameters
        ----------
        smiles : list of str or None
            Input SMILES.  None entries receive score 0.0 without oracle call.

        Returns
        -------
        list of float
            Scores in [0, 1].
        """
        keys = [self._key(s) if s is not None else None for s in smiles]

        # Identify new, unique molecules that need oracle calls.
        seen: set = set()
        unique_new: list = []
        for key in keys:
            if key is None or key in self._cache or key in seen:
                continue
            unique_new.append(key)
            seen.add(key)

        if unique_new:
            new_scores = self._oracle(unique_new)
            for smi, score in zip(unique_new, new_scores):
                self._cache[smi] = float(score)
                if not self.metering:
                    continue
                self._call_count += 1
                self._optimization_log.append((self._call_count, float(score)))

        return [self._cache.get(k, 0.0) if k is not None else 0.0 for k in keys]

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    @property
    def call_count(self) -> int:
        """Total number of unique oracle calls made so far."""
        return self._call_count

    @property
    def optimization_log(self) -> list:
        """
        Chronological record of oracle evaluations.

        Returns
        -------
        list of (cumulative_call_count, score)
            One entry per unique molecule evaluated so far.
        """
        return list(self._optimization_log)

    def predict_with_uncertainty(self, smiles: list) -> tuple:
        """
        Score with uncertainty, caching both together.

        The uncertainty has to be cached alongside the score: a converging
        agent re-proposes molecules constantly, and recomputing the estimate
        would make the same molecule attract a different reward depending on
        whether it happened to be a cache hit.

        Raises
        ------
        NotImplementedError
            When the wrapped oracle provides no uncertainty estimate.
        """
        if not self.supports_uncertainty:
            raise NotImplementedError(
                f"Oracle '{self.name}' does not provide uncertainty estimates."
            )

        keys = [self._key(s) if s is not None else None for s in smiles]
        # The hit test is against the UNCERTAINTY cache. The two caches are
        # separate dicts, so a molecule scored earlier by a plain `__call__` sits
        # in `_cache` with no uncertainty recorded; testing `_cache` here read it
        # as a hit and the uncertainties below then defaulted to 0.0, which is
        # MAXIMAL reliability under every mapping in `_uncertainty.py`. That gets
        # trust backwards in the one place that governs how far an out-of-domain
        # molecule is believed, and which molecules it hit depended only on the
        # order the agent happened to propose them in.
        seen: set = set()
        unique_new: list = []
        for key in keys:
            if key is None or key in self._uncertainty_cache or key in seen:
                continue
            unique_new.append(key)
            seen.add(key)

        if unique_new:
            new_values, new_uncertainties = self._oracle.predict_with_uncertainty(
                unique_new
            )
            for smi, value, uncertainty in zip(
                unique_new, new_values, new_uncertainties
            ):
                self._uncertainty_cache[smi] = float(uncertainty)
                if smi in self._cache:
                    # Already scored, and already charged to the budget by the
                    # call that scored it. Re-submitting it bought the spread,
                    # not a new molecule, and the budget counts unique molecules.
                    # The cached score also stays as it is, so a molecule's
                    # reward cannot depend on which path reached it first.
                    continue
                self._cache[smi] = float(self._oracle.score_from_raw(value))
                if not self.metering:
                    continue
                self._call_count += 1
                self._optimization_log.append((self._call_count, self._cache[smi]))

        scores: list = []
        uncertainties: list = []
        for key in keys:
            if key is None:
                # An unparseable molecule is never submitted, so there is no
                # spread to report. Zero is safe here and only here: its score
                # is already the floor, so no reliability weight can flatter it.
                scores.append(0.0)
                uncertainties.append(0.0)
                continue
            # Indexed, not `.get`: after the loop above every key has both
            # entries, and a missing one is a bug in this class rather than a
            # molecule that deserves a default.
            scores.append(self._cache[key])
            uncertainties.append(self._uncertainty_cache[key])
        return scores, uncertainties

    @property
    def supports_uncertainty(self) -> bool:
        """Whether the wrapped oracle can report a predictive spread."""
        return bool(getattr(self._oracle, "supports_uncertainty", False))

    @property
    def name(self) -> str:
        """Delegate to the wrapped oracle's name."""
        return self._oracle.name

    def reset(self) -> None:
        """Clear the cache and reset call counters (useful between runs)."""
        self._cache.clear()
        self._uncertainty_cache.clear()
        self._call_count = 0
        self._optimization_log.clear()
