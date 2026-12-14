"""
Oracles backed by a user-supplied model or function.

These are the intended route for target-specific objectives.  Rather than
depending on a curated third-party oracle collection, a user trains a surrogate
on their own assay data, saves it, and names it in the job configuration; the
provenance and quality of the model are then theirs to control and to report.

Two mechanisms cover almost everything:

``SklearnOracle``
    A pickled scikit-learn estimator over molecular fingerprints.  This covers
    the common case of a classifier or regressor trained on ChEMBL or in-house
    activity data.

``PythonOracle``
    Any importable callable taking a list of SMILES and returning a list of
    floats.  This is the escape hatch for a PyTorch model, a web service, a
    physics calculation, or anything else, with no requirement that it fit the
    scikit-learn interface.
"""

from __future__ import annotations

import importlib
import pickle
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from ._base import BaseOracle


def _featurize(
    smiles: Sequence[Optional[str]],
    radius: int,
    n_bits: int,
    use_counts: bool = False,
    descriptors: Optional[Sequence[str]] = None,
    categorical_vocab: Optional[dict] = None,
    categorical_values: Optional[dict] = None,
    use_fingerprint: bool = True,
    use_features: bool = False,
) -> Tuple[np.ndarray, List[int]]:
    """
    Morgan-fingerprint feature matrix for the parseable inputs.

    Returns the matrix together with the indices it corresponds to, so the
    caller can place predictions back into the right positions without
    featurising unparseable molecules or silently shifting the output.

    `descriptors` names RDKit descriptors to append after the fingerprint, and
    `categorical_vocab` is {column: [observed values]} giving one indicator per
    value. A generated molecule has no assay context, so `categorical_values`
    supplies the value to assume per column; the trainer records the modal
    training value for exactly this. These three must match what the model was
    fitted on, which is why the model's pickle carries them rather than the
    config repeating them.

    `use_fingerprint=False` matches a fit made with `--features descriptors`,
    the ablation. The flag has to be honored here rather than assumed, because
    the two feature layouts differ by 2,048 columns and sklearn would raise on
    the width rather than on the thing that is actually wrong.

    `use_features` swaps the connectivity atom invariants for the pharmacophoric
    ones, making the fingerprint FCFP rather than ECFP. No surrogate fitted by
    `scripts/train-surrogate.py` uses it; it exists for the vendored DRD2
    classifier, which was fitted on FCFP6 counts and is the only model here
    this repository did not fit. A model's own featurization block overrides it
    whenever the pickle carries one, exactly as it overrides radius and n_bits.
    """
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius,
        fpSize=n_bits,
        atomInvariantsGenerator=(
            rdFingerprintGenerator.GetMorganFeatureAtomInvGen() if use_features else None
        ),
    )

    rows: List[np.ndarray] = []
    valid_idx: List[int] = []
    for i, smi in enumerate(smiles):
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        parts: List[np.ndarray] = []
        if use_fingerprint:
            if use_counts:
                fp = generator.GetCountFingerprintAsNumPy(mol)
            else:
                fp = generator.GetFingerprintAsNumPy(mol)
            parts.append(np.asarray(fp, dtype=np.float64))
        if descriptors:
            from rdkit.Chem import Descriptors

            parts.append(
                np.asarray(
                    [getattr(Descriptors, d)(mol) for d in descriptors],
                    dtype=np.float64,
                )
            )
        for column, vocabulary in (categorical_vocab or {}).items():
            assumed = str((categorical_values or {}).get(column, "")).strip().lower()
            parts.append(
                np.asarray(
                    [1.0 if assumed == v else 0.0 for v in vocabulary], dtype=np.float64
                )
            )
        rows.append(np.concatenate(parts))
        valid_idx.append(i)

    if not rows:
        width = (n_bits if use_fingerprint else 0) + len(descriptors or ())
        width += sum(len(v) for v in (categorical_vocab or {}).values())
        return np.zeros((0, width), dtype=np.float64), []
    return np.vstack(rows), valid_idx


class SklearnOracle(BaseOracle):
    """
    Wraps a pickled scikit-learn estimator over molecular fingerprints.

    The pickle may hold either the estimator itself or a dict containing it;
    for a dict, ``model_key`` names the entry (``"classifier_sv"`` by default,
    matching the format used by the surrogates shipped under ``data/surrogates``).

    ``output`` selects what counts as the native value:

    ``"proba"``
        ``predict_proba(X)[:, 1]``, the positive-class probability.  Use for a
        binary activity classifier.
    ``"predict"``
        ``predict(X)``, for a regressor reporting pIC50, logS, or similar.  A
        transform is required, since the raw value is not a desirability;
        omitting it raises.
    ``"decision"``
        ``decision_function(X)``, for an SVM without calibrated probabilities.
        A transform is required here too.

    Uncertainty is available when the estimator is an ensemble exposing
    ``estimators_`` (random forest, extra trees, bagging): the spread of the
    per-estimator predictions is a cheap, well-understood proxy for how much
    the training data constrains a prediction.  It is not a calibrated
    posterior, and out-of-domain molecules can still receive a confidently
    wrong consensus, so treat it as a relative signal rather than an absolute one.

    Parameters
    ----------
    path
        Path to the pickle.
    radius, n_bits
        Morgan fingerprint parameters.  These must match whatever the model was
        trained on; there is no way to verify that from the pickle, so a
        mismatch shows up as uniformly poor predictions rather than an error.
    invalid_value
        Native value assigned to molecules RDKit cannot parse.  Defaults to 0.0,
        which for a probability means "inactive".  Set it explicitly for a
        regressor whose scale makes 0.0 a good score.
    """

    def __init__(
        self,
        name: str,
        path: str,
        transform: Optional[dict] = None,
        direction: str = "maximize",
        radius: int = 2,
        n_bits: int = 2048,
        use_counts: bool = False,
        use_features: bool = False,
        output: str = "proba",
        model_key: str = "classifier_sv",
        invalid_value: float = 0.0,
        assay_context: Optional[dict] = None,
    ) -> None:
        super().__init__(name=name, transform=transform, direction=direction)
        self.radius = radius
        self.n_bits = n_bits
        self.use_counts = use_counts
        self.use_features = use_features
        self.output = output
        self.invalid_value = invalid_value

        model_path = Path(path)
        self.model_path = model_path
        if not model_path.exists():
            raise FileNotFoundError(
                f"Surrogate model for oracle '{name}' not found at '{path}'. "
                "Surrogate pickles over GitHub's 100 MB blob limit are not "
                "committed; refit with the fit.sh in the surrogate's "
                "experiment directory, which writes the pickle and its .log."
            )
        with open(model_path, "rb") as f:
            loaded = pickle.load(f)

        if isinstance(loaded, dict) and "featurization" in loaded:
            # Written by scripts/train-surrogate.py, which stores the estimator
            # under "model" together with the featurization that produced it.
            # model_key is for a third-party pickle whose layout we do not own.
            self.model = loaded["model"]
            spec = loaded["featurization"]
            self.radius = spec.get("radius", self.radius)
            self.n_bits = spec.get("n_bits", self.n_bits)
            self.use_counts = spec.get("use_counts", self.use_counts)
            self.use_features = spec.get("use_features", self.use_features)
            self._descriptors = spec.get("descriptors") or None
            self._use_fingerprint = bool(spec.get("use_fingerprint", True))
            self._categorical_vocab = spec.get("categorical_vocab") or None
            self._categorical_values = spec.get("categorical_defaults") or None
            # The width the trainer actually fitted. It has always been
            # recorded here and was the one key never read, so the last way the
            # two featurizations could drift -- this module's `_featurize` and
            # `scripts/train-surrogate.py`'s `featurize` are separate
            # implementations by design, since one builds the categorical
            # vocabulary from data and the other consumes it -- showed up as
            # uniformly poor predictions rather than as an error. A same-width
            # column reordering still would; this catches every other case.
            self._n_features = spec.get("n_features")
            # The assay context at scoring time.
            #
            # One pooled ensemble per endpoint serves every target, and what
            # selects the target is the POI one-hot in the input. So the
            # experiment has to be able to say which target it is optimizing;
            # `assay_context` is that, and it overrides the training-mode
            # defaults the fit recorded.
            #
            # A pooled fit whose target is not named is refused rather than
            # defaulted. Filling the POI from the training mode would score
            # every molecule of every campaign against whichever target
            # happened to be most common -- `ar`, in the pooled PROTAC fit, on
            # an 18-target vocabulary -- and every number would arrive in the
            # right units with nothing raising.
            vocab = self._categorical_vocab or {}
            values = dict(self._categorical_values or {})
            for column, value in (assay_context or {}).items():
                if column not in vocab:
                    raise ValueError(
                        f"Oracle '{name}' sets assay_context '{column}', which "
                        f"the fit at '{path}' does not encode. It encodes: "
                        f"{', '.join(sorted(vocab)) or 'nothing'}."
                    )
                known = [str(v) for v in vocab[column]]
                if str(value) not in known:
                    raise ValueError(
                        f"Oracle '{name}' sets assay_context {column}="
                        f"{value!r}, which the fit at '{path}' never saw, so "
                        "its indicator would be all zeros and the prediction "
                        f"would be for no {column} at all. Values it knows: "
                        f"{', '.join(sorted(known))}."
                    )
                values[column] = str(value)
            if len(vocab.get("poi", ())) > 1 and "poi" not in (assay_context or {}):
                raise ValueError(
                    f"The pickle at '{path}' is a pooled fit: its 'poi' "
                    f"one-hot has {len(vocab['poi'])} targets "
                    f"({', '.join(sorted(vocab['poi']))}), so the oracle "
                    "block must say which one this campaign optimizes:\n"
                    "    assay_context: {poi: smarca2}\n"
                    "Without it every molecule would be scored against "
                    f"'{values.get('poi')}', the modal training target, "
                    "whatever target the campaign is actually optimizing."
                )
            self._categorical_values = values or None
            self._assay_context = dict(assay_context or {})
            # The cross-validation fold models, when the fit was run with
            # --cv grouped. These are the reward-hacking detector: models
            # fitted on different data disagree where the data runs out, which
            # is the signal CLAUDE.md specifies. The spread across one
            # forest's trees is not that signal -- every tree saw the same
            # rows, so its spread measures the bootstrap of a fixed dataset
            # and is roughly flat wherever the model is confident for the
            # wrong reason.
            self._fold_models = list(loaded.get("models") or [])
            self._cv = loaded.get("cv")
            for position, fold in enumerate(self._fold_models):
                if not hasattr(fold, "predict"):
                    raise ValueError(
                        f"Pickle at '{path}' holds a 'models' entry whose "
                        f"element {position} is a {type(fold).__name__} with "
                        "no predict method. 'models' must be the fitted "
                        "cross-validation fold estimators, written by "
                        "scripts/train-surrogate.py --cv grouped."
                    )
        elif isinstance(loaded, dict):
            if model_key not in loaded:
                raise KeyError(
                    f"Pickle at '{path}' is a dict without key '{model_key}'; "
                    f"it contains {sorted(loaded)}. Set 'model_key' to the "
                    "entry holding the estimator."
                )
            self.model = loaded[model_key]
        else:
            self.model = loaded

        if assay_context and not getattr(self, "_categorical_vocab", None):
            raise ValueError(
                f"Oracle '{name}' sets assay_context {sorted(assay_context)}, "
                f"but the pickle at '{path}' records no categorical "
                "vocabulary, so there is no indicator block to set and the "
                "context would be silently ignored."
            )

        if output not in ("proba", "predict", "decision"):
            raise ValueError(
                f"Unknown output '{output}' for oracle '{name}'. "
                "Choose from: proba, predict, decision."
            )

        # `predict` and `decision` report an unbounded native quantity, and the
        # default identity transform clamps it to [0, 1]. For a regressor whose
        # labels sit above 1.0 -- pDC50 spans 5.94 to 10.05 on the SMARCA2 set
        # -- every prediction clamps to exactly 1.0, the augmented likelihood
        # adds a constant, and the BAR loss expresses no preference between
        # molecules: the campaign optimizes nothing and reports
        # quality_filtered_top10_mean as 1.0 and success_rate as 0.0. That is
        # indistinguishable from a healthy run in the metrics, so it is refused
        # here rather than discovered afterward.
        if output in ("predict", "decision") and not transform:
            raise ValueError(
                f"Oracle '{name}' sets output: {output}, which reports the "
                "model's own unbounded value, and declares no transform.\n"
                "The identity transform clamps to [0, 1], so a regression "
                "target on any other scale collapses to a constant score and "
                "the reward carries no gradient.\n"
                "Declare a transform in the oracle block, e.g.\n"
                "  transform: {type: clipped_linear, low: 5.0, high: 10.0}\n"
                "with low and high on this model's own output scale. The "
                "bounds are a modeling decision and belong in the write-up."
            )

    def _raw_predict(self, features: np.ndarray) -> np.ndarray:
        if self.output == "proba":
            return np.asarray(self.model.predict_proba(features))[:, 1]
        if self.output == "decision":
            return np.asarray(self.model.decision_function(features)).ravel()
        return np.asarray(self.model.predict(features)).ravel()

    def _check_width(self, features) -> None:
        """
        The feature matrix is as wide as the one the model was fitted on.

        `n_features` is recorded by the trainer and was the one key this class
        never read. Checked here rather than left to sklearn so the message
        names both widths and the pickle.
        """
        expected = getattr(self, "_n_features", None)
        if expected is None or len(features) == 0:
            return
        if features.shape[1] != int(expected):
            raise ValueError(
                f"{self.model_path} was fitted on {int(expected)} features and "
                f"this scoring run built {features.shape[1]}.\n"
                "The pickle's `featurization` block is what both sides read, "
                "so a mismatch means the stored spec does not describe the "
                "stored model: refit the surrogate rather than scoring with it."
            )

    def predict(self, smiles: Sequence[Optional[str]]) -> List[float]:
        values = [self.invalid_value] * len(smiles)
        features, valid_idx = _featurize(
            smiles,
            self.radius,
            self.n_bits,
            self.use_counts,
            descriptors=getattr(self, "_descriptors", None),
            categorical_vocab=getattr(self, "_categorical_vocab", None),
            categorical_values=getattr(self, "_categorical_values", None),
            use_fingerprint=getattr(self, "_use_fingerprint", True),
            use_features=self.use_features,
        )
        if len(valid_idx) == 0:
            return values
        self._check_width(features)
        predictions = self._raw_predict(features)
        for position, prediction in zip(valid_idx, predictions):
            values[position] = float(prediction)
        return values

    @property
    def _sub_estimators(self) -> list:
        """
        The models whose disagreement is reported, and an empty list if none.

        Cross-validation fold models first, when the pickle has them. They were
        fitted on different subsets of the data, so where they disagree the
        prediction depends on which rows the model happened to see -- which is
        what it means for a molecule to be outside the data, and what RL
        exploits. The trees of one forest are the fallback: they all saw the
        same rows, so their spread is the bootstrap variance of a fixed fit and
        can be small exactly where the model is confidently extrapolating.
        `uncertainty_source` records which of the two was used, because the two
        numbers are not comparable and a reader must not average them.
        """
        folds = list(getattr(self, "_fold_models", []) or [])
        if folds:
            return folds
        return list(getattr(self.model, "estimators_", []) or [])

    @property
    def uncertainty_source(self) -> str:
        """Which ensemble the per-molecule spread came from."""
        if list(getattr(self, "_fold_models", []) or []):
            return "cv_fold_models"
        if list(getattr(self.model, "estimators_", []) or []):
            return "forest_trees"
        return "none"

    @property
    def supports_uncertainty(self) -> bool:
        """
        True only for an ensemble estimator.

        The base class infers support from whether the method is overridden,
        which is too coarse here: this class always overrides it but can only
        deliver a spread when the wrapped model has component estimators.
        Advertising support it cannot honor would make the caller take the
        uncertainty path and hit NotImplementedError mid-run.
        """
        return bool(self._sub_estimators)

    def predict_with_uncertainty(
        self, smiles: Sequence[Optional[str]]
    ) -> Tuple[List[float], List[float]]:
        """
        Native values plus the standard deviation across ensemble members.

        Unparseable molecules receive zero uncertainty alongside
        ``invalid_value``: their score is already the worst available, and
        inflating its uncertainty would let reward modulation partially undo
        the penalty.
        """
        members = self._sub_estimators
        if not members:
            raise NotImplementedError(
                f"Oracle '{self.name}' wraps a non-ensemble estimator "
                f"({type(self.model).__name__}) and cannot report uncertainty."
            )

        values = [self.invalid_value] * len(smiles)
        uncertainties = [0.0] * len(smiles)
        # The same feature block `predict` builds. This call used to pass only
        # the fingerprint settings, so on any pickle this repository's trainer
        # writes it offered 2048 columns to a model fitted on 2048 + 9
        # descriptors + the assay indicators, and raised an sklearn
        # feature-count error the moment uncertainty modulation was switched
        # on. The two paths must featurize identically or the uncertainty is
        # not the uncertainty of the score.
        features, valid_idx = _featurize(
            smiles,
            self.radius,
            self.n_bits,
            self.use_counts,
            descriptors=getattr(self, "_descriptors", None),
            categorical_vocab=getattr(self, "_categorical_vocab", None),
            categorical_values=getattr(self, "_categorical_values", None),
            use_fingerprint=getattr(self, "_use_fingerprint", True),
            use_features=self.use_features,
        )
        if len(valid_idx) == 0:
            return values, uncertainties
        self._check_width(features)

        per_member = []
        for member in members:
            if self.output == "proba" and hasattr(member, "predict_proba"):
                per_member.append(np.asarray(member.predict_proba(features))[:, 1])
            else:
                per_member.append(np.asarray(member.predict(features)).ravel())
        stds = np.vstack(per_member).std(axis=0)

        # The VALUE is the wrapped model's own prediction, not the mean over
        # members. For the trees of one forest the two are the same number, so
        # this used to be harmless; for cross-validation fold models they are
        # not, and averaging them would mean that switching uncertainty
        # modulation on silently changed the reward the policy optimizes. The
        # spread is what the folds are for; the score stays whatever the
        # shipped `model` predicts.
        predictions = self._raw_predict(features)
        for position, prediction, std in zip(valid_idx, predictions, stds):
            values[position] = float(prediction)
            uncertainties[position] = float(std)
        return values, uncertainties


class PythonOracle(BaseOracle):
    """
    Wraps any importable callable ``f(list[str]) -> list[float]``.

    The escape hatch for scoring logic that does not fit a pickled estimator:
    a PyTorch model, an in-house web service, a free-energy calculation.  The
    callable is named as ``"package.module:function"`` and imported at
    construction time, so a bad path fails when the job starts rather than
    after the first batch has been generated.

    The callable is responsible for handling ``None`` and unparseable SMILES;
    it must return exactly one float per input, in order.  That contract is
    checked on every call, because a length mismatch would otherwise
    misalign scores with molecules and corrupt the reward silently.
    """

    def __init__(
        self,
        name: str,
        target: str,
        transform: Optional[dict] = None,
        direction: str = "maximize",
        kwargs: Optional[dict] = None,
    ) -> None:
        super().__init__(name=name, transform=transform, direction=direction)
        self.target = target
        self.kwargs = kwargs or {}
        self.fn: Callable = self._import_target(target)

    @staticmethod
    def _import_target(target: str) -> Callable:
        if ":" not in target:
            raise ValueError(
                f"Oracle target '{target}' must be 'module.path:callable_name'."
            )
        module_name, attr = target.split(":", 1)
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise ImportError(
                f"Could not import module '{module_name}' for oracle target "
                f"'{target}'. Ensure it is on PYTHONPATH."
            ) from exc
        try:
            fn = getattr(module, attr)
        except AttributeError as exc:
            raise AttributeError(
                f"Module '{module_name}' has no attribute '{attr}'."
            ) from exc
        if not callable(fn):
            raise TypeError(f"Oracle target '{target}' is not callable.")
        return fn

    def predict(self, smiles: Sequence[Optional[str]]) -> List[float]:
        values = self.fn(list(smiles), **self.kwargs)
        if len(values) != len(smiles):
            raise ValueError(
                f"Oracle '{self.name}' returned {len(values)} values for "
                f"{len(smiles)} molecules; it must return exactly one value "
                "per input, in order."
            )
        return [float(v) for v in values]
