"""
Metric sanity over fixtures with hand-known answers.

Justification for a fifth test file: the other four exercise `src/graphinvent/`
and none of them imports `src/metrics/`, which is where every reported number
now comes from. Each assertion here guards a defect that shipped undetected and
whose failure mode is a plausible wrong number rather than a crash:

  - novelty was pinned at 1.0 by an isomeric-canonicalization mismatch, which
    would have made every generative result look better than it was
  - the funnel denominators could disagree, letting validity exceed 1.0
  - fcd was computed on a few hundred molecules, which is a different quantity
    from the published one rather than a noisy version of it, and on one
    molecule it hung the suite at 100% CPU with no error
  - fcd compared a flattened generated set against a raw stereo-bearing
    reference
  - the budget curve integrated one component of a multi-component objective
  - three implementations of the core metrics disagreed on success_rate
  - condition_success_rate is a step function of condition_tolerance, so it
    reported the same number for models whose error differed eightfold
  - top100_scaffold_count counted an acyclic molecule's empty scaffold as a
    scaffold, and is blind by construction to a collapsing warhead
  - the categorical baselines are what make the conditional claim falsifiable,
    and a baseline built from the wrong set still emits every key with a
    plausible number
  - a figure drawn without the group style still draws, in default matplotlib
    blue, and nothing raises
  - the splitter cache stores a failure as its reason, which made the cached
    and uncached return paths disagree on the shape they hand back
  - a `_filtered` metric computed over the unfiltered set is present, plausible
    and agrees with its twin, which reads as a model needing no triage rather
    than as a filter that never ran
  - conditioning.properties was never checked against the file's columns, so a
    config listing the same properties in the other order trained on one
    property and reported it as another, with a byte-identical HDF5
  - every molecule counted valid was an open shell: RDKit sanitizes a radical
    without complaint, so 253 of 253 generated molecules with unpaired
    electrons were counted in validity and in every metric downstream of it
  - the triage stack was selected on a boolean with no third value, so a
    battery experiment ran the drug-like stack in silence: MCF/PAINS alerts
    reject DMF, DEF, the formates and the acyclic acetals the solvent campaign
    searches for, and the campaign's own gates never ran
  - the bifunctional warhead gate read a dictionary built over the component
    subsample while triage ran over the full sample, so about 8,000 of 10,000
    molecules failed the stage for want of an entry and every `_filtered` rate
    was understated roughly fivefold, with `split_success_rate` healthy beside
    it so the miss read as a chemistry failure
"""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "src" / "graphinvent")]

from metrics import _components  # noqa: E402
from metrics._budget import compute_set_level_metrics, top100  # noqa: E402
from metrics._conditions import (  # noqa: E402
    compute_continuous_condition_metrics,
    condition_mae,
)
from metrics._core import canonical_smiles, compute_core_metrics  # noqa: E402
from metrics._unconditional import (  # noqa: E402
    FCD_MIN_MOLECULES,
    _compute_fcd,
)

# Two of these carry stereocenters. Flattening them collapses each onto its
# own flat form, which is what makes the novelty asymmetry measurable.
TRAINING = [
    "C[C@H](N)C(=O)O",
    "C[C@@H](N)C(=O)O",
    "CCO",
    "c1ccccc1",
]
# The three flat forms of the training set, plus one molecule that is genuinely
# absent from it.
GENERATED_FLAT = ["CC(N)C(=O)O", "CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O"]


class TestNoveltyUnderBothChiralitySettings:
    """The bug: novelty read 1.0 whichever setting was used."""

    def test_flat_comparison_sees_the_copies(self):
        # With isomeric=False both sides are flat, so three of the four
        # generated molecules are training molecules and only aspirin is novel.
        core = compute_core_metrics(
            GENERATED_FLAT, n_sampled=4, training_smiles=TRAINING, isomeric=False
        )
        assert core["n_unique_valid"] == 4
        assert core["n_unique_valid_novel"] == 1, (
            "flattened, three of these four ARE training molecules; a novelty "
            "above 1/4 means the training side was not canonicalized the same way"
        )
        assert core["novelty"] == pytest.approx(0.25)

    def test_isomeric_comparison_counts_the_flattened_copies_as_novel(self):
        # With isomeric=True the flat alanine cannot equal either stereoisomer,
        # so it counts as novel: two of four, not one.
        core = compute_core_metrics(
            GENERATED_FLAT, n_sampled=4, training_smiles=TRAINING, isomeric=True
        )
        assert core["n_unique_valid_novel"] == 2
        assert core["novelty"] == pytest.approx(0.5)

    def test_the_two_settings_must_disagree(self):
        flat = compute_core_metrics(
            GENERATED_FLAT, n_sampled=4, training_smiles=TRAINING, isomeric=False
        )
        iso = compute_core_metrics(
            GENERATED_FLAT, n_sampled=4, training_smiles=TRAINING, isomeric=True
        )
        assert flat["novelty"] != iso["novelty"], (
            "identical novelty under both settings is the signature of the "
            "original bug: one side was canonicalized and the other was not"
        )

    def test_canonicalization_is_aligned_with_its_input(self):
        out = canonical_smiles(["CCO", "not_a_molecule", "c1ccccc1"])
        assert len(out) == 3
        assert out[1] is None, "entries RDKit rejects must stay in position"


class TestFunnelDenominators:
    """The bug: validity could exceed 1.0 when batches over-produced."""

    def test_the_funnel_composes(self):
        core = compute_core_metrics(
            GENERATED_FLAT + ["garbage", None],
            n_sampled=6,
            training_smiles=TRAINING,
            isomeric=False,
        )
        assert core["validity"] == pytest.approx(core["n_valid"] / core["n_sampled"])
        assert core["uniqueness"] == pytest.approx(
            core["n_unique_valid"] / core["n_valid"]
        )
        assert core["novelty"] == pytest.approx(
            core["n_unique_valid_novel"] / core["n_unique_valid"]
        )
        assert core["vun"] == pytest.approx(
            core["n_unique_valid_novel"] / core["n_sampled"]
        )
        # The composite is the product of the three stages, which is the
        # property that makes the funnel a funnel.
        assert core["vun"] == pytest.approx(
            core["validity"] * core["uniqueness"] * core["novelty"]
        )

    def test_no_rate_exceeds_one(self):
        core = compute_core_metrics(
            GENERATED_FLAT, n_sampled=4, training_smiles=TRAINING, isomeric=False
        )
        for key in ("validity", "uniqueness", "novelty", "vun"):
            assert 0.0 <= core[key] <= 1.0, f"{key} = {core[key]} is not a rate"


class TestFcdSampleFloor:
    """
    The bug: one molecule produced a NaN covariance and `scipy.linalg.sqrtm`
    never returned, hanging the suite at 100% CPU with no error. The timeout is
    the point of this test: without it a regression hangs rather than fails.
    """

    @pytest.mark.timeout(60)
    def test_one_molecule_returns_rather_than_hanging(self):
        result = _compute_fcd(["CCO"], ["CCO", "c1ccccc1"])
        assert result["value"] is None
        assert "insufficient_sample" in result["reason"]
        assert result["n_generated"] == 1

    @pytest.mark.timeout(60)
    def test_below_the_floor_is_not_computed(self):
        # Comfortably more than two molecules and far fewer than the floor: the
        # old two-molecule floor would have computed a number here.
        gen = [f"C{'C' * i}O" for i in range(1, 40)]
        result = _compute_fcd(gen, gen)
        assert result["value"] is None, (
            f"fcd must not be computed from {len(gen)} molecules; a 512-"
            "dimensional covariance from that sample is singular"
        )
        assert "insufficient_sample" in result["reason"]
        assert result["n_generated"] < FCD_MIN_MOLECULES

    def test_the_floor_is_a_statistical_one(self):
        assert FCD_MIN_MOLECULES >= 512, (
            "ChemNet activations are 512-dimensional, so a floor below 512 "
            "admits a singular covariance"
        )

    @pytest.mark.timeout(60)
    def test_counts_are_reported_whatever_happens(self):
        result = _compute_fcd(["CCO"], ["CCO"])
        assert "n_generated" in result and "n_reference" in result


class TestExactlyOneImplementation:
    """The bug: three implementations of the core metrics, two of them live."""

    def test_the_duplicate_module_is_gone(self):
        assert not (REPO_ROOT / "src" / "graphinvent" / "_metrics.py").exists(), (
            "src/graphinvent/_metrics.py is a second implementation of the core "
            "metrics and CLAUDE.md requires exactly one"
        )

    def test_the_dead_layer_is_not_exported(self):
        import metrics

        for dead in (
            "evaluate_unconditional",
            "evaluate_conditional",
            "evaluate_goal_directed",
        ):
            assert dead not in metrics.__all__
            assert not hasattr(metrics, dead)

    def test_success_rate_uses_at_least(self):
        # The two implementations disagreed: one used a strict `>`. The config
        # key reads as "a molecule is a success at or above this score", so a
        # molecule exactly on the threshold must count.
        from metrics._budget import compute_set_level_metrics

        result = compute_set_level_metrics([("CCO", 0.5)], success_threshold=0.5)
        assert result["success_rate"] == pytest.approx(
            1.0
        ), "a score exactly at the threshold must count as a success"


class TestTruncationInvariant:
    """
    The bug: batches over-produce, so more molecules were measured than were
    asked for and validity exceeded 1.0. Latent at low validity, which is why
    a smoke test on a briefly-trained model cannot catch it: the check has to
    be the invariant itself.
    """

    def test_more_valid_than_sampled_is_refused(self):
        with pytest.raises(ValueError, match="not truncated to n_samples"):
            compute_core_metrics(
                ["CCO", "c1ccccc1", "CCC"],
                n_sampled=2,
                training_smiles=TRAINING,
                isomeric=False,
            )

    def test_exactly_n_sampled_is_fine(self):
        core = compute_core_metrics(
            ["CCO", "c1ccccc1"], n_sampled=2, training_smiles=TRAINING, isomeric=False
        )
        assert core["validity"] == pytest.approx(1.0)


class TestConditionMeanAbsoluteError:
    """
    The bug: `condition_success_rate` is a step function of the tolerance, so a
    model that halves its error moves it not at all until it crosses the
    threshold. `condition_mae_<property>` is the tolerance-free companion.
    """

    TRAINING_VALUES = list(range(100))

    def test_identical_rates_different_errors(self):
        tight = compute_continuous_condition_metrics(
            "logp", [10.0] * 4, [10.0, 10.1, 9.9, 10.0], 0.5, self.TRAINING_VALUES
        )
        loose = compute_continuous_condition_metrics(
            "logp", [10.0] * 4, [10.4, 10.4, 9.6, 9.6], 0.5, self.TRAINING_VALUES
        )
        assert (
            tight["condition_success_rate_logp"]
            == loose["condition_success_rate_logp"]
            == 1.0
        ), "both samples are inside the tolerance, so the rate cannot separate them"
        assert tight["condition_mae_logp"] == pytest.approx(0.05)
        assert loose["condition_mae_logp"] == pytest.approx(0.4)

    def test_denominator_matches_the_success_rate(self):
        # Molecules without both a request and a finite achieved value are
        # excluded, not counted as a zero error.
        assert condition_mae([1.0, None, 3.0], [1.0, 2.0, float("nan")]) == 0.0
        assert condition_mae([], []) is None


class TestTop100ScaffoldCount:
    """
    Two bugs. RDKit returns an empty SMILES for a molecule with no ring system,
    which was counted as a scaffold; and a PROTAC's whole-molecule scaffold is
    nearly unique per compound, so the count cannot detect warhead collapse.
    """

    def test_acyclic_molecule_is_not_a_scaffold(self):
        scored = [("c1ccccc1", 0.9), ("CCCCCC", 0.8)]
        metrics = compute_set_level_metrics(scored, success_threshold=0.5)
        assert metrics["top100_scaffold_count"] == 1, (
            "hexane has no ring system and so no Bemis-Murcko scaffold; "
            "counting its empty scaffold makes the tally one too high"
        )

    def test_warhead_count_sees_a_collapse_the_whole_molecule_count_misses(
        self, monkeypatch
    ):
        # Three molecules sharing one warhead and differing elsewhere. The
        # decomposition is stubbed because the real one runs in another
        # interpreter at seconds per molecule; what is under test here is that
        # the count is taken over the target-binding component.
        warhead = "[*:1]c1ccc(-c2scnc2C)cc1"
        fragments = [
            {"poi": warhead, "linker": f"[*:1]CCC{'C' * i}[*:2]", "e3": "[*:2]NC=O"}
            for i in range(3)
        ]
        monkeypatch.setattr(_components, "decompose", lambda smiles: fragments)
        out = _components.compute_top100_warhead_scaffolds(["x", "y", "z"])
        assert out["top100_n_split"] == 3
        assert out["top100_split_success_rate"] == 1.0
        assert out["top100_warhead_scaffold_count"] == 1, (
            "all three carry the same warhead, which is the collapse the "
            "whole-molecule count cannot see"
        )

    def test_both_counts_use_the_same_hundred_molecules(self):
        # 150 molecules, so the two metrics must agree on which 100 they are.
        scored = [(f"c1ccccc1{'C' * (i % 7)}", 1.0 - i * 0.001) for i in range(150)]
        assert [smi for smi, _ in top100(scored)] == [smi for smi, _ in scored[:100]]


class TestCompositeBudgetCurve:
    """
    The bug: the oracle call curve logged one component of a multi-component
    objective, so every at-budget statistic and `auc_top10` described a
    quantity the policy was not trained on. Prompt E asked for this assertion
    explicitly and the file's own justification claimed it; it did not exist.

    The two components here rank molecules in opposite directions, so the
    composite is distinguishable from either one. The check is that the value
    reaching the log is the fully multiplied score and not a contribution.
    """

    @staticmethod
    def _scorer(score_type="continuous"):
        import torch
        from ScoringFunction import ScoringFunction

        sf = object.__new__(ScoringFunction)
        sf.score_components = ["big", "small"]
        sf.score_type = score_type
        sf.score_thresholds = [0.0, 0.0]
        sf.device = "cpu"
        sf.n_graphs = 0
        sf.n_molecules_scored = 0
        # The log's x value is `oracle_calls`, the counter the optimization
        # loop enforces its budget against, so the scorer needs the oracle
        # registry `__init__` would have built. Empty here: these cases are
        # about the composite reaching the log, and with no oracle the budget
        # falls back to the unique metered molecule count.
        sf._oracles = {}
        sf._component_uncertainty = {}
        sf._composite_log = []
        sf._composite_seen = set()
        # Set by `__init__`, which `object.__new__` skips. False means "this is
        # optimization spend", which is what this test is about; `unmetered()`
        # flips it so a reporting sample stays out of the trajectory log.
        sf._unmetered = False
        sf._modulation = type("M", (), {"modulates_score": lambda self: False})()

        # Rising and falling in the same quantity: their product peaks in the
        # middle, where neither component does.
        rising = torch.tensor([0.2, 0.5, 0.8])
        falling = torch.tensor([0.8, 0.5, 0.2])
        sf.get_contributions_to_score = lambda graphs: [rising, falling]
        sf._graphs_to_smiles = lambda graphs: ["CCO", "CCC", "CCN"]
        return sf, rising, falling

    def test_the_log_records_the_composite_not_a_component(self):
        import torch

        sf, rising, falling = self._scorer()
        ones = torch.ones(3)
        final, components = sf.compute_score_with_components(
            graphs=[None] * 3, termination=ones, validity=ones, uniqueness=ones
        )
        expected = (rising * falling).tolist()
        logged = [score for _, score in sf.optimization_log]

        assert logged == pytest.approx(expected), (
            "the oracle call curve must carry the composite the policy was "
            f"trained on; got {logged} against a composite of {expected}"
        )
        assert logged != pytest.approx(rising.tolist())
        assert logged != pytest.approx(falling.tolist())
        assert final.tolist() == pytest.approx(expected)
        assert set(components) == {"big", "small"}

    def test_the_budget_statistics_follow_that_log(self):
        from metrics._budget import compute_at_budget_metrics

        sf, rising, falling = self._scorer()
        import torch

        ones = torch.ones(3)
        sf.compute_score_with_components(
            graphs=[None] * 3, termination=ones, validity=ones, uniqueness=ones
        )
        log = sf.optimization_log
        at_budget = compute_at_budget_metrics(log)
        # The middle molecule wins on the composite, and it wins on neither
        # component, so a curve following a component would report a different
        # best.
        assert at_budget["best_at_1k"] == pytest.approx(0.25)
        assert at_budget["best_at_1k"] != pytest.approx(max(rising.tolist()))
        assert at_budget["best_at_1k"] != pytest.approx(max(falling.tolist()))

    def test_the_masks_are_applied_before_the_score_is_logged(self):
        import torch

        sf, rising, falling = self._scorer()
        # The middle molecule is a duplicate and the last one is invalid, so
        # both must reach the log as zero. Recording before the masks logs the
        # unmasked product instead, which inflates every at-budget statistic.
        uniqueness = torch.tensor([1.0, 0.0, 1.0])
        validity = torch.tensor([1.0, 1.0, 0.0])
        sf.compute_score_with_components(
            graphs=[None] * 3,
            termination=torch.ones(3),
            validity=validity,
            uniqueness=uniqueness,
        )
        logged = [score for _, score in sf.optimization_log]
        assert logged == pytest.approx([0.16, 0.0, 0.0]), (
            "a duplicate, invalid or improperly terminated molecule scores "
            "zero by design, so the log cannot carry its unmasked product"
        )

    def test_duplicate_molecules_are_not_counted_twice(self):
        import torch

        sf, _, _ = self._scorer()
        sf._graphs_to_smiles = lambda graphs: ["CCO", "CCO", "CCN"]
        ones = torch.ones(3)
        sf.compute_score_with_components(
            graphs=[None] * 3, termination=ones, validity=ones, uniqueness=ones
        )
        # An oracle call is one unique molecule, so the curve advances twice.
        assert [calls for calls, _ in sf.optimization_log] == [1, 2]


class TestConditioningDeclarationMatchesTheFile:
    """
    The bug: the condition vector is built positionally from the file's property
    columns, while generation labels each slot from `conditioning.properties`.
    Nothing connected the two, so a transposed declaration silently conditioned
    on one property and reported it as another. Both orderings produced an
    identical HDF5, which is why no run could have revealed it.
    """

    FILE = Path("data/datasets/dev_zinc_props/dev_zinc_props.smi")

    def _check(self, declared, dim, columns=("logp", "mol_weight")):
        from DataProcessor import _check_conditioning

        return _check_conditioning(list(columns), declared, dim, self.FILE)

    def test_matching_declaration_is_accepted(self):
        assert self._check(["logp", "mol_weight"], 2) is None

    def test_transposed_declaration_is_refused(self):
        with pytest.raises(ValueError, match="agree in order"):
            self._check(["mol_weight", "logp"], 2)

    def test_unknown_property_name_is_refused(self):
        with pytest.raises(ValueError, match="does not match"):
            self._check(["not_a_property", "also_not"], 2)

    def test_property_columns_with_conditioning_unset_is_refused(self):
        # L13: these columns used to be dropped in silence, leaving
        # condition_dim: 0 in preprocessing.yaml as the only evidence.
        with pytest.raises(ValueError, match="would be dropped"):
            self._check([], 0)

    def test_declaration_missing_while_conditioning_is_on(self):
        with pytest.raises(ValueError, match="nothing names the slots"):
            self._check([], 2)

    def test_width_mismatch_is_refused(self):
        with pytest.raises(ValueError, match="property columns"):
            self._check(["logp"], 1)

    def test_a_plain_smiles_file_is_unaffected(self):
        assert self._check([], 0, columns=()) is None


class TestOpenShellIsNotAMolecule:
    """
    The bug: an atom whose bonds and predicted hydrogens fall short of its
    valence becomes a radical center, and `SanitizeMol` accepts it. Measured on
    the first toy runs, 253 of 253 molecules counted valid carried unpaired
    electrons, methylidyne among them, and validity, uniqueness, novelty,
    diversity and every synthesizability number was computed over them.

    The training corpora are entirely closed-shell, so nothing upstream could
    have revealed this.
    """

    RADICALS = ["[CH]", "[N][N]", "[C]C([C])C", "[CH2][N][CH][N]"]
    CLOSED = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O"]

    def test_rdkit_sanitizes_a_radical_without_complaint(self):
        # The premise: this is why a validity check has to test for it.
        from rdkit import Chem

        for smiles in self.RADICALS:
            mol = Chem.MolFromSmiles(smiles)
            assert mol is not None, f"{smiles} should parse"
            assert any(a.GetNumRadicalElectrons() for a in mol.GetAtoms())

    def test_no_training_molecule_is_an_open_shell(self):
        # If a corpus did contain radicals the gate would silently shrink the
        # training set, so this is the other half of the invariant.
        from rdkit import Chem

        train = (
            REPO_ROOT
            / "data"
            / "datasets"
            / "dev_zinc"
            / "split_scaffold"
            / "train.smi"
        )
        if not train.exists():
            pytest.skip("the dev_zinc scaffold split is not present")
        n = 0
        for line in train.read_text().splitlines():
            token = line.split("\t")[0].split()[0] if line.strip() else ""
            if not token or token.upper() == "SMILES":
                continue
            mol = Chem.MolFromSmiles(token)
            if mol is None:
                continue
            n += 1
            assert not any(
                a.GetNumRadicalElectrons() for a in mol.GetAtoms()
            ), f"{token} in the training split is an open shell"
        assert n > 0


class TestCategoricalBaselinesAreNotTheSample:
    """
    The two categorical baselines must be computed over what their names say.

    The failure this catches is silent: if the lookup baseline were built from
    the generated sample rather than from the training molecules carrying the
    label, every key would still be present and every number still plausible,
    and the comparison that makes the conditional claim falsifiable would be a
    comparison of the sample against itself. The signature is arithmetic rather
    than approximate, which is what makes it a usable assertion: the lookup set
    *is* training chemistry, so it scores class_match_median 1.0 at novelty 0.0
    by construction, and nothing else does.
    """

    PANEL = ["a", "b"]
    TRAINING = {
        "a": [
            "CC(=O)Nc1ccc(C(=O)Nc2ccccc2)cc1",
            "CC(=O)Nc1ccc(C(=O)Nc2ccc(C)cc2)cc1",
        ],
        "b": ["c1ccc2[nH]ccc2c1", "Cc1ccc2[nH]ccc2c1"],
    }

    def _block(self, smiles, labels):
        from metrics._conditions import categorical_block

        training = [s for pool in self.TRAINING.values() for s in pool]
        metrics, _, per_class = categorical_block(
            smiles,
            labels,
            self.PANEL,
            self.TRAINING,
            [(self.TRAINING["a"][0], "a"), (self.TRAINING["b"][0], "b")],
            threshold=0.4,
            training_smiles=training,
            isomeric=False,
        )
        return metrics, per_class

    def test_the_lookup_baseline_matches_perfectly_and_is_never_novel(self):
        smiles = self.TRAINING["a"] + self.TRAINING["b"]
        labels = ["a", "a", "b", "b"]
        metrics, _ = self._block(smiles, labels)
        assert metrics["class_match_median"] == 1.0
        assert metrics["novelty"] == 0.0

    def test_a_one_class_job_does_not_report_a_panel_macro_average(self):
        """
        Every categorical key is defined as the macro-average over the panel,
        and `_macro` averages over whatever produced a number -- so a job that
        pinned one class emitted that class's value under the panel's bare
        name. All nine per-class jobs in the two conditional experiments did
        exactly that, and nothing in metrics.json distinguished it from a real
        panel average. The per-class keys stay, because they are correct.
        """
        from metrics._conditions import categorical_block

        training = [s for pool in self.TRAINING.values() for s in pool]
        metrics, unavailable, _ = categorical_block(
            self.TRAINING["a"],
            ["a", "a"],
            self.PANEL,
            self.TRAINING,
            [(self.TRAINING["a"][0], "a"), (self.TRAINING["b"][0], "b")],
            threshold=0.4,
            training_smiles=training,
            isomeric=False,
        )
        for key in ("class_match_median", "class_selectivity_margin", "novelty"):
            assert metrics[key] is None, key
            assert "macro-average" in unavailable[key], key
            # Class a was sampled, so its own value is reported.
            assert metrics[f"{key}_a"] is not None, key

    def test_the_conditional_warhead_keys_discriminate_at_the_component_level(self):
        """
        CLAUDE.md defines `warhead_*` as the core and conditional metrics
        recomputed over the target-binding component, because a whole-molecule
        statistic for a PROTAC is dominated by the linker. Only the core half
        existed, so `class_selectivity_margin` for a degrader panel was a
        whole-molecule number dominated by shared E3 ligands and PEG linkers --
        which is why a real degrader clears the 0.4 threshold against a foreign
        class about 29% of the time. These three keys are the half that can
        tell a model that learned a class's warhead chemistry from one that
        learned the shape of a degrader.
        """
        from metrics._components import compute_class_warhead_metrics

        training = {
            "ar": [
                "CC(=O)Nc1ccc(C#N)c(C(F)(F)F)c1",
                "CC(C)(O)C(=O)Nc1ccc(C#N)cc1",
            ],
            "btk": [
                "Nc1ncnc2c1c(-c1ccccc1)nn2C1CCCCC1",
                "Nc1ncnc2c1c(-c1ccc(F)cc1)nn2C1CCCC1",
            ],
        }

        def records(warheads):
            return [
                {
                    "split_status": "ok",
                    "status": "ok",
                    "warhead": w,
                    "molecule": w,
                }
                for w in warheads
            ]

        def margin(warhead, requested):
            row, _ = compute_class_warhead_metrics(
                records([warhead]),
                training[requested],
                n_unique_valid=1,
                training_warheads_by_label=training,
                class_match_threshold=0.4,
                requested_class=requested,
            )
            return row

        # An AR-like warhead asked for as AR: positive margin.
        on_class = margin("CC(=O)Nc1ccc(C#N)c(Cl)c1", "ar")
        assert on_class["warhead_class_selectivity_margin"] > 0.4
        assert on_class["warhead_class_match_median"] > 0.4
        assert on_class["warhead_class_match_rate"] == 1.0

        # A BTK warhead asked for as AR: the margin has to go negative, which
        # is the direction a whole-molecule comparison cannot reliably show.
        off_class = margin("Nc1ncnc2c1c(-c1ccccc1)nn2C1CCCCC1", "ar")
        assert off_class["warhead_class_selectivity_margin"] < -0.5
        assert off_class["warhead_class_match_rate"] == 0.0

    def test_the_warhead_conditional_keys_are_null_not_absent_without_a_panel(self):
        """A key that vanishes cannot be told from one that was never defined."""
        from metrics._components import compute_class_warhead_metrics

        row, _ = compute_class_warhead_metrics(
            [
                {
                    "split_status": "ok",
                    "status": "ok",
                    "warhead": "CCO",
                    "molecule": "CCO",
                }
            ],
            ["CCO"],
            n_unique_valid=1,
        )
        for key in (
            "warhead_class_match_median",
            "warhead_class_match_rate",
            "warhead_class_selectivity_margin",
        ):
            assert key in row and row[key] is None, key

    def test_the_whole_panel_does_report_one(self):
        """The control: the guard must not suppress a legitimate average."""
        metrics, _ = self._block(
            self.TRAINING["a"] + self.TRAINING["b"], ["a", "a", "b", "b"]
        )
        assert metrics["class_match_median"] is not None
        assert metrics["class_selectivity_margin"] is not None

    def test_a_novel_on_class_sample_is_novel_and_still_matches(self):
        # Chlorinated analogs: the same series, absent from the training set.
        smiles = [
            "CC(=O)Nc1ccc(C(=O)Nc2ccc(Cl)cc2)cc1",
            "CCCc1ccc2[nH]ccc2c1",
        ]
        metrics, _ = self._block(smiles, ["a", "b"])
        assert metrics["novelty"] == 1.0
        assert 0.0 < metrics["class_match_median"] < 1.0

    def test_the_posthoc_baseline_reranks_and_never_invents(self):
        from metrics._conditions import posthoc_filter_baseline

        unconditional = self.TRAINING["a"] + self.TRAINING["b"] + ["CCO", "c1ccccc1"]
        smiles, labels = posthoc_filter_baseline(
            unconditional, self.PANEL, self.TRAINING, {"a": 1, "b": 1}
        )
        # One per class, drawn from the unconditional sample and from nowhere
        # else, and each the closest to its own class rather than to the panel.
        assert labels == ["a", "b"]
        assert set(smiles) <= set(unconditional)
        assert smiles[0] in self.TRAINING["a"]
        assert smiles[1] in self.TRAINING["b"]

    def test_the_macro_average_is_not_the_largest_class(self):
        # Class a is given three molecules and class b one, with class b's
        # on-class match deliberately poor. A micro-average would report
        # something close to class a's number under a name that reads as the
        # panel's.
        smiles = self.TRAINING["a"] + ["CC(=O)Nc1ccc(C(=O)Nc2ccc(F)cc2)cc1", "CCO"]
        labels = ["a", "a", "a", "b"]
        metrics, per_class = self._block(smiles, labels)
        a_value = per_class["a"]["class_match_median"]
        b_value = per_class["b"]["class_match_median"]
        assert b_value < a_value
        assert metrics["class_match_median"] == pytest.approx((a_value + b_value) / 2)


class TestFiguresCarryTheGroupStyle:
    """
    Every figure must be drawn with the AIME style installed.

    The failure is silent in the way that matters: a figure drawn without it
    still draws, in default matplotlib blue with two visible spines, and
    nothing raises. It shipped exactly that way once, when a refactor moved
    the `apply()` call out of one entry point, and the only symptom was a
    picture that looked wrong to someone who knew what it should look like.
    The style is now installed inside `_grid`, which every figure in the module
    passes through, and this asserts that it still is.
    """

    def test_making_a_grid_installs_the_palette(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from metrics import _figures
        from metrics.plot_style import AIME_PALETTE, DARK_SLATE

        plt.rcParams.update(plt.rcParamsDefault)
        assert plt.rcParams["axes.edgecolor"] != DARK_SLATE

        fig, axes = _figures._grid(2)
        try:
            assert plt.rcParams["axes.edgecolor"] == DARK_SLATE
            assert plt.rcParams["axes.spines.top"] is True
            assert plt.rcParams["axes.spines.right"] is True
            assert plt.rcParams["axes.grid"] is False
            assert plt.rcParams["legend.frameon"] is False
            assert (
                list(plt.rcParams["axes.prop_cycle"].by_key()["color"]) == AIME_PALETTE
            )
            assert len(axes) == 2
        finally:
            plt.close(fig)

    def test_no_panel_is_allocated_for_a_figure_with_nothing_to_draw(self):
        from metrics import _figures

        fig, axes = _figures._grid(0)
        assert fig is None and axes == []


class TestTheSplitterCacheReturnsTheSameShapeEitherWay:
    """
    A fully-cached decomposition must return what an uncached one returns.

    The cache stores a failed split as its reason rather than as None, so that
    a sparse component table can be explained without a re-run that costs
    hours. That made the two return paths diverge: the uncached one mapped the
    reason to None and the cached one handed the caller `{"failed": ...}`,
    which is truthy and then raises on the missing fragment keys several frames
    away. Nothing about it is visible until a job runs twice.
    """

    def test_a_failed_entry_is_none_on_both_paths(self):
        from metrics import _components

        cache = {
            "CCO": {"failed": "linker_too_short"},
            "c1ccccc1": {
                "poi": "c1ccccc1[*:1]",
                "linker": "C[*:1][*:2]",
                "e3": "N[*:2]",
            },
        }
        original = _components._load_cache
        _components._load_cache = lambda model: dict(cache)
        try:
            out = _components.decompose(["CCO", "c1ccccc1", "CCO"])
        finally:
            _components._load_cache = original
        assert out[0] is None
        assert out[2] is None
        assert out[1] is not None and set(out[1]) == {"poi", "linker", "e3"}

    def test_the_reason_survives_for_the_record(self):
        from metrics import _components

        cache = {"CCO": {"failed": "linker_too_short"}}
        original = _components._load_cache
        _components._load_cache = lambda model: dict(cache)
        try:
            records = _components.warhead_records(["CCO"])
        finally:
            _components._load_cache = original
        assert records[0]["split_status"] == "linker_too_short"
        assert records[0]["warhead"] is None


class TestTriageIsAppliedToTheFilteredSet:
    """
    The `_filtered` metrics must be computed over what survived triage.

    The failure is silent: computed over the unfiltered set by mistake, every
    `_filtered` key is present, every value is plausible, and the two columns
    of the report agree, which reads as a model whose output needs no triage
    rather than as a filter that never ran. The assertions below are
    directional rather than exact, because what they guard is that the two
    sets are different in the way triage makes them different.
    """

    # Two that pass MCF and PAINS and are easy to make, and one PAINS-matching
    # catechol, which the structural-alerts stage removes.
    CLEAN = ["CCOc1ccc(C(=O)NC)cc1", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"]
    ALERTING = ["Oc1ccccc1O"]

    def test_the_alerting_molecule_is_removed(self):
        from metrics._filters import triage

        kept, rates = triage(self.CLEAN + self.ALERTING, stack="drug_like")
        assert self.ALERTING[0] not in kept
        assert set(kept) <= set(self.CLEAN)
        assert rates["triage_n_entered"] == 3
        assert rates["structural_alerts_pass_rate"] < 1.0

    def test_the_stage_rates_denominate_over_what_reached_them(self):
        from metrics._filters import triage

        _, rates = triage(self.CLEAN + self.ALERTING, stack="drug_like")
        # Stage two sees only what stage one passed, never the original three.
        assert rates["structural_alerts_n_reached"] == 3
        assert (
            rates["synthesizability_n_reached"]
            == rates["structural_alerts_n_reached"]
            * rates["structural_alerts_pass_rate"]
        )

    def test_the_end_to_end_rate_is_the_product_of_the_stages(self):
        from metrics._filters import triage

        kept, rates = triage(self.CLEAN + self.ALERTING, stack="drug_like")
        product = 1.0
        for stage in rates["triage_stages"]:
            product *= rates[f"{stage}_pass_rate"]
        assert rates["triage_pass_rate"] == pytest.approx(product)
        assert rates["triage_pass_rate"] == pytest.approx(len(kept) / 3)

    def test_a_bifunctional_stack_gates_on_retrotac_and_the_warhead(self):
        from metrics._filters import triage

        # No RetroTAC score and no warhead: the molecule fails those stages
        # rather than passing them by default, which is the direction that
        # matters. A missing input must not become a pass.
        kept, rates = triage(
            self.CLEAN,
            stack="bifunctional",
            retrotac_by_smiles={},
            warhead_by_smiles={},
        )
        assert kept == []
        assert rates["triage_stages"] == [
            "structural_alerts",
            "retrotac",
            "warhead_synthesizability",
        ]
        assert rates["retrotac_pass_rate"] == 0.0

    def test_a_battery_dataset_does_not_fall_through_to_the_drug_like_stack(self):
        from metrics._filters import (
            TRIAGE_STAGES,
            MissingStage,
            passes_filters_smiles,
            triage,
        )

        # The chemistry the fall-through rejected: DMF, methyl formate and
        # dimethoxymethane are reference solvents and leading weakly-solvating
        # chemotypes, and the drug-like stack's MCF alerts take all three. If
        # the battery stack ever silently becomes the drug-like one again, this
        # is the measurement that changes.
        solvents = ["CN(C)C=O", "COC=O", "COCOC"]
        assert not any(passes_filters_smiles(smi) for smi in solvents)

        # The battery stack has no alert stage at all -- the published funnel
        # has none, and MCF/PAINS encode liabilities that mean nothing for a
        # solvent -- so these three must survive to the property stages.
        assert "structural_alerts" not in TRIAGE_STAGES["battery_solvent"]

        # The two uncomputable property stages raise rather than being skipped,
        # so no battery `_filtered` number is ever produced by another stack.
        with pytest.raises(MissingStage) as raised:
            triage(solvents + ["CCOCCOCC"], stack="battery_solvent")
        assert "dielectric_constant" in str(raised.value)
        assert "chelation_propensity" in str(raised.value)

    def test_an_unknown_stack_raises_and_names_the_implemented_set(self):
        from metrics._filters import triage

        with pytest.raises(ValueError) as raised:
            triage(self.CLEAN, stack="solvent")
        assert "battery_solvent" in str(raised.value)


class TestTheEvaluationSampleIsNotChargedToTheBudget:
    """
    The budget counts molecules scored during optimization, and nothing else.

    A 10,000-call run draws a sample from each of its budget checkpoints
    afterward and scores it for reporting. Left metered, those scorings move
    the same counter, so a run finishes at several times the budget it was
    supposed to respect and the oracle call log stops being the authoritative
    record of the spend. Nothing fails: the numbers are all there and all
    wrong by a factor nobody notices.
    """

    class _Oracle:
        """Scores anything, deterministically, without a model."""

        def __call__(self, smiles):
            return [0.5] * len(smiles)

    def test_unmetered_scoring_fills_the_cache_without_moving_the_counter(self):
        from oracles import CachedOracle

        oracle = CachedOracle(self._Oracle())
        oracle(["CCO", "CCC"])
        assert oracle.call_count == 2

        oracle.metering = False
        oracle(["c1ccccc1", "CCCC"])
        assert oracle.call_count == 2, "the reporting sample moved the counter"

        # The cache still filled, which is correctness rather than accounting:
        # the same molecule must receive the same score either way, and if the
        # optimization meets it later it is a free cache hit.
        oracle.metering = True
        oracle(["c1ccccc1"])
        assert oracle.call_count == 2

        # And a genuinely new molecule still counts once metering is back on.
        oracle(["CCCCC"])
        assert oracle.call_count == 3

    def test_the_optimization_log_records_only_metered_molecules(self):
        from oracles import CachedOracle

        oracle = CachedOracle(self._Oracle())
        oracle(["CCO"])
        oracle.metering = False
        oracle(["CCC", "CCCC"])
        assert [count for count, _ in oracle.optimization_log] == [1]


class TestTheMissingToolRecordsItsReasonRatherThanCrashing:
    """
    `_component_metrics` called `_training_warheads` one line ABOVE the `try`
    written to catch it.

    Both calls decompose, so both raise `MissingInput` when PROTAC-Splitter is
    not installed -- but only the second was guarded. A bifunctional
    `generate` or `goal_directed` job on a machine where `tools/install.sh` has
    not run therefore crashed and lost the WHOLE job's `metrics.json`, where
    the block one line below was written to record `optional_tool_missing`
    against every component key and carry on. `_filtered_metrics` had the same
    call inside its own `try` all along, so the two paths disagreed.

    The structural cause was five identical `MissingInput` classes aliased at
    ten catch sites in `_run`; catching the wrong one of five fails neither at
    import nor at type-check, only on the one run where the tool is absent.
    There is now one class in `_core`.
    """

    def _constants(self, tmp_path, training):
        from types import SimpleNamespace

        path = tmp_path / "train.smi"
        path.write_text("\n".join(training) + "\n")
        return SimpleNamespace(
            bifunctional=True,
            training_set=str(path),
            results_dir=str(tmp_path) + "/",
            use_chirality=False,
            seed=0,
        )

    def test_the_component_block_is_nulled_with_its_reason(self, tmp_path, monkeypatch):
        from metrics import _run

        # The one thing that is different about a machine without the tool.
        monkeypatch.setattr(
            _components, "SPLITTER_PYTHON", tmp_path / "definitely" / "absent"
        )

        metrics: dict = {}
        unavailable: dict = {}
        _run._component_metrics(
            self._constants(tmp_path, ["CCO", "CCC"]),
            ["c1ccccc1", "CCCCO"],
            metrics,
            unavailable,
        )

        assert metrics, "the call raised instead of recording nulls"
        for key in _run.COMPONENT_KEYS:
            assert metrics[key] is None
            assert "optional_tool_missing" in unavailable[key] or (
                "PROTAC-Splitter" in unavailable[key]
            ), f"{key} carries no reason a reader could act on"

    def test_every_metrics_module_raises_the_same_class(self):
        """
        The guard on the cause, not the symptom: a second `MissingInput` is how
        a wrong catch becomes possible again.
        """
        from metrics import _baselines, _budget, _conditions, _core, _retrotac

        for module in (_budget, _components, _conditions, _retrotac, _baselines):
            assert (
                module.MissingInput is _core.MissingInput
            ), f"{module.__name__} defines its own MissingInput again"

        # A declared-but-unimplemented stage is a different condition with a
        # different `unavailable` category, and stays its own class.
        from metrics._filters import MissingStage

        assert MissingStage is not _core.MissingInput


class TestTheScreeningComparisonIsOneImplementation:
    """
    `vs_delta_top10_at_*` was a subtraction between two implementations.

    `scripts/screen-library.py` carried its own `top_mean` beside
    `_budget._top_mean`, its own composite-score rule, and its own aggregation
    dividing by `n` -- a POPULATION standard deviation -- while
    `scripts/aggregate-seeds.py` deliberately uses the sample SD and records
    why: pstdev understates it by 22% at n = 3, which makes the stated
    non-overlap rule anti-conservative. CLAUDE.md says the metrics layer
    computes the `vs_*` keys from the screen's file; `_run` read them out of it.

    The screen now records the scores it drew and `_budget` computes every
    at-budget statistic, for both arms.
    """

    def test_the_standard_deviation_is_the_sample_one(self):
        from metrics._budget import screening_baseline_metrics

        # Three seeds whose top-10 means are 1.0, 2.0 and 3.0: sample SD 1.0,
        # population SD 0.8165. The two differ by the 22% the aggregator's
        # comment names.
        per_seed = {
            1: {"scores": [1.0]},
            2: {"scores": [2.0]},
            3: {"scores": [3.0]},
        }
        entry = screening_baseline_metrics(per_seed)["vs_baseline_top10_at_1k"]
        assert entry["mean"] == pytest.approx(2.0)
        assert entry["std"] == pytest.approx(1.0), (
            "a population SD here would read 0.8165 and understate every "
            "screening interval the comparison is decided on"
        )
        assert entry["std_kind"] == "sample (statistics.stdev)"

    def test_the_at_budget_point_truncates_in_draw_order(self):
        from metrics._budget import screening_baseline_metrics

        # The first 1,000 drawn are all 0.0 and a high score arrives later, so
        # a reader of the 1k point must not see it. This is why the screen
        # records scores in draw order rather than a summary.
        scores = [0.0] * 1000 + [9.0] * 10
        entry = screening_baseline_metrics({1: {"scores": scores}})
        assert entry["vs_baseline_top10_at_1k"]["mean"] == pytest.approx(0.0)
        assert entry["vs_baseline_top10_at_5k"]["mean"] == pytest.approx(9.0)

    def test_a_pre_computed_summary_is_refused_rather_than_reused(self):
        """
        The shape this replaced carried only the derived numbers, computed with
        the wrong SD. Reading it would reintroduce exactly the defect.
        """
        from metrics._budget import screening_baseline_metrics
        from metrics._core import MissingInput

        with pytest.raises(MissingInput) as raised:
            screening_baseline_metrics(
                {1: {"vs_baseline_top10_at_1k": 0.5, "oracle_calls": 1000}}
            )
        assert "no `scores` list" in str(raised.value)


class TestTheSurrogateFeatureWidthIsChecked:
    """
    The trainer records `n_features` and the oracle read every key but that one.

    The two featurizations are separate implementations on purpose -- the
    trainer builds the categorical vocabulary from data, the oracle consumes it
    -- so the pickle's spec is what keeps them in agreement. A width drift
    reached sklearn as an unhelpful error at best and, on the `model_key` path,
    as uniformly poor predictions with nothing raised.
    """

    def test_a_width_mismatch_names_both_widths(self, tmp_path):
        import pickle

        import numpy as np
        from sklearn.dummy import DummyRegressor

        from oracles._surrogate import SklearnOracle

        # A real fitted estimator, so the pickle is the shape the trainer
        # writes; only `n_features` is wrong.
        model = DummyRegressor().fit(np.zeros((4, 16)), np.zeros(4))
        path = tmp_path / "surrogate.pickle"
        with open(path, "wb") as fh:
            pickle.dump(
                {
                    "model": model,
                    "featurization": {
                        "radius": 2,
                        "n_bits": 16,
                        "use_counts": False,
                        "descriptors": None,
                        "n_features": 999,  # the lie this guard catches
                    },
                },
                fh,
            )

        oracle = SklearnOracle(name="t", path=str(path))
        with pytest.raises(ValueError) as raised:
            oracle.predict(["CCO"])
        message = str(raised.value)
        assert "999" in message and "16" in message


class TestNoveltyHasOneReferenceSet:
    """
    The in-run novelty and the reported novelty were measured against
    different corpora, and the in-run one was systematically the flattering
    one.

    `Analyzer._load_training_smiles` read `constants.training_set` -- one split
    -- while `src/metrics/_run.read_novelty_reference` read
    `constants.novelty_reference_sets`, every training split in the
    checkpoint's lineage, which is what CLAUDE.md defines novelty over. Every
    goal-directed campaign resumes from a prior or a transfer arm, so the
    lineage always holds more than one corpus and the two never agreed.

    `compute_core_metrics` is a pure function with its own tests and was never
    the bug: which list each caller handed it was. No locality.
    """

    def test_the_analyzer_reads_the_whole_lineage(self, tmp_path, monkeypatch):
        from types import SimpleNamespace

        import Analyzer as analyzer_module

        task = tmp_path / "task.smi"
        task.write_text("SMILES\nCCO\n")
        base = tmp_path / "base.smi"
        base.write_text("SMILES\nc1ccccc1\n")

        monkeypatch.setattr(
            analyzer_module,
            "constants",
            SimpleNamespace(
                training_set=str(task),
                novelty_reference_sets=[str(task), str(base)],
            ),
        )

        got = analyzer_module.Analyzer._load_training_smiles(SimpleNamespace())
        assert got == {"CCO", "c1ccccc1"}, (
            "the Analyzer is measuring novelty against a shorter lineage than "
            "metrics.json does, which can only move novelty upward"
        )

    def test_both_paths_resolve_it_the_same_way(self, tmp_path, monkeypatch):
        """
        The two call sites agree, including on the fallback for a job whose
        resolved config carries no lineage.
        """
        from types import SimpleNamespace

        import Analyzer as analyzer_module

        from metrics import _run

        only = tmp_path / "train.smi"
        only.write_text("SMILES\nCCO\n")
        stub = SimpleNamespace(training_set=str(only), novelty_reference_sets=None)

        monkeypatch.setattr(analyzer_module, "constants", stub)
        analyzer_side = analyzer_module.Analyzer._load_training_smiles(
            SimpleNamespace()
        )
        molecules, corpora = _run.read_novelty_reference(stub)
        metrics_side = set(molecules)
        assert corpora == [str(only)]
        assert analyzer_side == metrics_side


class TestWarheadCapping:
    """
    The bug: `cap_attachment_points` promised "attachment points replaced by
    hydrogen" and instead DELETED the dummy atom, leaving RDKit to backfill an
    implicit hydrogen. That only works where the attachment atom is
    implicit-H-capable, and the atoms a fragment is cut at often are not --
    anything bracketed carries `noImplicit`, which covers every stereocenter and
    every aromatic nitrogen. Measured over the 2,804 decomposed degraders in the
    committed splitter cache, deletion produced 28 radical-bearing warheads
    recorded as `ok` and 90 `capping_failed` that cap cleanly with a real
    hydrogen.

    The novelty consequence is why this is a metric test and not a chemistry
    nicety: the two sides of a warhead comparison are cut differently. A
    training warhead comes from a real degrader carrying stereochemistry at the
    cut point and capped to a radical; a generated one is flat and capped
    closed-shell. The same ligand then canonicalized to two strings and counted
    as novel, and no `isomeric` setting suppresses it, because an unpaired
    electron is not stereochemistry.
    """

    @staticmethod
    def _radicals(smiles):
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles)
        assert mol is not None, f"capped fragment does not parse: {smiles}"
        return sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())

    def test_capping_a_stereocenter_leaves_no_radical(self):
        from metrics._components import cap_attachment_points

        capped = cap_attachment_points(
            "Cn1nc(C2CCC(=O)NC2=O)c2ccc([C@H]3CC[C@H]([*:2])CC3)cc21"
        )
        assert capped is not None, "a stereocenter cut point must still cap"
        assert self._radicals(capped) == 0

    def test_capping_an_n_linked_heteroaryl_succeeds(self):
        # This one returned None -- `capping_failed` -- because removing the
        # dummy from an aromatic nitrogen leaves its valence short. The correct
        # cap is [nH].
        from metrics._components import cap_attachment_points

        capped = cap_attachment_points(
            "C=CC(=O)N[C@@H]1CN(c2nc(Nc3c(OC)nn([*:1])c3C)c3ncn(C)c3n2)C[C@H]1F"
        )
        assert capped is not None, "an N-linked heteroaryl cut point must cap"
        assert "[nH]" in capped, f"expected an [nH] cap, got {capped}"
        assert self._radicals(capped) == 0

    def test_the_same_warhead_cut_with_and_without_stereo_caps_identically(self):
        # The novelty-inflating asymmetry, directly.
        from rdkit import Chem

        from metrics._components import cap_attachment_points

        stereo = "Cn1nc(C2CCC(=O)NC2=O)c2ccc([C@H]3CC[C@H]([*:2])CC3)cc21"
        flat = Chem.MolToSmiles(
            Chem.MolFromSmiles(stereo.replace("[C@H]", "C").replace("[C@@H]", "C"))
        )

        def flat_canonical(fragment):
            capped = cap_attachment_points(fragment)
            return Chem.MolToSmiles(Chem.MolFromSmiles(capped), isomericSmiles=False)

        assert flat_canonical(stereo) == flat_canonical(flat), (
            "a generated warhead identical to a training warhead must not "
            "canonicalize differently because the training side carried stereo "
            "at the cut point"
        )


class TestRingFreeMoleculesAreNotAScaffold:
    """
    The bug: RDKit returns the empty string as the Murcko scaffold of a molecule
    with no ring system, and `_core` counted it with `if s is not None`, adding
    one phantom scaffold to `n_scaffolds` whenever any acyclic molecule was in
    the sample. `_budget.top100_scaffold_count` and `_components` both used
    `if s` and excluded it, so two keys over the same molecules disagreed by
    one: visible in the committed
    `protac_goal_directed/jobs/smoke_rl/results/metrics.json`, where 34 unique
    valid molecules report `n_scaffolds` 4 against `top100_scaffold_count` 3.
    """

    def test_an_acyclic_molecule_contributes_no_scaffold(self):
        from metrics._core import bemis_murcko, compute_core_metrics

        assert (
            bemis_murcko("CCOC(=O)OC") == ""
        ), "the empty string is RDKit's real answer for a ring-free molecule"

        # Two acyclic molecules and one benzene: exactly one scaffold.
        core = compute_core_metrics(
            ["CCOC(=O)OC", "CCOCC", "c1ccccc1"],
            n_sampled=3,
            training_smiles=[],
        )
        assert core["n_scaffolds"] == 1, (
            "only benzene has a ring system, so the two acyclic molecules must "
            "not add a phantom scaffold between them"
        )
        assert core["n_no_ring_system"] == 2, (
            "and the count is reported, so a low scaffold_diversity can be read "
            "as 'mostly acyclic' rather than 'collapsed onto one scaffold'"
        )
