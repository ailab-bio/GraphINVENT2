"""
Resolve a job's configuration and derive the constants the rest of the code reads.

Three layers are merged key by key, later wins: ``config/defaults.yaml``, the
optional ``experiments/<exp>/experiment.yaml``, and the job's ``config.yaml``.
A key left unset is inherited. ``resolve`` does the merge and all validation;
``derive`` adds the feature vocabulary and tensor shapes that depend on it.

``constants`` is the resolved namedtuple every module imports. It is set once,
by ``main.run``, before the modules that read it are imported.
"""

import difflib
import math
import os
import re
from collections import namedtuple
from pathlib import Path
from typing import Tuple

import numpy as np
import parameters.load as load
import torch
import yaml
from rdkit.Chem import AddHs
from rdkit.Chem.rdchem import BondType

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULTS_PATH = REPO_ROOT / "config" / "defaults.yaml"

JOB_TYPES = (
    "preprocess",
    "unconditional",
    "transfer",
    "conditional",
    "goal_directed",
    "generate",
)

SPLIT_TYPES = ("scaffold", "warhead_scaffold", "random", "custom")
SAMPLE_MODES = ("generate", "evaluate")

# The only injection mechanism the GGNN implements. The key existed with no
# dispatch and no validation, so any value behaved as "virtual_node" and a
# config naming something else was accepted in silence.
CONDITION_TYPES = ("virtual_node",)

# Where a condition vector comes from. Only the property columns of the SMILES
# file are implemented.
CONDITION_SOURCES = ("smiles_file",)

# Which triage stack a dataset's `_filtered` metrics are computed through.
# This was a boolean -- `bifunctional`, with no third value -- so a battery
# experiment, which sets bifunctional: false, silently ran the drug-like stack:
# MCF/PAINS alerts plus sa_score < 4.5. Measured on 2,000 Batt-SLM molecules
# that stack rejects 26.3% of the real training corpus and seven of the fifteen
# reference solvents (DMF, DEF, methyl and ethyl formate, and the whole acyclic
# formal/acetal family, which is the chemistry the campaign searches for),
# while none of the campaign's own gates ran at all. A behavior-selecting value
# must never fall through to a default, so the stack is named.
# DERIVED FROM THE ONE PLACE THE STACKS ARE DEFINED, not restated here. This was
# a hand-maintained tuple beside `metrics._filters.TRIAGE_STAGES`, and nothing
# cross-checked the two: a stack named here and absent there passed config
# validation and then raised from inside `triage()` after the whole sample had
# been generated and scored, while a stack defined there and missing here was
# simply unusable. `metrics` never imports `graphinvent`, so this direction adds
# no cycle, and `_filters` has no heavy module-level imports.
from metrics._filters import TRIAGE_STAGES as _TRIAGE_STAGES

TRIAGE_STACKS = tuple(_TRIAGE_STAGES)

# Keys that describe the model's shape. When a checkpoint is loaded they come
# from the job that produced it; a conflicting value in the config is an error.
ARCH_KEYS = (
    "enn_depth",
    "enn_hidden_dim",
    "enn_dropout_p",
    "mlp1_depth",
    "mlp1_hidden_dim",
    "mlp1_dropout_p",
    "mlp2_depth",
    "mlp2_hidden_dim",
    "mlp2_dropout_p",
    "gather_att_depth",
    "gather_att_hidden_dim",
    "gather_att_dropout_p",
    "gather_emb_depth",
    "gather_emb_hidden_dim",
    "gather_emb_dropout_p",
    "gather_width",
    "hidden_node_features",
    "message_passes",
    "message_size",
    "condition_dim",
    "condition_embedding_dim",
    "condition_type",
    # The property order defines what each slot of the condition vector means,
    # so a sampling job must inherit it rather than fall back to the key order
    # of whatever `sample_conditions` mapping was written.
    "conditioning",
)

# Written by preprocessing into the dataset directory; every later job on that
# dataset reads them from there rather than restating them.
FEATURE_KEYS = (
    "conditioning",
    "condition_dim",
    "atom_types",
    "formal_charge",
    "imp_H",
    "chirality",
    "max_n_nodes",
    "use_aromatic_bonds",
    # In SHAPE_KEYS too: it changes `n_edge_features`. Missing from this tuple
    # until 2026-12-12, so a job on a dative dataset took the flag from its own
    # config instead of from the dataset and silently built a model of the
    # wrong width.
    "use_dative_bonds",
    "use_canon",
    "use_chirality",
    "use_explicit_H",
    "ignore_H",
)


class _Constants:
    """
    Stand-in for the resolved constants, which do not exist at import time.

    Modules do ``from parameters.config import constants``, which binds a name
    once. Looking the value up on each attribute access is what lets ``derive``
    run after those imports.
    """

    _resolved = None

    def __getattr__(self, name: str):
        if _Constants._resolved is None:
            raise RuntimeError(
                "The configuration has not been resolved yet. "
                "Call parameters.config.derive() before using constants."
            )
        return getattr(_Constants._resolved, name)


constants = _Constants()


# ---------------------------------------------------------------------------
# Layer merge
# ---------------------------------------------------------------------------


# Values that name the machine rather than the science: a funded project's
# SLURM account, the path to a built image, a data root on a project
# filesystem. They differ per person and per cluster, and THEY MUST NOT BE
# EDITED INTO A TRACKED FILE -- this repository is public and an account
# identifies a funded project. A `${VAR}` in any config value is therefore
# expanded from the environment, so `config/defaults.yaml` can ship
# `account: ${BZ_PROJECT}` and nobody edits anything.
_ENV_PATTERN = re.compile(r"\$\{(\w+)\}")


def _expand_env(value):
    """
    Expand `${VAR}` in a config value from the environment.

    An UNSET variable resolves the whole value to None rather than to an empty
    string or to the literal `${VAR}`. That is what keeps the laptop working and
    keeps the failure loud: on a machine with no `$BZ_PROJECT`, `slurm.account`
    is null and `submit.py` raises its own named error, which is the behavior
    from before this existed. An empty string would instead render `#SBATCH -A `
    and let sbatch reject the job; the literal would render a directive
    containing a dollar sign.

    A value that is partly literal and partly a variable --
    `${GI2_DATA}/images/x.sif` -- expands the variable and keeps the rest, and
    still resolves to None when the variable is unset, because half a path is
    worse than no path.
    """
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if not isinstance(value, str) or "${" not in value:
        return value
    if any(
        os.environ.get(m.group(1)) in (None, "")
        for m in _ENV_PATTERN.finditer(value)
    ):
        return None
    return _ENV_PATTERN.sub(lambda m: os.environ[m.group(1)], value)


def _read_yaml(path: Path) -> dict:
    with open(path) as f:
        loaded = yaml.safe_load(f)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a mapping, not {type(loaded).__name__}.")
    return _expand_env(loaded)


def _merge(base: dict, override: dict) -> dict:
    """Merge key by key; nested mappings merge recursively."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


# Blocks whose sub-keys the user names rather than this file enumerating them:
# an oracle's name, a condition class, a property column. What is inside them
# is validated by whatever reads them -- `property_window` against its
# nine-descriptor registry, an oracle block against `type` -- so the key check
# stops at the block rather than pretending to know its contents.
OPAQUE_BLOCKS = (
    "conditioning",
    "evaluation_oracle",
    "oracles",
    "property_window",
    "qsar_models",
    "sample_conditions",
    "uncertainty_modulation",
)


def _reject_unknown_keys(override: dict, path: Path) -> None:
    """
    Raise on a key in *override* that ``config/defaults.yaml`` does not declare.

    Omitting a key is how inheritance works, so a misspelled one is not a
    missing value: it is a key nobody reads sitting beside the default it meant
    to replace, and the job runs to completion on the default. Nothing else in
    the code can catch that, because `_merge` copies every override key
    unchecked and the resolved config records the typo as though it were a
    setting. `results/config.resolved.yaml` then documents a run that did not
    happen the way it says.

    Measured over the 189 config files in `experiments/` as of 2026-12-08: zero
    rejections. This check buys nothing today and costs nothing; it exists for
    the next hand-edited `rl_<target>` config, where a silent fall-back to
    `success_threshold: null` or the default `sigma` is a wasted allocation.
    """
    defaults = _read_yaml(DEFAULTS_PATH)
    unknown: list = []

    def walk(over: dict, base: dict, prefix: str) -> None:
        for key, value in over.items():
            key_path = f"{prefix}{key}"
            if key not in base:
                unknown.append((key_path, sorted(base)))
                continue
            if (
                key_path not in OPAQUE_BLOCKS
                and isinstance(value, dict)
                and isinstance(base[key], dict)
            ):
                walk(value, base[key], f"{key_path}.")

    walk(override, defaults, "")

    if unknown:
        lines = []
        for key_path, siblings in unknown:
            close = difflib.get_close_matches(
                key_path.rsplit(".", 1)[-1], siblings, n=3
            )
            suggestion = f"  -- did you mean {', '.join(close)}?" if close else ""
            lines.append(f"    {key_path}{suggestion}")
        raise ValueError(
            f"{path} sets {len(unknown)} key(s) that "
            f"{DEFAULTS_PATH.name} does not declare:\n"
            + "\n".join(lines)
            + "\nEvery parameter has a default, so a key that is not there is "
            "read by nothing and the job would run on the default it was "
            "meant to replace.\n"
            "Either fix the spelling or add the parameter to "
            f"{DEFAULTS_PATH} with its default and a one-line comment."
        )


def resolve(job_dir: Path) -> dict:
    """
    Merge the three configuration layers for *job_dir* and validate the result.

    Returns the merged parameters, with ``job_dir`` and the checkpoint's
    architecture keys filled in.
    """
    job_dir = Path(job_dir)

    if not job_dir.is_dir():
        raise ValueError(
            f"{job_dir} is not a directory.\n"
            "Expected a job directory, for example "
            "experiments/my_experiment/jobs/my_job"
        )

    config_path = job_dir / "config.yaml"
    if not config_path.exists():
        if (job_dir / "jobs").is_dir():
            available = sorted(
                p.name for p in (job_dir / "jobs").iterdir() if p.is_dir()
            )
            raise ValueError(
                f"{job_dir} is an experiment directory, not a job directory.\n"
                f"Run one of its jobs instead, for example:\n"
                f"    python submit.py {job_dir}/jobs/{available[0] if available else '<job_name>'}"
            )
        raise ValueError(
            f"{config_path} does not exist.\n"
            "A job directory must contain config.yaml. Copy one from a "
            "tutorial experiment under experiments/ and edit it."
        )

    job_layer = _read_yaml(config_path)

    experiment_path = job_dir.parent.parent / "experiment.yaml"
    experiment_layer = _read_yaml(experiment_path) if experiment_path.exists() else {}

    # Per layer rather than on the merge, so the message names the file to edit.
    _reject_unknown_keys(experiment_layer, experiment_path)
    _reject_unknown_keys(job_layer, config_path)

    params = _merge(_merge(_read_yaml(DEFAULTS_PATH), experiment_layer), job_layer)
    params["job_dir"] = str(job_dir)

    # Keys the job itself set, as opposed to inherited: these are what a
    # checkpoint's architecture is allowed to conflict with.
    explicit = _merge(experiment_layer, job_layer)

    _validate(params, config_path)
    if (
        "condition_dropout" in explicit
        and float(explicit["condition_dropout"] or 0.0) > 0.0
        and params.get("job_type") != "conditional"
    ):
        raise ValueError(
            f"condition_dropout: {explicit['condition_dropout']} is set on a "
            f"{params.get('job_type')} job, which has no conditions to drop.\n"
            "It applies during conditional training only. Remove the key; "
            "inheriting the default is harmless because nothing reads it here."
        )
    _apply_checkpoint_architecture(params, explicit)
    _resolve_device(params)

    return params


def split_dir_for(params: dict) -> Path:
    """
    The subdirectory of `dataset_dir` holding this job's split set.

    A split set is identified by `split_type`, `seed`, `train_frac` and
    `valid_frac`; the strategy names the directory and the other three are
    checked against the `preprocessing.yaml` inside it. `split_type` is
    therefore a path component for every job type, not a preprocess-only
    setting.
    """
    return Path(params["dataset_dir"]) / f"split_{params.get('split_type')}"


def _job_keys(config_path: Path) -> set:
    """The keys this job's own config.yaml sets, ignoring what it inherits."""
    own = _read_yaml(Path(config_path))
    return set(own) if isinstance(own, dict) else set()


def _validate(params: dict, config_path: Path) -> None:
    job_type = params.get("job_type")
    if job_type is None:
        raise ValueError(
            f"{config_path} does not set job_type.\nAdd one of: {', '.join(JOB_TYPES)}"
        )
    if job_type not in JOB_TYPES:
        raise ValueError(
            f"{config_path} sets job_type: {job_type}, which is not a job type.\n"
            f"Valid values: {', '.join(JOB_TYPES)}"
        )

    if not params.get("dataset_dir"):
        raise ValueError(f"{config_path} does not set dataset_dir.")
    # A relative dataset_dir hangs off data_root, so moving the data to a
    # project filesystem is one setting rather than an edit to every job.
    dataset_dir = Path(params["dataset_dir"])
    if not dataset_dir.is_absolute():
        dataset_dir = Path(params["data_root"]) / dataset_dir
    params["dataset_dir"] = str(dataset_dir)
    if job_type != "preprocess" and not dataset_dir.is_dir():
        raise ValueError(
            f"dataset_dir {dataset_dir} does not exist.\n"
            f"data_root is {params['data_root']}; a relative dataset_dir is "
            "resolved against it."
        )

    # split_type is validated here rather than in the preprocess branch because
    # it is now a path component for every job type: a job that inherits an
    # unimplemented value would otherwise build a path out of it and fail as a
    # missing directory instead of naming the key.
    if params["split_type"] not in SPLIT_TYPES:
        raise ValueError(
            f"split_type: {params['split_type']} is not a split strategy.\n"
            f"Valid values: {', '.join(SPLIT_TYPES)}"
        )
    if params["split_type"] == "custom":
        raise NotImplementedError(
            "split_type: custom is a hook with no implementation, and "
            "selecting it raises by specification.\n"
            "Add your splitting logic to split_smiles_file() in "
            "src/graphinvent/DataProcessor.py, or choose one of: "
            + ", ".join(t for t in SPLIT_TYPES if t != "custom")
            + "."
        )
    split_dir = split_dir_for(params)
    params["split_dir"] = str(split_dir)
    if job_type != "preprocess" and not split_dir.is_dir():
        raise ValueError(
            f"split_dir {split_dir} does not exist.\n"
            f"This job declares split_type: {params['split_type']}, which "
            f"selects that subdirectory of {dataset_dir}.\n"
            "Run a preprocess job with this split_type, or set split_type in "
            "the experiment's experiment.yaml to the split that was built."
        )

    if params["use_explicit_H"] and params["ignore_H"]:
        raise ValueError(
            "use_explicit_H and ignore_H cannot both be true: a hydrogen is "
            "either represented explicitly or not represented at all."
        )

    # The HDF5 dataset holds an open file handle, which cannot be pickled for a
    # spawned worker and is not fork-safe for a forked one, where it corrupts
    # the loaded graphs rather than failing. A default of 0 is not enforcement.
    if params.get("n_workers", 0) != 0:
        raise ValueError(
            f"n_workers: {params.get('n_workers')} is not supported; it must be "
            "0.\nThe HDF5 dataset holds an open file handle that is neither "
            "picklable nor fork-safe, and a worker process corrupts the loaded "
            "graphs silently rather than failing.\nControl loading cost with "
            "block_size instead."
        )

    # Checked for every job type, not just generate: the default is inherited
    # everywhere, so a typo in an experiment.yaml would otherwise sit unnoticed
    # until a generate job in that experiment ran.
    if params.get("sample_mode") not in SAMPLE_MODES:
        raise ValueError(
            f"{config_path} sets sample_mode: {params.get('sample_mode')!r}, "
            "which is not a sampling mode.\n"
            f"Valid values: {', '.join(SAMPLE_MODES)}.\n"
            "generate writes molecules and computes the metric tables; "
            "evaluate computes NLL and UC-JSD."
        )

    # Checked for every job type, like sample_mode and for the same reason: the
    # value is inherited from the experiment layer in every real job, so a
    # check that only ran where the key is set would run on the rare path.
    if params.get("triage_stack") not in TRIAGE_STACKS:
        raise ValueError(
            f"{config_path} sets triage_stack: {params.get('triage_stack')!r}, "
            "which is not a triage stack.\n"
            f"Valid values: {', '.join(TRIAGE_STACKS)}.\n"
            "drug_like is structural alerts then sa_score < 4.5; bifunctional "
            "moves the SA gate to the decomposed warhead and gates the whole "
            "molecule on RetroTAC; battery_solvent is the solvent property "
            "funnel; coordination_cage gates on assembly, cavity and "
            "per-ligand SA; surfactant is whole-molecule SA then "
            "amphiphilicity."
        )
    # The two keys describe the same dataset and a disagreement between them
    # means one of the two metric families is computed for the wrong chemistry.
    if bool(params.get("bifunctional")) != (params["triage_stack"] == "bifunctional"):
        raise ValueError(
            f"{config_path} sets bifunctional: {params.get('bifunctional')!r} "
            f"with triage_stack: {params['triage_stack']!r}.\n"
            "A bifunctional dataset takes the bifunctional stack and no other "
            "stack applies to one: whole-molecule SA score reads a PROTAC's "
            "size as difficulty, and the warhead gate needs the decomposition "
            "that `bifunctional` turns on."
        )

    if params.get("condition_type") not in CONDITION_TYPES:
        raise ValueError(
            f"condition_type: {params.get('condition_type')} is not an "
            "injection mechanism.\n"
            f"Valid values: {', '.join(CONDITION_TYPES)}"
        )

    conditioning = params.get("conditioning") or {}
    if conditioning:
        if not isinstance(conditioning, dict):
            raise ValueError(
                f"conditioning must be a block with 'properties' and 'source', "
                f"got {type(conditioning).__name__}."
            )
        source = conditioning.get("source")
        if source is not None and source not in CONDITION_SOURCES:
            raise ValueError(
                f"conditioning.source: {source} is not a condition source.\n"
                f"Valid values: {', '.join(CONDITION_SOURCES)}"
            )
        properties = conditioning.get("properties") or []
        if properties and params.get("condition_dim", 0) != len(properties):
            raise ValueError(
                f"conditioning.properties names {len(properties)} properties "
                f"{list(properties)} but condition_dim is "
                f"{params.get('condition_dim', 0)}. The condition vector has "
                "one slot per property."
            )

    dropout = params.get("condition_dropout")
    if dropout is not None and (
        not isinstance(dropout, (int, float)) or not 0.0 <= float(dropout) < 1.0
    ):
        raise ValueError(
            f"condition_dropout: {dropout!r} is not a fraction in [0, 1).\n"
            "It is the fraction of training examples whose condition is "
            "replaced with zeros; 1.0 would train an unconditional model with "
            "a condition encoder attached."
        )

    # A categorical panel declares its classes, because nothing else can tell
    # a one-hot class column from a property that happens to be 0 or 1, and the
    # two have disjoint metric sets. Wrong here means the job reports
    # condition_success_rate on a one-hot, which measures whether the model
    # echoed its own input.
    classes = params.get("condition_classes")
    if classes is not None:
        if not isinstance(classes, list) or not all(
            isinstance(name, str) for name in classes
        ):
            raise ValueError(
                f"condition_classes must be a list of column names, got "
                f"{classes!r}.\nSet it to the one-hot panel, e.g. "
                '["is_ar", "is_btk", "is_egfr"], or leave it null for a '
                "continuous condition."
            )
        if len(set(classes)) != len(classes):
            raise ValueError(f"condition_classes repeats a class: {classes}.")
        properties = list((params.get("conditioning") or {}).get("properties") or [])
        if properties and list(classes) != properties:
            raise ValueError(
                f"condition_classes {list(classes)} is not "
                f"conditioning.properties {properties}.\nThe panel is the "
                "condition vector, in the same order: a different order means "
                "every per-class metric is attributed to the wrong class while "
                "still producing plausible numbers."
            )
        if params.get("condition_dim", 0) != len(classes):
            raise ValueError(
                f"condition_classes names {len(classes)} classes but "
                f"condition_dim is {params.get('condition_dim', 0)}. A one-hot "
                "panel has one slot per class."
            )

    if job_type == "preprocess":
        if params["train_frac"] + params["valid_frac"] >= 1.0:
            raise ValueError(
                f"train_frac ({params['train_frac']}) + valid_frac "
                f"({params['valid_frac']}) leaves nothing for the test split."
            )
        # Both corpus sources are checked, and the contradiction between them is
    # caught HERE rather than in `derive()`. It used to be raised after
    # `_detect_features` had already scanned the corpus, so a contradictory
    # config paid a full RDKit pass over up to 1.3 million molecules before
    # being told it was contradictory; and `sdf_file` had no existence check at
    # all, so a typo'd path surfaced as "yielded no usable structures" from
    # inside splitting.
    if params.get("smiles_file") and params.get("sdf_file"):
        raise ValueError(
            "smiles_file and sdf_file are both set:\n"
            f"  smiles_file: {params['smiles_file']}\n"
            f"  sdf_file:    {params['sdf_file']}\n"
            "A corpus is read in one format. Set exactly one, or neither when "
            "the split directory is already built."
        )
    if params.get("sdf_file") and not Path(params["sdf_file"]).exists():
        raise ValueError(f"sdf_file {params['sdf_file']} does not exist.")
    if params["smiles_file"] and not Path(params["smiles_file"]).exists():
        raise ValueError(f"smiles_file {params['smiles_file']} does not exist.")

    if job_type == "unconditional":
        if params.get("resume_from"):
            raise ValueError(
                "job_type: unconditional trains from scratch and does not "
                "accept resume_from.\n"
                "To fine-tune from a checkpoint, use job_type: transfer:\n"
                "    job_type: transfer\n"
                f"    resume_from: {params['resume_from']}"
            )
        if params.get("pretrained_model_path"):
            raise ValueError(
                "job_type: unconditional does not read pretrained_model_path.\n"
                "To fine-tune from a checkpoint, use job_type: transfer with "
                "resume_from:\n"
                "    job_type: transfer\n"
                f"    resume_from: {params['pretrained_model_path']}"
            )

    if job_type == "transfer":
        if params.get("pretrained_model_path"):
            raise ValueError(
                "job_type: transfer reads resume_from, not "
                "pretrained_model_path.\nRename the key:\n"
                f"    resume_from: {params['pretrained_model_path']}"
            )
        if not params.get("resume_from"):
            raise ValueError(
                "job_type: transfer requires resume_from pointing to the "
                "checkpoint to fine-tune from. Use job_type: unconditional to "
                "train from scratch."
            )
        if not Path(params["resume_from"]).exists():
            raise ValueError(
                f"resume_from {params['resume_from']} does not exist."
            )

    if job_type == "conditional":
        if params["resume_from"] and not Path(params["resume_from"]).exists():
            raise ValueError(
                f"resume_from {params['resume_from']} does not exist. Remove "
                "the key to train from scratch."
            )
        if params.get("pretrained_model_path"):
            raise ValueError(
                "job_type: conditional does not read pretrained_model_path, so "
                "the weights would be ignored and this would train from "
                "scratch.\n"
                "Warm-starting a conditional job uses resume_from. Rename the "
                "key:\n"
                f"    resume_from: {params['pretrained_model_path']}"
            )

    # A learning step is not an epoch. The RL path has its own keys, so a
    # goal_directed job that sets the supervised ones is naming the wrong
    # thing: silently honoring `epochs` there is how the two schedules came to
    # share a value in the first place.
    if job_type == "goal_directed":
        for supervised, rl_key in (
            ("epochs", "rl_steps"),
            ("sample_every", "rl_eval_every"),
        ):
            if supervised in _job_keys(config_path):
                raise ValueError(
                    f"job_type: goal_directed does not read '{supervised}'.\n"
                    f"A learning step is not an epoch; use '{rl_key}' instead.\n"
                    f"    {rl_key}: {params.get(supervised)}"
                )

    # A baseline that was declared and does not resolve is worse than none:
    # the metrics then report every baseline_ key as null with the reason "no
    # unconditional baseline sample is declared", which is false, and the
    # conditional numbers beside them look readable when they are not.
    baseline = params.get("baseline_results_dir")
    if baseline and not Path(baseline).exists():
        raise ValueError(
            f"baseline_results_dir {baseline} does not exist.\n"
            "It is the .smi of the same model sampled with no condition set, "
            "and every conditional metric is reported against it. Remove the "
            "key to run without a baseline, or point it at a file that exists."
        )

    if job_type in ("goal_directed", "generate"):
        checkpoint = params.get("pretrained_model_path")
        if not checkpoint:
            raise ValueError(f"job_type: {job_type} needs pretrained_model_path.")
        if not Path(checkpoint).exists():
            raise ValueError(f"pretrained_model_path {checkpoint} does not exist.")

    if job_type == "goal_directed":
        if len(params["score_components"]) != len(params["score_thresholds"]):
            raise ValueError(
                f"score_components has {len(params['score_components'])} entries "
                f"but score_thresholds has {len(params['score_thresholds'])}."
            )


def novelty_reference_sets(params: dict) -> list:
    """
    Every training split the model has seen, newest corpus first.

    `novelty` and `near_duplicate_rate` ask whether a generated molecule is new
    to the model, so the reference set has to be every corpus in the
    checkpoint's lineage rather than only the task corpus. A transfer-learned
    model that reproduced a base-corpus molecule verbatim scored novelty 1.0,
    which flattered the transfer arm of exactly the comparison the
    transfer-learning claim rests on.

    The walk follows `resume_from` and `pretrained_model_path` through each
    producing job's resolved config. A checkpoint whose config cannot be read
    stops the walk, because guessing at a lineage is worse than a short one;
    the sets that were found are returned and the caller reports how many.
    """
    sets, seen_ckpts = [], set()

    def add(split_dir) -> None:
        if not split_dir:
            return
        train = split_file(split_dir, "train")
        if train not in sets:
            sets.append(train)

    add(params.get("split_dir"))
    checkpoint = params.get("resume_from") or params.get("pretrained_model_path")
    while checkpoint and checkpoint not in seen_ckpts:
        seen_ckpts.add(checkpoint)
        try:
            produced_by = _read_yaml(checkpoint_config_path(checkpoint))
        except Exception as error:
            # AGENTS.md defines novelty as absent from every training split in
            # the checkpoint's lineage. Breaking here measured it against a
            # shorter lineage than the model actually saw, which can only move
            # novelty upward, and nothing recorded that it had happened.
            raise ValueError(
                f"Cannot read the lineage of {checkpoint}: "
                f"{checkpoint_config_path(checkpoint)} could not be read "
                f"({type(error).__name__}: {error}).\n"
                "novelty is measured against every training split in the "
                "checkpoint's lineage, so a lineage that cannot be read would "
                "silently report novelty against a shorter one."
            ) from error
        if not produced_by:
            break
        add(produced_by.get("split_dir"))
        checkpoint = produced_by.get("resume_from") or produced_by.get(
            "pretrained_model_path"
        )
    return sets


def checkpoint_config_path(checkpoint: str) -> Path:
    """Path to the resolved config of the job that wrote *checkpoint*."""
    return Path(checkpoint).resolve().parent.parent / "results" / "config.resolved.yaml"


def _apply_checkpoint_architecture(params: dict, explicit: dict) -> None:
    """
    Take the architecture keys from the checkpoint being loaded.

    Loading a model into the wrong architecture either crashes inside
    ``load_state_dict`` or, where the shapes happen to line up, produces a
    silently wrong model, so a conflict is reported here instead.
    """
    checkpoint = params.get("pretrained_model_path") or params.get("resume_from")
    if not checkpoint:
        return

    source = checkpoint_config_path(checkpoint)
    if not source.exists():
        raise ValueError(
            f"Cannot read the architecture of {checkpoint}: {source} is missing.\n"
            "A checkpoint is loaded together with the resolved config of the "
            "job that wrote it."
        )

    produced_by = _read_yaml(source)

    # The conditional warm start. A conditional dataset resumed from an
    # unconditional checkpoint used to raise here, which blocked all three
    # conditional experiments: every one of them resumes from its program's
    # unconditional prior, as AGENTS.md's starting-convention table requires,
    # while `condition_dim` is fixed by the dataset. Both rules are right and
    # the guard made them contradictory.
    #
    # The resolution is that this one direction is a legitimate warm start
    # rather than an architecture conflict, because the conditional model is a
    # strict superset of the unconditional one. The virtual-edge message
    # network already exists in an unconditional checkpoint -- the message nets
    # are built as `range(n_edge_features + 1)` whether or not conditioning is
    # on, and the extra one goes unused -- so the only genuinely new
    # parameters are the condition encoder and the trailing condition columns
    # of the three readout layers the condition embedding is concatenated into.
    #
    # `util.load_saved_model` loads the shared weights, zeroes those new
    # columns and zeroes the virtual-edge net's output layer, so the
    # warm-started model begins function-identical to the prior and learns the
    # conditioning from zero. That is reported rather than inferred, and the
    # opposite direction -- a conditional checkpoint into a different
    # conditioning -- still raises, because the condition vector would then
    # mean something other than what the checkpoint was trained on.
    checkpoint_is_unconditional = not produced_by.get("condition_dim")
    job_is_conditional = bool(explicit.get("condition_dim"))
    warm_start = checkpoint_is_unconditional and job_is_conditional
    # The keys the conditional architecture owns in a warm start. Everything
    # else still comes from the checkpoint, because everything else must match
    # for the shared weights to load at all.
    conditional_keys = (
        "condition_dim",
        "condition_embedding_dim",
        "condition_type",
        "conditioning",
    )

    for key in ARCH_KEYS:
        if key not in produced_by:
            continue
        if warm_start and key in conditional_keys:
            # Keep this job's value: the dataset defines it and the checkpoint
            # has nothing to say about it.
            continue
        if key in explicit and explicit[key] != produced_by[key]:
            # condition_dim and conditioning are properties of the DATASET,
            # recorded in its preprocessing.yaml, so "remove the key from
            # config.yaml" is not advice anyone can follow: the value is not in
            # config.yaml.
            if key in ("condition_dim", "conditioning"):
                raise ValueError(
                    f"This job's dataset was preprocessed with {key}: "
                    f"{explicit[key]}, but the checkpoint {checkpoint} was "
                    f"trained with {key}: {produced_by[key]}.\n"
                    "Both are conditional and they disagree, so the condition "
                    "vector does not mean the same thing on both sides: slot "
                    "i of this dataset's vector is not slot i of the one the "
                    "checkpoint was trained on, and nothing in the shapes "
                    "would reveal it.\n"
                    "Point resume_from at a checkpoint trained on a dataset "
                    "with the same conditioning, or drop resume_from. "
                    "Resuming from an UNCONDITIONAL checkpoint is supported "
                    "and is handled as a warm start."
                )
            raise ValueError(
                f"config.yaml sets {key}: {explicit[key]}, but the checkpoint "
                f"{checkpoint} was trained with {key}: {produced_by[key]}.\n"
                "Architecture keys come from the checkpoint. Remove the key "
                "from config.yaml."
            )
        params[key] = produced_by[key]

    params["conditional_warm_start"] = warm_start
    if warm_start:
        print(
            f"* Conditional warm start from the unconditional checkpoint "
            f"{checkpoint}.\n"
            f"  condition_dim {params['condition_dim']} and "
            f"condition_embedding_dim {params['condition_embedding_dim']} come "
            "from this dataset; every other architecture key comes from the "
            "checkpoint.\n"
            "  The condition encoder is initialized fresh, and the condition's "
            "two pathways into the model start at zero, so the model begins "
            "equivalent to the prior.",
            flush=True,
        )


def _resolve_device(params: dict) -> None:
    """
    Resolve `device` against what this machine actually has.

    One pattern for all three supported devices. A device name that is not one
    of the three is a typo, and that fails rather than silently running
    somewhere unintended.

    An accelerator that is asked for but absent falls back when run
    interactively, so the same job directory runs on a laptop and on a GPU node
    unchanged. Inside a SLURM allocation it does not fall back: see below.

    Two different situations, and conflating them is what broke every
    preprocess job on 2026-12-18. A job that DECLARED `slurm.gpus: 0` holds no
    GPU because it asked for none, so `cuda` becomes `cpu`. A job that asked for
    a GPU and cannot see one has a broken image, driver or partition, and that
    raises.
    """
    requested = params["device"]
    if requested not in ("cpu", "cuda", "mps"):
        raise ValueError(
            f"device: {requested} is not a device. Use one of: cpu, cuda, mps."
        )

    # THE DEVICE IS THE FIFTH THING `slurm.gpus` DECIDES. It already chooses the
    # partition, the account, the container image and whether `--nv` is emitted;
    # a job that asked SLURM for no GPU is on a CPU node by its own request, so
    # `cuda` there is unsatisfiable by construction rather than a broken node.
    # That distinction is the whole reason this is not the refusal below: the
    # refusal exists for a job that was ALLOCATED a GPU and cannot see it, which
    # means a bad image or a bad driver and must not be papered over.
    #
    # Without this, all nineteen `gpus: 0` jobs -- every preprocess job in the
    # repository -- inherited `device: cuda` from config/defaults.yaml, were sent
    # by that same key to the CPU partition, and died in `resolve()` before
    # reading one molecule. It surfaced on Arrhenius on 2026-12-18 and was
    # invisible before it: rendering runs on a login node where SLURM_JOB_ID is
    # unset, so all 231 scripts rendered while the interactive fallback quietly
    # downgraded the device, and the contradiction only became fatal inside an
    # allocation.
    #
    # Gated on SLURM_JOB_ID because `slurm.gpus` describes an allocation, and
    # outside one it describes nothing: on the laptop `cuda` keeps falling back
    # to MPS as before. Only `cuda` is rewritten, so an explicit `mps` or `cpu`
    # is left exactly as written.
    if (
        requested == "cuda"
        and os.environ.get("SLURM_JOB_ID")
        and params["slurm"]["gpus"] == 0
    ):
        params["device"] = "cpu"
        print(
            "* slurm.gpus is 0, so this job holds no GPU and runs on device "
            "'cpu'.",
            flush=True,
        )
        return

    available = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }
    if available[requested]:
        return

    # Inside a batch allocation the fallback is fatal. Interactively it is a
    # convenience -- a laptop with no CUDA still runs the job. Under SLURM it
    # is the opposite: the walltime was requested for a GPU, nothing is
    # watching stdout, and on aarch64 a CPU-only torch wheel reports
    # `cuda.is_available() == False` with no error of its own. Falling back
    # there spends the whole allocation on CPU and produces metrics that look
    # right, stamped with a device nobody reads. So crash instead.
    if os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError(
            f"device: {requested} was requested but is not available on this "
            f"node (SLURM_JOB_ID={os.environ['SLURM_JOB_ID']}).\n"
            "Refusing to fall back, because that would spend the allocation on "
            "the wrong device and still write plausible metrics.\n"
            "Check that the CUDA module is loaded and that torch was built for "
            'this architecture: `python -c "import torch; '
            'print(torch.__version__, torch.cuda.is_available())"`.\n'
            "To run on CPU deliberately, set device: cpu in the job config."
        )

    fallback = "mps" if available["mps"] else "cpu"
    params["device"] = fallback
    print(f"* {requested} not available; using device '{fallback}'.", flush=True)


# ---------------------------------------------------------------------------
# Feature vocabulary
# ---------------------------------------------------------------------------


# A split's molecule file is written in the format its corpus was read in, so
# the suffix is discovered rather than assumed. SMILES first, because that is
# what every corpus but the cages uses.
SPLIT_SUFFIXES = (".smi", ".sdf")


def split_file(split_dir: str, split: str) -> str:
    """
    The path of one split's molecule file, in whichever format it was written.

    Falls back to the `.smi` name when neither exists, because these paths are
    computed before a `preprocess` job has written anything and a SMILES corpus
    is the common case; a `preprocess` job on an SDF corpus writes the `.sdf`
    name itself and every later job then finds it here.
    """
    base = Path(split_dir) / split
    present = [
        base.with_suffix(suffix)
        for suffix in SPLIT_SUFFIXES
        if base.with_suffix(suffix).exists()
    ]
    if len(present) > 1:
        # Preferring one silently is the dangerous branch: the two files are
        # different corpora, `_guard_existing_split` compares only the split
        # seed and fractions and so admits re-preprocessing the same directory
        # from the other format, and every later job would then read a corpus
        # nobody chose. Which one is stale is not knowable here.
        raise ValueError(
            f"{split_dir} holds the '{split}' split in more than one format: "
            + ", ".join(path.name for path in present)
            + ".\nThese are different corpora and nothing here can tell which "
            "is current. Delete the stale one, or preprocess into a new "
            "dataset_dir."
        )
    if present:
        return str(present[0])
    return str(base.with_suffix(".smi"))


def scan_corpus_features(
    corpus_paths: list,
    use_explicit_H: bool,
    ignore_H: bool,
) -> tuple:
    """
    Scan corpus files for the feature vocabulary preprocessing needs.

    Reads SMILES and SDF corpora alike, through `parameters.load.molecules`;
    for a cage corpus this is where `Fe` enters `atom_types` and where
    `max_n_nodes` is measured over structures that never became SMILES.

    Returns the sorted element symbols, formal charges and implicit hydrogen
    counts present, and the 99th-percentile heavy-atom count. ``imp_H`` is
    empty when hydrogens are explicit or ignored. Missing paths are skipped.

    The 99th percentile rather than the maximum, and **the reason it gives is the
    pre-sparse-storage one**: a dense row was padded to `max_n_nodes` and the
    `edges` dataset grew with its square, so one outlier molecule set the size of
    every row. Sparse storage removed that on 2026-12-12 -- a row now costs what
    its own molecule costs -- and the percentile rule was retired on 2026-12-15 in
    favor of the maximum of the TASK corpus plus headroom, because a model capped
    below a task molecule cannot represent it at all. See AGENTS.md
    § "Hyperparameters".

    This value therefore survives as a fallback for a config that states no
    `max_n_nodes`, and **every experiment here states one** -- 75, 150 or 440 --
    so for the three priors it is computed and discarded. A stated cap always wins
    over the detected percentile, which is what makes a run reproducible when the
    corpus shifts. Molecules above the cap in use are dropped at splitting time
    and counted in `preprocessing.yaml`.
    """
    atom_types_set = set()
    formal_charge_set = set()
    imp_H_set = set()
    n_nodes: list = []

    for path in corpus_paths:
        if not os.path.exists(path):
            continue
        for mol in load.molecules(path, fast_scan=True):
            if mol is None:
                continue
            if use_explicit_H and not ignore_H:
                mol = AddHs(mol)
            n_nodes.append(mol.GetNumAtoms())
            for atom in mol.GetAtoms():
                atom_types_set.add(atom.GetSymbol())
                formal_charge_set.add(atom.GetFormalCharge())
                if not use_explicit_H and not ignore_H:
                    imp_H_set.add(atom.GetTotalNumHs())

    # Rounded up, so the cap includes the percentile molecule itself.
    percentile_99 = int(math.ceil(float(np.percentile(n_nodes, 99)))) if n_nodes else 0
    return (
        sorted(atom_types_set),
        sorted(formal_charge_set),
        sorted(imp_H_set),
        percentile_99,
    )


def get_feature_dimensions(parameters: dict) -> Tuple[int, int, int, int]:
    """Return the size of each node feature segment."""
    n_atom_types = len(parameters["atom_types"])
    n_formal_charge = len(parameters["formal_charge"])
    n_numh = int(not parameters["use_explicit_H"] and not parameters["ignore_H"]) * len(
        parameters["imp_H"]
    )
    n_chirality = int(parameters["use_chirality"]) * len(parameters["chirality"])
    return n_atom_types, n_formal_charge, n_numh, n_chirality


# Target size of one loader block in host RAM, and the largest row count worth
# reading at once. `block_size` is derived from the first and capped by the
# second whenever the config leaves it at 0.
#
# A block is read into host RAM by `BlockDataLoader.__iter__`; only the
# mini-batch is cast to float32 and moved to the device, so this budget is RAM
# and not VRAM. 1 GiB runs on a laptop beside the model, and 100,000 rows
# already amortizes the HDF5 read overhead many times over -- a larger block
# only delays the first batch.
BLOCK_BYTE_BUDGET = 1 << 30
BLOCK_MAX_ROWS = 100_000

# `GraphGenerator` counts nodes in int16 buffers, which it increments one atom
# at a time; `GraphGeneratorRL` inherits that buffer and that loop.
MAX_N_NODES_LIMIT = 32_767


def _sparse_row_bytes(params: dict, n_node_features: int) -> int:
    """
    Approximate host-RAM cost of one row of a preprocessed split.

    `nodes` is stored dense and so costs `max_n_nodes x n_node_features` bytes
    whatever the molecule; `edges` and the action probabilities are stored
    sparsely, so their cost follows the real bond count. Three bonds per atom is
    a generous allowance for a molecular graph -- the measured mean over the
    corpora in this project is nearer 1.1 -- and the action-probability vector
    is one-hot before deduplication, so a handful of entries covers it.
    """
    max_nodes = params["max_n_nodes"]
    nodes = max_nodes * n_node_features  # int8, dense
    edges = max_nodes * 3 * 6  # (i, j, bond_type) as three int16
    action_probs = 8 * 6  # int32 index + int16 count per entry
    offsets = 2 * 8  # one int64 offset per row, per ragged dataset
    # Dense float32 and per subgraph, so a wide condition dominates the row: an
    # ESM-2 embedding at 1,280 is 5 KB against the 4.5 KB of a 300-node `nodes`
    # row. Omitting it under-budgeted every conditional dataset's block.
    condition = params.get("condition_dim", 0) * 4
    return max(1, nodes + edges + action_probs + offsets + condition)


def _resolve_block_size(params: dict, n_node_features: int) -> None:
    """
    Derive `block_size` from the row size when the config leaves it at 0.

    A flat row count is either wasteful or fatal depending on `max_n_nodes`,
    because a row's cost grows with the declared maximum rather than with the
    molecule. Deriving it means the same job directory runs at any cap.

    Where it actually bites, recomputed 2026-12-15 at the three caps in use:
    100,000 rows is 0.24 GiB at 75 and 0.47 GiB at 150, both under the budget,
    so those two are capped by BLOCK_MAX_ROWS and the derivation changes
    nothing; at the cage cap of 440 the budget allows 73,624 rows, so that is
    the one program whose block the derivation actually sizes. The figures this
    replaces -- a 14 GB block at 108 nodes, 60 GB at 400 -- were dense-era and
    named caps no program uses; under sparse storage 100,000 rows at the cage
    cap is 1.36 GiB rather than 60 GB, so the OOM this guard was written against
    is no longer the failure mode and the budget is a RAM courtesy rather than a
    rescue.

    An explicit value is honored, because a machine with more RAM than this
    budget assumes is a legitimate reason to raise it. The implied size is
    printed either way, so the choice is in the job log rather than inferred
    from a crash.
    """
    row_bytes = _sparse_row_bytes(params, n_node_features)

    if params["block_size"] == 0:
        derived = BLOCK_BYTE_BUDGET // row_bytes
        params["block_size"] = max(params["batch_size"], min(derived, BLOCK_MAX_ROWS))

    if params["block_size"] < params["batch_size"]:
        raise ValueError(
            f"block_size: {params['block_size']} is below batch_size: "
            f"{params['batch_size']}. A block is sliced into mini-batches, so it "
            "cannot be smaller than one.\n"
            "Set block_size: 0 to derive it from the row size."
        )

    implied = params["block_size"] * row_bytes
    print(
        f"* block_size {params['block_size']} rows "
        f"(~{implied / (1 << 30):.2f} GiB per block in host RAM, "
        f"at ~{row_bytes} B per row for max_n_nodes {params['max_n_nodes']}).",
        flush=True,
    )


# Elements a DATIVE bond points AT.
#
# The stored edge tensor is symmetric, so a dative bond's DIRECTION is not in
# the graph, and `graph_to_mol` has to restore it. It does so by pointing the
# bond at the metal, which in the coordination chemistry this supports is always
# the acceptor: a ligand donor atom gives a lone pair to a metal center. When a
# dative bond joins two atoms that are both or neither in this set the direction
# genuinely is not recoverable, and reconstruction raises rather than guessing.
#
# The same ten elements as `CAGE_METALS` in `scripts/cage-create-dataset.py`,
# which is where dative bonds are inferred from 3D coordinates in the first
# place. The two lists have to agree: a metal the builder bonds and this set
# omits produces a corpus that cannot be reconstructed.
DATIVE_ACCEPTORS = frozenset(
    {"Fe", "Co", "Ni", "Zn", "Cu", "Mn", "Ru", "Pd", "Pt", "Ga"}
)


def get_tensor_dimensions(
    n_atom_types: int,
    n_formal_charge: int,
    n_num_h: int,
    n_chirality: int,
    n_node_features: int,
    n_edge_features: int,
    parameters: dict,
) -> Tuple[list, list, list, list, int]:
    """
    Return the shapes of the molecular graph tensors.

    Each return value is a list of dimension sizes, except ``dim_f_term``.
    """
    max_nodes = parameters["max_n_nodes"]

    dim_f_add = [max_nodes, n_atom_types, n_formal_charge]
    if not parameters["use_explicit_H"] and not parameters["ignore_H"]:
        dim_f_add.append(n_num_h)
    if parameters["use_chirality"]:
        dim_f_add.append(n_chirality)
    dim_f_add.append(n_edge_features)

    return (
        [max_nodes, n_node_features],
        [max_nodes, max_nodes, n_edge_features],
        dim_f_add,
        [max_nodes, n_edge_features],
        1,
    )


# ---------------------------------------------------------------------------
# Derived constants
# ---------------------------------------------------------------------------


def _load_dataset_features(params: dict) -> None:
    """Read the feature vocabulary written by the dataset's preprocessing job."""
    source = Path(params["split_dir"]) / "preprocessing.yaml"
    if not source.exists():
        raise ValueError(
            f"{source} is missing. Run a preprocess job on "
            f"{params['dataset_dir']} with split_type: "
            f"{params['split_type']} before training or sampling from it."
        )
    recorded = _read_yaml(source)
    requested_max = int(params.get("max_n_nodes") or 0)
    for key in FEATURE_KEYS:
        if key in recorded:
            params[key] = recorded[key]
    # On-the-fly zero-padding: a job may declare a LARGER `max_n_nodes` than the
    # dataset was preprocessed with (for example, training a 150- or 440-node
    # prior on ZINC250k preprocessed once at 75). `HDFDataset` zero-pads nodes,
    # edges, and action-probability indices during mini-batch densification.
    # Declaring a SMALLER cap than the preprocessed HDF5 is refused loudly.
    dataset_max = int(params["max_n_nodes"])
    if requested_max:
        if requested_max < dataset_max:
            raise ValueError(
                f"max_n_nodes: {requested_max} is smaller than the "
                f"preprocessed dataset's max_n_nodes ({dataset_max}) at "
                f"{source}.\n"
                "HDFDataset can zero-pad upward on the fly, but cannot "
                "truncate graphs stored at a larger cap."
            )
        if requested_max > dataset_max:
            params["max_n_nodes"] = requested_max


def _detect_features(params: dict) -> None:
    """
    Scan the corpus a preprocessing job is about to decompose.

    Either format; `sdf_file` is checked alongside `smiles_file` because a
    corpus read only as a connection table would otherwise be scanned as though
    it were not there, and every vocabulary came back empty -- no atom types, no
    formal charges -- which preprocessing then fails on far from the cause.
    """
    split_dir = Path(params["split_dir"])
    source = params["smiles_file"] or params["sdf_file"]

    # In the splitting case the split files do not exist yet.
    if source and Path(source).exists():
        smi_paths = [str(source)]
    else:
        smi_paths = [split_file(split_dir, name) for name in ("train", "valid", "test")]

    # Scanning the task corpora as well gives a transfer-learning chain one
    # shared vocabulary, so the prior's checkpoint fits every corpus it will be
    # fine-tuned onto.
    #
    # A LIST since 2026-12-15, because one prior now serves several programs: the
    # small ZINC250k prior transfers onto the glue corpus, Batt-SLM and the
    # surfactants, and its vocabulary has to be the union of all four or the
    # checkpoint cannot load into two of the three task models. A single string
    # is still accepted and is the common case.
    extra = params["extra_dataset"]
    for entry in [extra] if isinstance(extra, (str, Path)) else (extra or []):
        if not entry:
            continue
        extra_path = Path(entry)
        if extra_path.is_file():
            smi_paths.append(str(extra_path))
        elif extra_path.is_dir():
            smi_paths += [
                path
                for path in (
                    split_file(extra_path, name) for name in ("train", "valid", "test")
                )
                if os.path.exists(path)
            ]
        else:
            raise ValueError(f"extra_dataset entry {entry} does not exist.")

    detected = dict(
        zip(
            ("atom_types", "formal_charge", "imp_H", "max_n_nodes"),
            scan_corpus_features(
                smi_paths, params["use_explicit_H"], params["ignore_H"]
            ),
        )
    )
    if params["use_explicit_H"] or params["ignore_H"]:
        del detected["imp_H"]

    if params["auto_detect_features"]:
        # max_n_nodes is the exception to auto-detection winning: it is a
        # recorded decision about the dataset, not an observation of it, and it
        # sets the width of every stored tensor. A config that states it keeps
        # it, so a run is reproducible when the detected percentile shifts.
        stated_max_n_nodes = params.get("max_n_nodes") or 0
        params.update(detected)
        if stated_max_n_nodes:
            params["max_n_nodes"] = stated_max_n_nodes
    else:
        # Any field left empty is still detected; the rest come from the config.
        for key, value in detected.items():
            if not params.get(key):
                params[key] = value

    if params["use_chirality"] and not params["chirality"]:
        params["chirality"] = ["None", "R", "S"]

    for key in ("atom_types", "formal_charge", "imp_H", "max_n_nodes"):
        if key in detected:
            print(f"  {key:<14}: {params[key]}", flush=True)


# The dataset properties that set the model's parameter shapes. A checkpoint
# trained with a different value for any of them cannot be loaded into a model
# built from this dataset.
#
# `max_n_nodes` is deliberately NOT in this tuple: `ActionProbReadout` is
# node-equivariant (weights are shared across node slots and padding slots are
# masked before softmax), so no learned parameter depends on `max_n_nodes` and
# a checkpoint trained at one cap (e.g. ZINC250k at 75) transfers directly to a
# dataset padded to a larger cap (e.g. 150 for PROTACs or 440 for cages).
# `max_n_nodes` stays in `FEATURE_KEYS` and `Workflow.SPLIT_IDENTITY_KEYS`
# because it still defines the HDF5 tensor padding and size-cap filtering.
SHAPE_KEYS = (
    "atom_types",
    "formal_charge",
    "imp_H",
    "chirality",
    "use_chirality",
    "use_aromatic_bonds",
    "use_dative_bonds",
    "use_explicit_H",
    "ignore_H",
)


def _check_dataset_features_match_checkpoint(params: dict) -> None:
    """
    The dataset's feature vocabulary must be the checkpoint's.

    These come from the dataset's `preprocessing.yaml` rather than from any
    config layer, so `_apply_checkpoint_architecture` never sees them: it
    compares only keys a config layer set explicitly, and nobody sets
    `atom_types` by hand. The result was a check that reads correctly and is
    dead on the path every real job takes.

    Both failure modes are bad and one of them is silent. Different widths
    crash inside `load_state_dict` with a shape mismatch several frames from
    the cause, which the tutorials describe as something to debug after the
    fact. Equal widths with a different ORDER do not crash at all: the model
    loads, every atom is read as a different element than it is, and the job
    produces molecules and metrics that look entirely normal.

    `max_n_nodes` is included because every stored tensor is padded to it, so
    a checkpoint trained at 108 fed graphs padded to 54 is reading a different
    tensor layout.
    """
    checkpoint = params.get("pretrained_model_path") or params.get("resume_from")
    if not checkpoint:
        return
    source = checkpoint_config_path(checkpoint)
    if not source.exists():
        return
    trained_with = _read_yaml(source)

    differences = []
    for key in SHAPE_KEYS:
        if key not in trained_with or key not in params:
            continue
        theirs, ours = trained_with[key], params[key]
        if theirs == ours:
            continue
        same_size = (
            isinstance(theirs, list)
            and isinstance(ours, list)
            and sorted(map(str, theirs)) == sorted(map(str, ours))
        )
        note = " (SAME VALUES, DIFFERENT ORDER)" if same_size else ""
        differences.append(f"  {key}: dataset {ours!r} vs checkpoint {theirs!r}{note}")
    if not differences:
        return

    raise ValueError(
        f"The dataset at {params['dataset_dir']} was preprocessed with a "
        f"different feature vocabulary than the checkpoint {checkpoint} was "
        "trained with:\n"
        + "\n".join(differences)
        + "\n\nThese set the model's tensor widths, so loading proceeds only "
        "by accident. Where the widths differ it crashes inside "
        "load_state_dict; where they match but the order differs it does not "
        "crash at all and every atom is read as a different element.\n"
        "Preprocess this dataset with `extra_dataset` pointing at the "
        "checkpoint's dataset, which gives the pair one shared vocabulary, or "
        "load a checkpoint trained on this dataset."
    )


def _check_dataset_mapping_matches_checkpoint(params: dict) -> None:
    """
    The dataset's class-to-index mapping must be the checkpoint's.

    `conditioning.properties` is the mapping: the condition vector is built
    positionally from those columns at preprocessing time and each slot is
    labeled from the same list at generation time. A permuted list therefore
    conditions on one class, reports it as another, and writes a byte-identical
    HDF5 -- there is no shape, no count and no checksum that differs.

    `resolve` already compares a `conditioning` set in a config layer against
    the checkpoint's. This is the other half: the mapping a job inherits from
    its dataset's `preprocessing.yaml` never passed through that comparison,
    and inheriting it is the normal case.
    """
    checkpoint = params.get("pretrained_model_path") or params.get("resume_from")
    if not checkpoint or not params.get("condition_dim"):
        return
    source = checkpoint_config_path(checkpoint)
    if not source.exists():
        return
    trained_with = _read_yaml(source)

    dataset_mapping = list((params.get("conditioning") or {}).get("properties") or [])
    checkpoint_mapping = list(
        (trained_with.get("conditioning") or {}).get("properties") or []
    )
    if not checkpoint_mapping or dataset_mapping == checkpoint_mapping:
        return
    # The same list is the class panel for a categorical condition and the
    # property order for a continuous one, so the message says which.
    kind = "class" if params.get("condition_classes") else "property"
    reordering = (
        f" They are the same {kind}es in a different order, which is the "
        f"dangerous case: every per-{kind} number would be attributed to the "
        f"wrong {kind} and nothing would look wrong."
        if sorted(dataset_mapping) == sorted(checkpoint_mapping)
        else ""
    )
    raise ValueError(
        f"The dataset at {params['dataset_dir']} was preprocessed with the "
        f"{kind} order {dataset_mapping}, and the checkpoint {checkpoint} was "
        f"trained with {checkpoint_mapping}.{reordering}\n"
        f"The mapping is positional: slot i of the condition vector is {kind} "
        "i of this list, in both places, so a transposed declaration "
        "conditions on one and reports it as another while writing a "
        "byte-identical HDF5. Preprocess the dataset with the checkpoint's "
        "order, or load a checkpoint trained on this one."
    )


def _set_conditional_warm_start(params: dict) -> None:
    """
    Record whether this job loads an unconditional checkpoint into a
    conditional model, which `util.load_saved_model` needs to know.

    Set here rather than in `_apply_checkpoint_architecture`, where the guard
    itself lives, because `condition_dim` is a property of the DATASET: a job
    that inherits it from `preprocessing.yaml` has no such key in any config
    layer, so the value is only certain once `_load_dataset_features` has run.
    The guard had to relax in the other place and the flag has to be set here,
    and reading it from the wrong one would silently mean "strict load" for
    exactly the jobs that inherit their conditioning, which is the normal case.
    """
    checkpoint = params.get("pretrained_model_path") or params.get("resume_from")
    if not checkpoint or not params.get("condition_dim"):
        params["conditional_warm_start"] = False
        return
    source = checkpoint_config_path(checkpoint)
    if not source.exists():
        params["conditional_warm_start"] = False
        return
    params["conditional_warm_start"] = not _read_yaml(source).get("condition_dim")


def _check_requested_classes_exist(params: dict) -> None:
    """
    Every class named in `sample_conditions` must be in the panel.

    A name that is not in the panel was silently dropped, because the condition
    vector is built by walking the panel and looking each name up: a typo, or a
    class from a different dataset, produced a vector of zeros in that slot and
    a job that reported results for a class it never asked for.
    """
    requested = params.get("sample_conditions")
    if not isinstance(requested, dict):
        # `all_classes` is a sentinel resolved against the panel itself.
        return
    panel = list((params.get("conditioning") or {}).get("properties") or [])
    if not panel:
        return
    unknown = [name for name in requested if name not in panel]
    if unknown:
        raise ValueError(
            f"sample_conditions names {unknown}, which the model was not "
            f"conditioned on.\nThis dataset's classes are: {panel}.\n"
            "A name outside the panel was dropped silently, leaving that slot "
            "at zero and the run reporting a class it never requested."
        )


def derive(params: dict) -> namedtuple:
    """Add the feature vocabulary and tensor shapes, and freeze the result."""
    params = dict(params)

    # `resolve` sets this, but `derive` is also called directly with a params
    # dict, and every split-level path below is built from it.
    params.setdefault("split_dir", str(split_dir_for(params)))

    # The RL schedule has its own config keys, and `_validate` rejects the
    # supervised ones on a goal_directed job. They are mapped onto the internal
    # schedule here, once, rather than at each of the ten places the training
    # loop reads them: the config surface is `rl_*` and the loop is unchanged.
    if params["job_type"] == "goal_directed":
        params["epochs"] = params["rl_steps"]
        params["sample_every"] = params["rl_eval_every"]
        if params.get("rl_batch_size"):
            params["batch_size"] = params["rl_batch_size"]

    if params["job_type"] == "preprocess":
        _detect_features(params)
    else:
        # condition_dim is a property of the dataset, so whether a job can be
        # conditional is only knowable once the dataset has been read.
        _load_dataset_features(params)
        if params["job_type"] == "conditional" and params["condition_dim"] <= 0:
            raise ValueError(
                f"job_type: conditional, but {params['dataset_dir']} was "
                "preprocessed with condition_dim: 0, so its HDF5 carries no "
                "condition_vector. Preprocess a tab-separated file with "
                "property columns instead."
            )
        if params["job_type"] in ("unconditional", "transfer") and params["condition_dim"] > 0:
            raise ValueError(
                f"job_type: {params['job_type']}, but {params['dataset_dir']} was "
                f"preprocessed with condition_dim: {params['condition_dim']}. "
                "Use job_type: conditional, or an unconditional dataset."
            )
        _check_dataset_features_match_checkpoint(params)
        _check_dataset_mapping_matches_checkpoint(params)
        _check_requested_classes_exist(params)
        _set_conditional_warm_start(params)

    bondtype_to_int = {BondType.SINGLE: 0, BondType.DOUBLE: 1, BondType.TRIPLE: 2}
    if params["use_aromatic_bonds"]:
        bondtype_to_int[BondType.AROMATIC] = 3
    if params["use_dative_bonds"]:
        # Indexed by position so this stays stable whether or not aromatic bonds
        # are on: DATIVE is 4 with them and 3 without, and 3 is the default.
        #
        # `use_dative_bonds` and `use_aromatic_bonds` were mutually constrained
        # until 2026-12-15 -- dative required aromatic, on the grounds that
        # kekulizing a metal complex fails on the aromatic rings bound to its
        # metals. That guard is gone: the failure it predicted did not
        # reproduce on any realistic cage motif under RDKit 2026.09.1, and
        # requiring aromatic bonds for dative ones made a five-feature cage
        # checkpoint structurally unable to resume from a four-feature prior,
        # which is the whole shape of the program now.
        bondtype_to_int[BondType.DATIVE] = len(bondtype_to_int)
    n_edge_features = len(bondtype_to_int)

    n_atom_types, n_formal_charge, n_imp_H, n_chirality = get_feature_dimensions(params)
    n_node_features = n_atom_types + n_formal_charge + n_imp_H + n_chirality
    dim_nodes, dim_edges, dim_f_add, dim_f_conn, dim_f_term = get_tensor_dimensions(
        n_atom_types,
        n_formal_charge,
        n_imp_H,
        n_chirality,
        n_node_features,
        n_edge_features,
        params,
    )

    if params["max_n_nodes"] > MAX_N_NODES_LIMIT:
        raise ValueError(
            f"max_n_nodes: {params['max_n_nodes']} exceeds the "
            f"{MAX_N_NODES_LIMIT} that the generators' int16 node-count buffers "
            "can hold.\n"
            "`GraphGenerator._add_nodes` increments that counter one atom at "
            "a time; past the limit it wraps negative and every later add "
            "action is discarded as invalid, with no error. Widen the dtype in "
            "`_allocate_likelihood_tensors`' siblings in `allocate_graph_tensors` "
            "and in `initialize_graph_batch` first."
        )

    _resolve_block_size(params, n_node_features)

    if params["condition_embedding_dim"] == 0:
        params["condition_embedding_dim"] = params["hidden_node_features"]

    job_dir = Path(params["job_dir"])
    derived = {
        "big_negative": -1e6,
        "big_positive": 1e6,
        "bondtype_to_int": bondtype_to_int,
        "dative_acceptors": DATIVE_ACCEPTORS,
        "int_to_bondtype": {v: k for k, v in bondtype_to_int.items()},
        "n_edge_features": n_edge_features,
        "n_atom_types": n_atom_types,
        "n_formal_charge": n_formal_charge,
        "n_imp_H": n_imp_H,
        "n_chirality": n_chirality,
        "n_node_features": n_node_features,
        "dim_nodes": dim_nodes,
        "dim_edges": dim_edges,
        "dim_f_add": dim_f_add,
        "dim_f_conn": dim_f_conn,
        "dim_f_term": dim_f_term,
        "dim_action_probs": [int(np.prod(dim_f_add)) + int(np.prod(dim_f_conn)) + 1],
        "len_f_add": int(np.prod(dim_f_add)),
        "len_f_add_per_node": int(np.prod(dim_f_add[1:])),
        "len_f_conn": int(np.prod(dim_f_conn)),
        "len_f_conn_per_node": int(np.prod(dim_f_conn[1:])),
        "results_dir": str(job_dir / "results") + "/",
        "checkpoints_dir": str(job_dir / "checkpoints") + "/",
        "logs_dir": str(job_dir / "logs") + "/",
        "tensorboard_dir": str(job_dir / "logs" / "tensorboard") + "/",
        "training_set": split_file(params["split_dir"], "train"),
        # Every corpus the model has seen, for novelty and near_duplicate_rate.
        "novelty_reference_sets": novelty_reference_sets(params),
        "validation_set": split_file(params["split_dir"], "valid"),
        "test_set": split_file(params["split_dir"], "test"),
    }
    derived.update(params)
    derived["job_dir"] = str(job_dir) + "/"
    derived["dataset_dir"] = str(Path(params["dataset_dir"])) + "/"
    derived["split_dir"] = str(Path(params["split_dir"])) + "/"

    Constants = namedtuple("CONSTANTS", sorted(derived))
    _Constants._resolved = Constants(**derived)
    return _Constants._resolved
