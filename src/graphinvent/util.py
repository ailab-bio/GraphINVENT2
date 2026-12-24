"""
Contains various miscellaneous useful functions.
"""

import ast
import csv
import datetime
import os
import pickle
import re
import signal
import subprocess
import sys
from collections import namedtuple
from pathlib import Path
from typing import Iterator, Tuple, Union
from warnings import filterwarnings

import matplotlib

matplotlib.use("Agg")
import numpy as np
import rdkit
import torch
import yaml
from parameters.config import constants
from rdkit import RDLogger
from rdkit.Chem import MolToSmiles
from torch.utils.tensorboard import SummaryWriter


def get_feature_vector_indices(vocabulary: namedtuple = None) -> list:
    """
    Gets the indices of the different segments of the feature vector. The
    indices are analogous to the lengths of the various segments.

    Args:
    ----
        vocabulary (namedtuple) : The constants whose feature widths to use.
            Defaults to the resolved global, which is what every production
            caller wants.

    Returns:
    -------
        idc (list) : Contains the indices of the different one-hot encoded
          segments used in the feature vector representations of nodes in
          `MolecularGraph`s. These segments are, in order, atom type, formal
          charge, number of implicit Hs, and chirality.

    The parameter exists because this read the module-level `constants`
    unconditionally, which made a `MolecularGraph` built with its own
    `constants` argument silently use a different vocabulary for this one
    computation. The segment offsets it returns are what
    `get_nonzero_feature_indices` subtracts to locate an atom's type, charge and
    hydrogen count, so a mismatch does not raise -- it writes the action
    probabilities at the wrong offsets and corrupts the training target. In
    production there is one global and the two always agreed, so nothing ever
    showed; it also made `PreprocessingGraph` impossible to exercise in
    isolation, and no test reached this path until one did.
    """
    vocabulary = vocabulary if vocabulary is not None else constants
    idc = [vocabulary.n_atom_types, vocabulary.n_formal_charge]

    # indices corresponding to implicit H's and chirality are optional (below)
    if not vocabulary.use_explicit_H and not vocabulary.ignore_H:
        idc.append(vocabulary.n_imp_H)

    if vocabulary.use_chirality:
        idc.append(vocabulary.n_chirality)

    return np.cumsum(idc).tolist()


def _checkpoint_epoch() -> int:
    """
    Epoch number of the checkpoint being sampled.

    Taken from the `model_restart_<N>.pth` filename.
    """
    match = re.search(r"model_restart_(\d+)\.pth", constants.pretrained_model_path)
    return int(match.group(1)) if match else 0


def get_last_epoch() -> str:
    """
    Gets previous training epoch by reading it from the "convergence.log" file.

    Returns:
    -------
        epoch_key (str) : A string that indicates the final epoch written to
          "convergence.log".
    """

    convergence_path = constants.logs_dir + "convergence.log"

    if constants.job_type == "goal_directed":
        # RL logs use "Step N" labels; extract just "Step N"
        try:
            epoch_key_tmp, _, _ = read_row(path=convergence_path, row=-1, col=(0, 1, 2))
            epoch_key = " ".join(epoch_key_tmp.split()[:2])
        except (ValueError, IndexError):
            epoch_key = "Step init"
    else:
        # All supervised jobs (pretrain, transfer, generate, test) use "Epoch N"
        try:
            epoch_key, _, _ = read_row(path=convergence_path, row=-1, col=(0, 1, 2))
        except (ValueError, FileNotFoundError):
            epoch_key = "Epoch 1"

        if constants.job_type == "generate":
            mode = "EVAL" if constants.sample_mode == "evaluate" else "GEN"
            epoch_key = f"Epoch {mode}{_checkpoint_epoch()}"

    return epoch_key


def get_restart_epoch() -> Union[int, str]:
    """
    Gets the restart epoch e.g. epoch for the last saved model state
    (`model_restart.pth`). Returns zero if called outside of a
    restart job.

    Returns:
    -------
        epoch (int or str) :
    """
    if constants.job_type == "goal_directed" and constants.restart:
        # RL restart: find the last saved step from score.log.
        ft_log_path = constants.logs_dir + "score.log"
        if not Path(ft_log_path).exists():
            raise FileNotFoundError(
                f"RL restart requires '{ft_log_path}' but the file was not found. "
                "Cannot determine the last completed RL step."
            )
        with open(ft_log_path, "r") as _f:
            _rows = [r for r in csv.reader(_f) if r]
        epoch = None
        for _row in reversed(_rows[1:]):  # skip header row
            try:
                epoch = int(_row[0].strip()[5:])  # "Step 10" → 10
                break
            except (ValueError, IndexError):
                continue
        if epoch is None:
            raise RuntimeError(
                f"Could not determine the last RL step from '{ft_log_path}'. "
                "The file may be empty or corrupted."
            )
    elif constants.job_type == "goal_directed":
        # The checkpoint's epoch number means nothing for RL step counting.
        epoch = 0
    elif constants.restart or (
        constants.job_type == "generate" and constants.sample_mode == "evaluate"
    ):
        # Supervised restart or test: the last epoch is the highest checkpoint
        # on disk. This used to parse generation.log, which was the wrong
        # source twice over: that file is written only on evaluation epochs, so
        # its last row need not correspond to a checkpoint, and it recorded the
        # first generation batch only. Asking the checkpoints guarantees that
        # `model_restart_<epoch>.pth` exists, which is the thing the caller is
        # about to load.
        checkpoints = sorted(
            (
                int(match.group(1))
                for path in Path(constants.checkpoints_dir).glob("model_restart_*.pth")
                if (match := re.search(r"model_restart_(\d+)\.pth", path.name))
            )
        )
        if not checkpoints:
            raise FileNotFoundError(
                f"Restart requires a checkpoint in '{constants.checkpoints_dir}' "
                "and none matching model_restart_<epoch>.pth was found. "
                "Set restart=false to start a fresh run."
            )
        epoch = checkpoints[-1]
    else:
        epoch = 0

    return epoch


def load_training_set_properties(csv_path: str) -> dict:
    """
    Loads training set properties from CSV and returns them as a dictionary.

    Args:
        csv_path: Path to the semicolon-delimited CSV file.

    Returns:
        properties: Training set properties, with tuple keys and
                    `torch.Tensor` values where applicable.
    """
    print("* Loading training set properties.", flush=True)

    with open(csv_path, "r") as csv_file:
        reader = csv.reader(csv_file, delimiter=";")
        csv_dict = dict(reader)

    properties: dict = {}
    for key, value in csv_dict.items():
        parsed_key = ast.literal_eval(key)
        if isinstance(parsed_key, (list, tuple)) and len(parsed_key) > 1:
            tuple_key = (str(parsed_key[0]), str(parsed_key[1]))
        else:
            tuple_key = parsed_key

        try:
            parsed_value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            # Fallback for NumPy 2.0 repr like "[np.float64(0.0), np.float64(1.0)]"
            # Strip np.typeN(...) wrappers so literal_eval can handle the value.
            cleaned = re.sub(r"np\.\w+\(([^)]*)\)", r"\1", value)
            try:
                parsed_value = ast.literal_eval(cleaned)
            except (ValueError, SyntaxError):
                parsed_value = value

        if isinstance(parsed_value, list):
            parsed_value = torch.Tensor(parsed_value)

        properties[tuple_key] = parsed_value

    return properties


def normalize(list_of_nums: list) -> list:
    """
    Normalizes a list of numbers. Returns the list unchanged if the sum is zero.

    Args:
        list_of_nums: Numeric list or array to normalize.

    Returns:
        Normalized version of `list_of_nums`, or the original if the sum is zero.
    """
    total = sum(list_of_nums)
    if total == 0:
        return list_of_nums
    return list_of_nums / total


def one_hot_encode(x: Union[str, int], allowable_set: list) -> Iterator[int]:
    """
    Returns a one-hot encoding of `x` over `allowable_set`.

    Yields a sequence of ints (0 or 1) of length ``len(allowable_set)``, where
    the position corresponding to `x` is 1 and all others are 0.

    Args:
        x:              The value to encode.  Must be an element of `allowable_set`.
        allowable_set:  The ordered list of all possible values.

    Returns:
        Generator of ints representing the one-hot vector.

    Raises:
        ValueError: If `x` is not in `allowable_set`.
    """
    if x not in set(allowable_set):  # use set for speedup over list
        # The remediation this message gives has to be the one that works. It
        # used to say "add it to the allowable set in either `features.py` or
        # your submission script (`submit.py`)": there is no `features.py`
        # anywhere in this repository, and `submit.py` takes one job directory
        # and a flag. The feature vocabulary is DERIVED, by scanning the corpus
        # during `preprocess` and recording the result in the split's
        # `preprocessing.yaml`, and every later job reads it from there -- or,
        # when resuming or transferring, from the checkpoint, which locks it.
        # So the only paths that reach this are a corpus carrying a value the
        # recorded vocabulary does not, which is what a transfer pair does when
        # the task corpus has an element the base corpus lacked.
        raise ValueError(
            f"{x!r} is not in the recorded feature vocabulary "
            f"{list(allowable_set)}.\n"
            "That vocabulary is derived from the corpus by `preprocess` and "
            "recorded in the split's `preprocessing.yaml`; a job that resumes "
            "or transfers reads it from the checkpoint instead, where it is "
            "fixed by the architecture.\n"
            "So this corpus carries something the vocabulary does not. Either "
            "preprocess this corpus into its own `dataset_dir`, or drop the "
            "offending molecules -- the vocabulary of an existing checkpoint "
            "cannot be widened without retraining it."
        )
    one_hot_generator = (int(x == s) for s in allowable_set)
    return one_hot_generator


def read_last_molecule_idx(restart_file_path: str) -> Tuple[int, int]:
    """
    Reads the index of the last preprocessed molecule from a file called
    "index.restart" located in the same directory as the data. Also returns the
    dataset size thus far.

    Args:
    ----
        restart_file_path (str) : Path to the index restart file.

    Returns:
    -------
        Tuple[int, int] : The first integer is the index of the last preprocessed
                          molecule and the second integer is the dataset size.
    """
    with open(restart_file_path + "index.restart", "r") as txt_file:
        last_molecule_idx = np.genfromtxt(txt_file, delimiter=",")
    return int(last_molecule_idx[0]), int(last_molecule_idx[1])


def read_row(path: str, row: int, col: int) -> np.ndarray:
    """
    Reads a row from CSV file. Returns it as a `numpy.ndarray`. Removes "NA"
    missing values from the column before returning.

    Args:
    ----
        path (str) : Path to CSV file.
        row (int)  : Row to read.
        col (int)  : Column to read.

    Returns:
        np.ndarray : Desired row from the file.
    """
    with open(path, "r") as csv_file:
        # ndmin=2 keeps a single-data-row CSV two-dimensional.  Without it
        # genfromtxt returns a 1-D array and the indexing below silently returns
        # a COLUMN instead of a row, so `get_last_epoch` raised and was swallowed
        # into a wrong-but-plausible "Epoch 1" for the rest of the run.
        data = np.genfromtxt(
            csv_file, dtype=str, delimiter=",", skip_header=1, usecols=col, ndmin=2
        )
    data = np.atleast_2d(np.array(data))
    return data[row]


def suppress_warnings() -> None:
    """
    Suppresses unimportant warnings for a cleaner readout.
    """
    RDLogger.logger().setLevel(RDLogger.CRITICAL)
    filterwarnings(action="ignore", category=UserWarning)
    filterwarnings(action="ignore", category=FutureWarning)
    # could instead suppress all warnings with:
    # `filterwarnings(action="ignore")`
    # but choosing not to do this


_stop_signal: list = []


def install_stop_on_signal() -> None:
    """
    Ask the training loops to checkpoint and exit on SIGTERM or SIGUSR1.

    SLURM sends SIGTERM when a job is canceled or hits its walltime, and
    ``--signal=USR1@<seconds>`` in the batch script sends SIGUSR1 that many
    seconds before the walltime. Python's default for both is to die on the
    spot, so a job killed at 99% of a 24-hour allocation left whatever the last
    `sample_every` or milestone checkpoint happened to be and nothing else --
    no final agent, no `metrics.json`, and for a budget-capped campaign no
    record of the spend, since all of those are written after the loop.

    AGENTS.md's walltimes are CPU extrapolations applied to GPU runs, so being
    wrong about one is expected rather than exceptional; this makes being wrong
    cost the time since the last step instead of the whole allocation.

    The handler only sets a flag. Checkpointing from inside a signal handler
    would run `torch.save` at an arbitrary point in the step -- mid-backward,
    or mid-write of another checkpoint -- so the loops test the flag at their
    own step boundary, where the model and the optimizer agree.
    """

    def request_stop(signum: int, _frame) -> None:
        if not _stop_signal:
            _stop_signal.append(signum)
            print(
                f"\n* {signal.Signals(signum).name} received. Finishing the "
                "current step, then checkpointing and writing results. Send it "
                "again to abort immediately.",
                flush=True,
            )
        else:
            # A second signal means whoever sent it wants the process gone.
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, request_stop)


def stop_requested() -> bool:
    """Whether a stop signal has arrived since `install_stop_on_signal`."""
    return bool(_stop_signal)


def stop_signal_name() -> str:
    """The name of the signal that asked for the stop, for the log line."""
    return signal.Signals(_stop_signal[0]).name if _stop_signal else "none"


def apply_chirality(molecule: "rdkit.Chem.Mol", desired_cip: dict) -> None:
    """
    Restore R/S stereochemistry recorded while decoding atom features.

    A CIP code depends on the neighbor ordering and on the configurations of
    coupled stereocenters, so it cannot be written directly onto an isolated
    atom. Each desired center is initialized to ``CHI_TETRAHEDRAL_CW``, CIP
    codes are assigned, and mismatched centers are flipped iteratively until
    every center matches or no further flips occur (handling interdependent
    stereocenters where flipping one center changes a neighbor's CIP priority).

    Shared by ``MolecularGraph.graph_to_mol`` and ``GraphGenerator.graph_to_graph``
    so there is one implementation rather than two that can drift.
    """
    from rdkit.Chem import ChiralType

    centers = {
        idx: code
        for idx, code in desired_cip.items()
        if code in ("R", "S") and idx < molecule.GetNumAtoms()
    }
    if not centers:
        return

    try:
        rdkit.Chem.SanitizeMol(molecule)
    except (ValueError, RuntimeError):
        return  # too malformed for stereochemistry to be meaningful

    for idx in centers:
        molecule.GetAtomWithIdx(idx).SetChiralTag(ChiralType.CHI_TETRAHEDRAL_CW)
    rdkit.Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)

    max_passes = min(len(centers) + 2, 10)
    for _ in range(max_passes):
        flipped = False
        for idx, code in centers.items():
            atom = molecule.GetAtomWithIdx(idx)
            if atom.GetPropsAsDict().get("_CIPCode") != code:
                current = atom.GetChiralTag()
                atom.SetChiralTag(
                    ChiralType.CHI_TETRAHEDRAL_CCW
                    if current == ChiralType.CHI_TETRAHEDRAL_CW
                    else ChiralType.CHI_TETRAHEDRAL_CW
                )
                flipped = True
        if not flipped:
            break
        rdkit.Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)


def orient_dative_bond(
    molecule: "rdkit.Chem.Mol", begin: int, end: int, acceptors: frozenset
) -> Union[Tuple[int, int], None]:
    """
    Point a dative bond from the donor at the metal, or report that it cannot be.

    A dative bond is DIRECTIONAL and the stored edge tensor is not: it is
    symmetric by construction, so `edge_features[i, j]` and `edge_features[j, i]`
    are the same bond and the direction is not in the graph at all. RDKit does
    not treat that direction as cosmetic -- `BondType.DATIVE` contributes to the
    valence of the atom it points AT and not to the one it comes from -- so a
    bond reconstructed backwards makes the ligand hypervalent and the metal
    electron-poor, sanitizes cleanly, and yields a different molecule.

    In coordination chemistry the acceptor is always the metal, so the direction
    is recoverable from the two elements. When it is not -- both atoms metals, or
    neither -- it genuinely is not recoverable, and this returns None so each
    caller can apply its own policy: preprocessing raises, because a curated
    corpus containing such a bond is a corpus error, while generation counts the
    molecule invalid, because a model proposing a dative bond between two carbons
    has proposed nonsense and that is what the validity funnel is for.

    One function for all three reconstruction sites -- `MolecularGraph`, and the
    two generators' own `_graph_to_mol` -- because it was implemented in the
    first and not the other two, and generated metal complexes came out with
    their coordination reversed in silence.

    Returns:
    -------
        (begin, end) ordered donor -> metal, or None when undecidable.
    """
    begin_is_metal = molecule.GetAtomWithIdx(begin).GetSymbol() in acceptors
    end_is_metal = molecule.GetAtomWithIdx(end).GetSymbol() in acceptors
    if begin_is_metal == end_is_metal:
        return None
    return (end, begin) if begin_is_metal else (begin, end)


def save_checkpoint(obj: dict, path: str) -> None:
    """
    Write a checkpoint so that an interrupted write cannot be mistaken for one.

    `torch.save` straight to the destination leaves a truncated file if the
    process dies mid-write, and `get_restart_epoch` selects by filename: a
    half-written `model_restart_<n>.pth` is the newest checkpoint, so the
    restart that the interruption was supposed to survive picks it and fails on
    an unpickling error far from the cause. Writing beside it and renaming
    makes the destination either the previous checkpoint or the complete new
    one, since `os.replace` is atomic within a filesystem.

    This matters most for exactly the checkpoints written under a stop signal,
    where the walltime that prompted the write may expire during it.
    """
    temp_path = f"{path}.partial"
    torch.save(obj=obj, f=temp_path, pickle_protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temp_path, path)


def write_last_molecule_idx(
    last_molecule_idx: int, dataset_size: int, restart_file_path: str
) -> None:
    """
    Writes the index of the last preprocessed molecule and the current dataset
    size to a file.

    Args:
    ----
        last_molecules_idx (int) : Index of last preprocessed molecule.
        dataset_size (int) : The dataset size.
        restart_file_path (str) : Path indicating where to save indices (should
          be same directory as the dataset).
    """
    with open(restart_file_path + "index.restart", "w") as txt_file:
        txt_file.write(str(last_molecule_idx) + ", " + str(dataset_size))


def _build_run_info(device: str | None = None) -> dict:
    """
    Collect timestamp, library versions, git commit and device details.

    `device` is the device the job was *configured* to use. It is recorded
    separately from the hardware description because the two differ: a job
    pinned to `device: cpu` on a GPU node would otherwise be recorded against
    the GPU's name, and AGENTS.md requires the device attribution beside
    `train_wall_clock_s` to be trustworthy.
    """
    hardware = "cpu"
    if torch.cuda.is_available():
        hardware = torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        hardware = "mps"

    try:
        git_hash = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        git_hash = "unknown"

    return {
        # Offset-aware: a cluster-local and a laptop-local naive timestamp are
        # indistinguishable afterwards, and these records are compared.
        "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "rdkit_version": rdkit.__version__,
        "cuda_version": str(torch.version.cuda or "n/a"),
        "device": device if device is not None else "unrecorded",
        "device_name": hardware,
        "git_hash": git_hash,
    }


def _split_notes() -> dict:
    """
    Extra split facts the splitter measured, if it measured any.

    No `try`/`except` around the import. `LAST_SPLIT_NOTES` is a plain module
    global, so there is nothing here that legitimately fails -- and this is the
    only path by which `n_without_warhead_scaffold` reaches
    `preprocessing.yaml`. AGENTS.md states the no-shared-warhead guarantee
    "over the molecules that yielded one", so swallowing an import error left
    the recorded split asserting that guarantee with its denominator missing.
    """
    from DataProcessor import LAST_SPLIT_NOTES

    return dict(LAST_SPLIT_NOTES)


def _split_molecule_count(split_dir: Path, split: str, split_counts: dict) -> int:
    """
    How many molecules one split holds.

    Taken from the splitter when it just ran, because it already counted them.
    Otherwise -- a pre-split directory the user supplied, which is the only
    other case -- the file is parsed, format-aware.

    This counted LINES of `<split>.smi` until 2026-12-12, which was wrong twice
    over: one too many for any split carrying a property header, and zero for a
    connection-table corpus, where it recorded `n_train: 0` beside a split that
    held molecules.
    """
    import parameters.load as load

    if split_counts is not None and split in split_counts:
        return int(split_counts[split])
    for suffix in (".smi", ".sdf"):
        path = split_dir / f"{split}{suffix}"
        if path.exists():
            return sum(1 for mol in load.molecules(str(path)) if mol is not None)
    return 0


def write_preprocessing_parameters(
    params: namedtuple, n_oversized: int = 0, split_counts: dict = None
) -> None:
    """
    Record how a dataset was preprocessed, in ``preprocessing.yaml``.

    Every later job on the dataset reads its feature vocabulary from here, and
    the split block is the authoritative record of how the three splits were
    made: changing it means a new dataset, not a re-run.
    """
    split_dir = Path(params.split_dir)
    recorded = {
        key: getattr(params, key)
        for key in (
            "atom_types",
            "formal_charge",
            "imp_H",
            "chirality",
            "max_n_nodes",
            "use_aromatic_bonds",
            "use_canon",
            "use_chirality",
            "use_explicit_H",
            "ignore_H",
            # Both of these change `n_edge_features` and so the width of every
            # stored tensor, which is why both are in `config.SHAPE_KEYS`.
            # `use_dative_bonds` was absent here until 2026-12-12 while being in
            # SHAPE_KEYS, so the guard that compares a dataset's feature
            # vocabulary against a checkpoint's had nothing to compare and could
            # not fire: training on a dative dataset without the flag built a
            # four-channel model, loaded a five-channel HDF5, and failed as
            # `size of tensor a (3801) must match tensor b (3041)` inside
            # `kl_div`, several frames from the cause.
            "use_dative_bonds",
            # The decoding route fixes the subgraph sequence, and the ORDER of
            # conditioning["properties"] fixes the meaning of each slot in the
            # stored condition vectors.
            "decoding_route",
            "conditioning",
            "condition_dim",
        )
    }
    recorded["split"] = {
        "strategy": params.split_type,
        "seed": params.seed,
        "train_frac": params.train_frac,
        "valid_frac": params.valid_frac,
        # The corpus this split set was made from, whichever format it was in.
        # `smiles_file` alone recorded `null` for an SDF corpus, so the
        # authoritative record of how the splits were made named no input at
        # all.
        "smiles_file": params.smiles_file,
        "sdf_file": getattr(params, "sdf_file", None),
        # Molecules above max_n_nodes, dropped before splitting. Part of the
        # split record because the dataset is not the input file without it.
        "n_dropped_oversized": n_oversized,
        # For warhead_scaffold: how many molecules yielded no warhead scaffold
        # and so sit outside the no-shared-warhead guarantee.
        **_split_notes(),
        **{
            f"n_{split}": _split_molecule_count(split_dir, split, split_counts)
            for split in ("train", "valid", "test")
        },
    }
    recorded["run_info"] = _build_run_info(device=params.device)

    with open(split_dir / "preprocessing.yaml", "w") as f:
        yaml.safe_dump(recorded, f, sort_keys=True, default_flow_style=False)


def write_graphs_to_smi(
    smi_filename: str, molecular_graphs_list: list, write: bool = False
) -> Tuple[float, torch.Tensor, torch.Tensor]:
    """
    Calculates the validity and uniqueness of input molecular graphs. Then,
    (optional) writes the input molecular graphs a SMILES file.

    Args:
    ----
        smi_filename (str)           : Full path/filename to output SMILES file.
        molecular_graphs_list (list) : Contains molecular graphs.
        write (bool, optional)       : If True, writes the input molecular graphs
                                       to SMILES. If False, skips writing the SMILES,
                                       but calculates the rest of the metrics
                                       (validity, uniqueness) anyways.

    Returns:
    -------
        fraction_valid (float)           : The fraction of molecular graphs which
                                           are valid molecules.
        validity_tensor (torch.Tensor)   : A binary vector indicating the chemical
                                           validity of the input graphs using either
                                           a 1 (valid) or 0 (invalid).
        uniqueness_tensor (torch.Tensor) : A binary vector indicating the uniqueness
                                           of the input graphs using either a 1
                                           (unique or first duplicate instance)
                                           or 0 (duplicate).
    """
    validity_tensor = torch.zeros(len(molecular_graphs_list), device=constants.device)
    uniqueness_tensor = torch.ones(len(molecular_graphs_list), device=constants.device)
    # A set, not a list: the membership test below runs once per molecule, and
    # scanning a growing list made writing a batch quadratic in its size.
    seen_smiles: set = set()

    # Written by hand rather than with RDKit's SmilesWriter, which puts a
    # `SMILES Name` header on every file it opens: line i of the .smi has to be
    # the same molecule as line i of the .likelihood and the .valid, and a
    # header in one of the three breaks that for every line below it.
    #
    # An invalid graph contributes no line at all. It used to be written as
    # `[Xe]`, which RDKit parses as valid xenon, so every unphysical graph came
    # back as a valid molecule on the next read. A blank-line placeholder would
    # not work either, because SmilesMolSupplier skips blank lines, so the
    # positions would collapse on the next read anyway. The index of each
    # molecule that was written is recorded in the .valid, which is what keeps
    # the mapping back to the generated batch.
    #
    # Opened only when writing: `write=False` means the caller wants the
    # validity and uniqueness of this batch and no file, and truncating the
    # .smi to compute them would delete the batch written at the last
    # evaluation step.
    smi_file = open(smi_filename, "w") if write else None
    try:
        for idx, molecular_graph in enumerate(molecular_graphs_list):
            mol = molecular_graph.get_molecule()
            try:
                mol.UpdatePropertyCache(strict=False)
                rdkit.Chem.SanitizeMol(mol)
                # An open shell is not a molecule anyone can order, and RDKit
                # sanitizes a radical without complaint: an atom whose bonds
                # and predicted hydrogens fall short of its valence becomes a
                # radical center and passes. Measured on the first toy runs,
                # 253 of 253 "valid" generated molecules carried unpaired
                # electrons, methylidyne `[CH]` among them, and every validity,
                # uniqueness, novelty, diversity and synthesizability number
                # was computed over them. The training corpora are entirely
                # closed-shell, so this is a model artifact that the validity
                # definition could not see.
                if any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
                    raise ValueError("open shell")
                current_smiles = MolToSmiles(mol)
                if len(current_smiles) == 0:
                    raise ValueError
                if smi_file is not None:
                    smi_file.write(f"{current_smiles}\n")
                validity_tensor[idx] = 1
                if current_smiles in seen_smiles:
                    uniqueness_tensor[idx] = 0
                seen_smiles.add(current_smiles)
            except (ValueError, RuntimeError, AttributeError):
                # Unphysical valence, non-kekulizable rings or an open shell:
                # not a molecule, so nothing is written and `validity_tensor`
                # stays 0.
                pass
    finally:
        if smi_file is not None:
            smi_file.close()

    fraction_valid = torch.sum(validity_tensor, dim=0) / len(validity_tensor)

    return fraction_valid, validity_tensor, uniqueness_tensor


def write_training_status(
    tb_writer: Union[SummaryWriter, None],
    epoch: Union[int, None] = None,
    lr: Union[float, None] = None,
    training_loss: Union[float, None] = None,
    validation_loss: Union[float, None] = None,
    score: Union[float, None] = None,
    append: bool = True,
) -> None:
    """
    Writes the current epoch, loss, learning rate, and model score to CSV.

    Args:
    ----
        tb_writer (Union[SummaryWriter, None]) : Tensorboard SummaryWriter (if one
                                                 has been created).
        epoch (Union[int, None])             : Current epoch.
        lr (Union[float, None])              : Learning rate.
        training_loss (Union[float, None])   : Training loss.
        validation_loss (Union[float, None]) : Validation loss.
        score (Union[float, None])           : Model score (the UC-JSD).
        append (bool)                        : If True, appends to existing file.
                                               If False, creates a new file.
    """
    convergence_path = constants.logs_dir + "convergence.log"
    # RL progress is measured in steps; all supervised jobs use epochs
    epoch_label = "Step" if constants.job_type == "goal_directed" else "Epoch"

    is_rl = constants.job_type == "goal_directed"

    if not append:  # create the file
        with open(convergence_path, "w") as output_file:
            if is_rl:
                output_file.write(
                    f"{epoch_label.lower()}, lr, avg_train_loss, model_score\n"
                )
            else:
                output_file.write(
                    f"{epoch_label.lower()}, lr, avg_train_loss, "
                    f"avg_valid_loss, model_score\n"
                )
    else:  # append to existing file
        if constants.job_type in (
            "unconditional",
            "transfer",
            "conditional",
            "goal_directed",
        ):
            if score is None:
                with open(convergence_path, "a") as output_file:
                    if is_rl:
                        output_file.write(
                            f"{epoch_label} {epoch}, {lr:.8f}, {training_loss:.8f}, "
                        )
                    else:
                        output_file.write(
                            f"{epoch_label} {epoch}, {lr:.8f}, "
                            f"{training_loss:.8f}, "
                            f"{validation_loss:.8f}, "
                        )
                # write to tensorboard
                if tb_writer is not None:
                    tb_writer.add_scalar("Training/training_loss", training_loss, epoch)
                    if not is_rl:
                        tb_writer.add_scalar(
                            "Training/validation_loss", validation_loss, epoch
                        )
                    tb_writer.add_scalar("Training/lr", lr, epoch)

            elif score == "NA":
                with open(convergence_path, "a") as output_file:
                    output_file.write(f"{score}\n")

            elif score is not None and training_loss is not None:
                with open(convergence_path, "a") as output_file:
                    if is_rl:
                        output_file.write(
                            f"{epoch_label} {epoch}, {lr:.8f}, "
                            f"{training_loss:.8f}, {score:.6f}\n"
                        )
                    else:
                        output_file.write(
                            f"{epoch_label} {epoch}, {lr:.8f}, "
                            f"{training_loss:.8f}, "
                            f"{validation_loss:.8f}, {score:.6f}\n"
                        )

            else:
                with open(convergence_path, "a") as output_file:
                    output_file.write(f"{score:.6f}\n")


def write_molecules(
    molecules: list,
    final_likelihoods: torch.Tensor,
    epoch: str,
    write: bool = False,
    label: str = "test",
    index_offset: int = 0,
) -> Tuple[list, list, list]:
    """
    Writes generated molecular graphs and their NLLs. In writing the structures
    to a SMILES file, determines if structures are valid and returns this
    information (to avoid recomputing later).

    Three files are written, and line i of each is the same molecule: the .smi
    holds the molecule, the .likelihood its NLL, and the .valid its index in
    the generated batch. Only valid molecules appear, so the .valid is how an
    invalid graph is accounted for: its index is the one that is missing.

    Args:
    ----
        molecules (list)                 : Contains generated `MolecularGraph`s.
        final_likelihoods (torch.Tensor) : Contains final NLLs for the graphs.
        epoch (str)                      : Number corresponding to the current
                                           training epoch.
        write (bool)                     : Whether or not to write the molecules
                                           to SMILES.
        label (str)                      : Label to use when saving the molecules.
        index_offset (int)               : Index of this batch's first graph in
                                           the whole generated set, so indices
                                           stay unique once the per-batch files
                                           are concatenated.

    Returns:
    -------
        fraction_valid (float)           : The fraction of molecular graphs which are
                                           valid molecules.
        validity_tensor (torch.Tensor)   : A binary vector indicating the chemical
                                           validity of the input graphs using either
                                           a 1 (valid) or 0 (invalid).
        uniqueness_tensor (torch.Tensor) : A binary vector indicating the uniqueness
                                           of the input graphs using either a 1
                                           (unique or first duplicate instance) or
                                           0 (duplicate).
    """
    # RL outputs are labeled by step number; supervised jobs by epoch/label
    if constants.job_type == "goal_directed":
        step = epoch.split(" ")[1]
        smi_filename = constants.results_dir + f"generation/step{step}_{label}.smi"
    else:
        smi_filename = constants.results_dir + f"generation/{label}.smi"

    fraction_valid, validity_tensor, uniqueness_tensor = write_graphs_to_smi(
        smi_filename=smi_filename, molecular_graphs_list=molecules, write=write
    )
    # Written only alongside a .smi: the three files are read by line number
    # against each other, so writing one of them for a batch whose .smi was not
    # written would misalign all three. Subset to the molecules the .smi
    # actually holds, in the same order.
    if write:
        kept = [idx for idx, valid in enumerate(validity_tensor.tolist()) if valid]
        write_likelihoods(
            likelihood_filename=f"{smi_filename[:-3]}likelihood",
            likelihoods=[final_likelihoods[idx] for idx in kept],
        )
        write_validity(
            validity_file_path=f"{smi_filename[:-3]}valid",
            indices=[index_offset + idx for idx in kept],
        )

    return fraction_valid, validity_tensor, uniqueness_tensor


def write_likelihoods(likelihood_filename: str, likelihoods: list) -> None:
    """
    Writes the final likelihoods of each molecule to a file in the same order as
    the molecules are written in the corresponding SMILES file.

    Args:
    ----
        likelihood_filename (str) : Path to the likelihood-containing file.
        likelihoods (list)        : One likelihood per written molecule.
    """
    with open(likelihood_filename, "w") as likelihood_file:
        for likelihood in likelihoods:
            likelihood_file.write(f"{float(likelihood)}\n")


def save_training_set_properties(training_set_properties: dict) -> None:
    """
    Writes the training set properties to CSV.

    Args:
    ----
        training_set_properties (dict) : The properties of the training set.
    """
    # `with_suffix`, not slicing. This stripped a fixed four characters while
    # `Workflow.load_training_set_properties` stripped three and re-added
    # "csv"; the two agree only because every corpus suffix happens to be three
    # letters, so a `.mol2` corpus would have made the writer and the reader
    # disagree on the filename.
    training_set = Path(constants.training_set)  # train.smi or train.sdf
    dict_path = str(training_set.with_suffix(".csv"))

    with open(dict_path, "w") as csv_file:
        csv_writer = csv.writer(csv_file, delimiter=";")
        for key, value in training_set_properties.items():
            if "validity_tensor" in key:
                # skip writing the validity tensor here because it is really
                # long, instead it gets its own file elsewhere
                continue
            if isinstance(value, np.ndarray):
                csv_writer.writerow([key, [float(x) for x in value]])
            elif isinstance(value, torch.Tensor):
                try:
                    csv_writer.writerow([key, float(value)])
                except ValueError:
                    csv_writer.writerow([key, [float(i) for i in value]])
            else:
                csv_writer.writerow([key, value])


def write_validation_scores(
    output_dir: str,
    epoch_key: str,
    model_scores: dict,
    tb_writer: Union[SummaryWriter, None],
    append: bool = True,
) -> None:
    """
    Writes a CSV with the model validation scores as a function of the epoch.

    Args:
    ----
        output_dir (str)    : Full path/filename to CSV file.
        epoch_key (str)     : For example, "Training set" or "Epoch {n}".
        model_scores (dict) : Contains the average NLL per molecule of
                              {validation/train/generated} structures, and the
                              average model score (weighted mean of above two scores).
        tb_writer (Union[SummaryWriter, None]) : Tensorboard SummaryWriter
                              object (if it was created).
        append (bool)       : Indicates whether to append to the output file or
                              start a new one.
    """
    validation_file_path = output_dir + "validation.log"

    def _scalar(value: Union[float, torch.Tensor]) -> float:
        """Coerce a metric to a plain float so "{:.5f}" always applies."""
        return float(value.item() if torch.is_tensor(value) else value)

    avg_likelihood_val = _scalar(model_scores["avg_likelihood_val"])
    avg_likelihood_train = _scalar(model_scores["avg_likelihood_train"])
    avg_likelihood_gen = _scalar(model_scores["avg_likelihood_gen"])
    uc_jsd = _scalar(model_scores["UC-JSD"])

    if not append:  # create file
        with open(validation_file_path, "w") as output_file:
            # write headeres
            output_file.write(
                "set, avg_likelihood_per_molecule_val, "
                "avg_likelihood_per_molecule_train, "
                "avg_likelihood_per_molecule_gen, uc_jsd\n"
            )

    # append the properties of interest to the CSV file
    with open(validation_file_path, "a") as output_file:
        output_file.write(
            f"{epoch_key:}, {avg_likelihood_val:.5f}, "
            f"{avg_likelihood_train:.5f}, "
            f"{avg_likelihood_gen:.5f}, {uc_jsd:.7f}\n"
        )

    try:
        epoch = int(epoch_key.split()[1])
    except (IndexError, ValueError):
        pass
    else:
        if tb_writer is not None:
            tb_writer.add_scalar(
                "Evaluation/avg_validation_likelihood", avg_likelihood_val, epoch
            )
            tb_writer.add_scalar(
                "Evaluation/avg_training_likelihood", avg_likelihood_train, epoch
            )
            tb_writer.add_scalar(
                "Evaluation/avg_generation_likelihood", avg_likelihood_gen, epoch
            )
            tb_writer.add_scalar("Evaluation/uc_jsd", uc_jsd, epoch)


def write_validity(validity_file_path: str, indices: list) -> None:
    """
    Writes the index, in the generated batch, of each molecule written to the
    corresponding SMILES file, one per line and in the same order.

    A 0/1 validity column would not line up with the .smi, since an invalid
    graph has no line there. These indices do, and the invalid graphs are the
    indices this file skips.

    Args:
    ----
        validity_file_path (str) : Path to validity file.
        indices (list)           : Index of each written molecule.
    """
    with open(validity_file_path, "w") as valid_file:
        for index in indices:
            valid_file.write(f"{index}\n")


def log_likelihoods_to_tensorboard(
    tb_writer: Union[SummaryWriter, None],
    step: Union[int, None] = None,
    agent_loglikelihoods: Union[torch.Tensor, None] = None,
    prior_loglikelihoods: Union[torch.Tensor, None] = None,
) -> None:
    """
    Writes the current epoch and log-likelihoods to the tensorboard during
    fine-tuning jobs.

    Args:
    ----
        tb_writer (Union[SummaryWriter, None])           : Tensorboard SummaryWriter
                                                           object (if it was created).
        step (Union[int, None])                          : Current fine-tuning step.
        agent_loglikelihoods (Union[torch.Tensor, None]) : Vector containing the
                                                           agent log-likelihoods
                                                           for sampled molecules.
        prior_loglikelihoods (Union[torch.Tensor, None]) : Vector containing the
                                                           prior log-likelihoods
                                                           for sampled molecules.
    """
    if tb_writer is not None:
        avg_agent_loglikelihood = torch.mean(agent_loglikelihoods)
        avg_prior_loglikelihood = torch.mean(prior_loglikelihoods)
        tb_writer.add_scalar("Train/agent_loglikelihood", avg_agent_loglikelihood, step)
        tb_writer.add_scalar("Train/prior_loglikelihood", avg_prior_loglikelihood, step)


def load_saved_model(
    model: torch.nn.Module, path: str, conditional_warm_start: bool = False
) -> torch.nn.Module:
    """
    Loads a pre-saved neural net model.

    Args:
    ----
        model (torch.nn.Module) : Existing but bare-bones model variable.
        path (str)              : Path to the saved model.
        conditional_warm_start (bool) : Load an UNCONDITIONAL checkpoint into a
            conditional model, which `config._apply_checkpoint_architecture`
            sets when that is what the job declares.  Anything else is a strict
            load, so a shape mismatch still fails rather than being papered
            over.

    Returns:
    -------
        model (torch.nn.Module) : Loaded model.
    """
    # `map_location` is required so a checkpoint trained on CUDA can be loaded
    # on a CPU/MPS machine.
    state = torch.load(path, map_location=constants.device, weights_only=False)

    if isinstance(state, dict) and "model" in state:
        # Checkpoint saved with optimizer/scheduler state (RL jobs, and
        # supervised jobs since the restart fix).
        state_dict = state["model"]
    elif isinstance(state, torch.nn.Module):
        # GraphINVENT v1.0 pickled the whole module.  NOTE: assigning to
        # `model.state_dict` here (as this function used to) shadows the method
        # and leaves the weights untouched, silently yielding an untrained model.
        state_dict = state.state_dict()
    else:
        # Plain state_dict (GraphINVENT v2.0).
        state_dict = state

    if conditional_warm_start:
        _warm_start_conditional(model, state_dict)
    else:
        model.load_state_dict(state_dict)
    return model


def _warm_start_conditional(model: torch.nn.Module, state_dict: dict) -> None:
    """
    Load an unconditional checkpoint into a conditional model.

    A conditional model is a strict superset of the unconditional one it
    resumes from, and the difference is in exactly two places:

    * ``condition_encoder.*``, which does not exist in the checkpoint;
    * the first linear layer of ``fAddNet2``, ``fConnNet2`` and ``fTermNet2``,
      whose input grew by ``condition_embedding_dim`` because the condition
      embedding is concatenated onto the graph embedding.  The concatenation
      puts the condition last, so the new input columns are the trailing
      ones and the pretrained columns keep their meaning.

    The virtual-edge message network is *not* in that list: the message nets are
    built as ``range(n_edge_features + 1)`` whether or not conditioning is on,
    so it is present in an unconditional checkpoint -- carrying its
    initialization, because nothing ever trained it.  Loading those untrained
    weights would inject noise into every real node from the first step, so its
    output layer is zeroed here.

    Both of the condition's pathways into the model therefore start at zero: the
    readout path through the concatenated columns, and the message path from the
    virtual seed node.  Message aggregation is a sum and the seed is stripped
    before readout, so the warm-started model computes exactly what the prior
    computed, and the conditioning is learned from there.  That is what makes
    the comparison in the conditional experiments a measurement of
    conditioning rather than of a different initialization.

    One consequence for reading a training curve.  The zeroed
    readout columns receive gradient on the first backward pass, because the
    gradient of a weight is its input times the upstream gradient and the
    condition embedding is not zero.  The condition *encoder* does not: the
    gradient reaching it is the zeroed weight transposed times the upstream
    gradient.  So the encoder is unupdated for exactly one optimizer step and
    learns from the second, which is how a zero-initialized adapter behaves and
    is asserted in ``tests/test_conditioning.py``.  It means the first step's
    loss is the prior's loss, not a sign that the conditioning is inert.
    """
    target = model.state_dict()
    loaded, grown, zeroed, fresh = [], [], [], []

    # The only tensors a conditional warm start may reshape, and by exactly how
    # much. Naming them explicitly rather than accepting any tensor that merely
    # fits keeps a genuine architecture difference an error: a permissive rule
    # that zero-padded whatever was too small would quietly accept a checkpoint
    # with a different hidden width and train on a half-initialized model.
    width = model.condition_embedding_dim
    widenable = {
        f"ActionProbReadout.{net}.seq.0.weight"
        for net in ("fAddNet2", "fConnNet2", "fTermNet2")
    }

    for name, destination in target.items():
        source = state_dict.get(name)
        if source is None:
            fresh.append(name)
            continue
        if source.shape == destination.shape:
            destination.copy_(source)
            loaded.append(name)
            continue
        expected = (*destination.shape[:-1], destination.shape[-1] - width)
        if name not in widenable or tuple(source.shape) != expected:
            raise ValueError(
                f"Cannot warm-start '{name}': the checkpoint holds "
                f"{tuple(source.shape)} and this model needs "
                f"{tuple(destination.shape)}.\n"
                "A conditional warm start widens exactly three tensors, by "
                f"exactly condition_embedding_dim ({width}) on their last "
                f"dimension: {', '.join(sorted(widenable))}.\n"
                "Any other mismatch means the two architectures differ in "
                "something that is not the conditioning, and loading across it "
                "would produce a partly initialized model rather than a warm "
                "start."
            )
        # The condition embedding is concatenated after the graph embedding, so
        # the new columns are the trailing ones and every pretrained column
        # keeps its meaning. They are zeroed, never left at random.
        destination.zero_()
        destination[..., : source.shape[-1]].copy_(source)
        grown.append(f"{name} {tuple(source.shape)}->{tuple(destination.shape)}")

    # Zero the virtual-edge message net's output layer, so the seed node sends
    # nothing until training teaches it to. The index comes from the model
    # rather than from a constant: the virtual edge is the extra message net
    # beyond the real bond types, so it is always the last one.
    virtual_edge = f"msg_nns.{len(model.msg_nns) - 1}.seq."
    output_layer = max(
        int(name.split(".")[3])
        for name in target
        if name.startswith(virtual_edge) and name.split(".")[3].isdigit()
    )
    for name, parameter in target.items():
        if name.startswith(f"{virtual_edge}{output_layer}."):
            parameter.zero_()
            zeroed.append(name)

    model.load_state_dict(target)

    print(
        f"-- Conditional warm start: {len(loaded)} tensors loaded unchanged, "
        f"{len(grown)} widened, {len(zeroed)} zeroed, {len(fresh)} initialized "
        "fresh.",
        flush=True,
    )
    for entry in grown:
        print(f"     widened  {entry}", flush=True)
    for entry in zeroed:
        print(
            f"     zeroed   {entry}  (virtual-edge message net, untrained)", flush=True
        )
    for entry in fresh:
        print(f"     fresh    {entry}", flush=True)
