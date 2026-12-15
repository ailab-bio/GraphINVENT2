"""
Orchestrates all training, generation, and evaluation jobs in GraphINVENT2.

The `Workflow` class is the single entry point for every run mode supported
by the framework.  Each public method corresponds to one job type:

  preprocess_phase  -- convert SMILES files to HDF5 format for efficient loading
  training_phase    -- supervised (KL-divergence) training from random weights
                       (pretrain) or from a pretrained checkpoint (transfer)
  generation_phase  -- sample new molecules from a trained model
  testing_phase     -- evaluate a trained model on the held-out test set
  rl_training_phase -- optimize a pretrained model via policy-gradient RL
"""

# load general packages and functions
import datetime
import json
import math
import os
import shutil
import time
from collections import namedtuple
from copy import deepcopy
from pathlib import Path
from typing import Tuple, Union

import gnn.mpnn
import numpy as np
import parameters.config as config
import torch
import torch.utils.tensorboard
import util
import yaml

# load GraphINVENT-specific functions
from Analyzer import Analyzer
from BlockDatasetLoader import BlockDataLoader, HDFDataset
from DataProcessor import DataProcessor, split_sdf_file, split_smiles_file
from GraphGenerator import GraphGenerator
from GraphGeneratorRL import GraphGeneratorRL
from rdkit import Chem
from ScoringFunction import ScoringFunction
from tqdm import tqdm


class Workflow:
    """
    Orchestrates all job types for the GraphINVENT2 molecular generation framework.

    Job types
    ---------
    preprocess  -- Reads a SMILES file, encodes each molecule as a sequence of
                   subgraphs (the decoding route), and writes node features, edge
                   features, and action probabilities targets to an HDF5 file for fast batch loading.

    pretrain    -- Trains a GGNN model from random initialization using supervised
                   learning: the model is trained to reproduce the target action probabilities at
                   each step of the decoding route (KL-divergence loss).

    transfer    -- Same supervised training loop as pretrain, but the model is
                   initialized from a pretrained checkpoint rather than random
                   weights.  Useful for fine-tuning on a new chemical series.

    generate    -- Uses a trained model to autoregressively sample new molecular
                   graphs by repeatedly drawing actions from the predicted action probabilities.

    test        -- Evaluates a trained model on the held-out test set and reports
                   NLL and related metrics.

    rl          -- Fine-tunes a pretrained model with augmented log-likelihood
                   policy-gradient RL.  Three model copies are maintained:
                   the agent (being optimized), a frozen prior (KL anchor), and
                   the best-agent-so-far (BASF, used to update the prior when the
                   agent improves).

    Args:
        constants: Experiment constants namedtuple loaded from params.json.
    """

    def __init__(self, constants: namedtuple) -> None:
        self.start_time = time.time()
        self.constants = constants

        # define number of accumulation steps
        self.accumulation_steps = self.constants.accumulation_steps

        # define path variables for various datasets
        self._resolve_split_paths()

        # general paramters (placeholders)
        self.optimizer = None
        self.scheduler = None
        self.analyzer = None
        self.current_epoch = None
        self.restart_epoch = None

        # non-reinforcement learning parameters (placeholders)
        self.model = None
        self.training_set_properties = None
        self.test_dataloader = None
        self.train_dataloader = None
        self.valid_dataloader = None
        self.likelihood_per_action = None

        # reinforcement learning parameters (placeholders)
        self.agent_model = None
        self.prior_model = None
        self.best_agent_model = None  # tracks the highest-scoring model seen during RL
        # The campaign's spend, on the instance rather than in a loop local so
        # that a checkpoint written from `evaluate_model` can record it and a
        # restart can resume from it. Zero on every path that spends nothing.
        self.oracle_calls = 0
        self._resumed_oracle_calls = None
        self._resumed_step = None
        self._preserved_log: list = []
        self.best_avg_score = 0.0
        # Set by the budget-capped loop when it stops because the agent stopped
        # producing molecules the oracle had not seen, so the run spent less
        # than its nominal budget.
        self.stalled_under_budget = False
        # Set when a stop signal ended a training loop early. Kept separate
        # from `stalled_under_budget`, which means the agent stopped producing
        # molecules the oracle had not seen: the two have the same consequence
        # for the budget axis and entirely different causes.
        self.stopped_on_signal = False
        # Every molecule the agent generated, with its score, for the
        # goal-directed metrics at the end of the run.
        self.rl_smiles: list = []
        self.rl_scores: list = []
        # Graphs the agent generated, including those that are not molecules.
        # This is N for the validity denominator; counting only the ones that
        # converted would measure validity of the already-valid.
        self.rl_n_generated: int = 0
        self.scoring_function = None

    def preprocess_test_data(self) -> None:
        """
        Converts test dataset to HDF file format.
        """
        print("* Preprocessing test data.", flush=True)
        test_set_preprocesser = DataProcessor(path=self.test_smi_path)
        test_set_preprocesser.preprocess()

        self.print_time_elapsed()

    def preprocess_train_data(self) -> None:
        """
        Converts training dataset to HDF file format.
        """
        print("* Preprocessing training data.", flush=True)
        train_set_preprocesser = DataProcessor(
            path=self.train_smi_path, is_training_set=True
        )
        train_set_preprocesser.preprocess()

        self.print_time_elapsed()

    def preprocess_valid_data(self) -> None:
        """
        Converts validation dataset to HDF file format.
        """
        print("* Preprocessing validation data.", flush=True)
        valid_set_preprocesser = DataProcessor(path=self.valid_smi_path)
        valid_set_preprocesser.preprocess()

        self.print_time_elapsed()

    def get_dataloader(
        self, hdf_path: str, data_description: Union[str, None] = None
    ) -> torch.utils.data.DataLoader:
        """
        Loads preprocessed data (training, validation, or test set) into a
        PyTorch Dataloader.

        Args:
        ----
            data_path (str)        : Path to HDF data to be read.
            data_description (str) : Used for printing status (e.g. "test data").

        Returns:
        -------
            dataloader (torch.utils.data.DataLoader) : PyTorch Dataloader.
        """
        if data_description is None:
            data_description = "data"

        print(f"* Loading preprocessed {data_description}.", flush=True)
        dataset = HDFDataset(hdf_path)
        # pin_memory speeds up CPU→GPU transfers; only beneficial when using CUDA
        pin_memory = self.constants.device == "cuda"
        dataloader = BlockDataLoader(
            dataset=dataset,
            batch_size=self.constants.batch_size,
            block_size=self.constants.block_size,
            shuffle=True,
            n_workers=self.constants.n_workers,
            pin_memory=pin_memory,
        )
        self.print_time_elapsed()

        return dataloader

    def load_training_set_properties(self) -> None:
        """
        Loads the training sets properties from CSV into a dictionary. The
        training set properties are used during model evaluation.
        """
        # Must name the same file `util.save_training_set_properties` wrote;
        # both now derive it with `with_suffix` rather than by slicing.
        filename = str(Path(self.constants.training_set).with_suffix(".csv"))
        self.training_set_properties = util.load_training_set_properties(
            csv_path=filename
        )

    def define_model_and_optimizer(self) -> Tuple[int, int]:
        """
        Defines the model, optimizer, and scheduler, depending on the type of
        job, i.e., a regular training job, a restart job, or a fine-tuning job.

        Returns:
        -------
            start_epoch (int) : Epoch at which to start training.
            end_epoch (int)   : Epoch at which to end training.
        """

        job_type = self.constants.job_type

        if job_type == "goal_directed":
            # Reinforcement learning: load a pretrained checkpoint then set up
            # three model copies (agent, frozen prior, best-agent-so-far).
            print("* Defining models for RL fine-tuning.", flush=True)
            self.agent_model = self.create_model()
            self.prior_model = self.create_model()
            self.best_agent_model = self.create_model()

            self.restart_epoch = util.get_restart_epoch()

            prior_checkpoint = self.constants.pretrained_model_path

            _opt_state = None
            _sched_state = None

            if self.constants.restart:
                # Restart: resume the agent from the RL job checkpoint.
                print("-- Resuming RL agent from checkpoint.", flush=True)
                _ckpt_path = f"{self.constants.checkpoints_dir}model_restart_{self.restart_epoch}.pth"
                _ckpt = torch.load(_ckpt_path, map_location="cpu", weights_only=False)
                if isinstance(_ckpt, dict) and "model" in _ckpt:
                    # New-format checkpoint with optimizer/scheduler states
                    self.agent_model.load_state_dict(_ckpt["model"])
                    _opt_state = _ckpt.get("optimizer")
                    _sched_state = _ckpt.get("scheduler")
                    # The budget-capped loop resumes its spend from here. Both
                    # keys are absent from a checkpoint written before
                    # 2026-10-29, and a budget-capped restart from one of those
                    # would silently spend a second full budget, so refuse it
                    # rather than defaulting to zero.
                    self._resumed_oracle_calls = _ckpt.get("oracle_calls")
                    self._resumed_step = _ckpt.get("step")
                else:
                    # Legacy checkpoint: plain state_dict
                    self.agent_model.load_state_dict(_ckpt)
                # The prior is always the original pretrained model.
                print("-- Loading frozen prior from pretrained checkpoint.", flush=True)
                self.prior_model = util.load_saved_model(
                    model=self.prior_model, path=prior_checkpoint
                )
                self._freeze(self.prior_model)
            else:
                # Fresh RL start: load pretrained checkpoint as both agent and prior.
                print("-- Loading pretrained model checkpoint.", flush=True)
                self.agent_model = util.load_saved_model(
                    model=self.agent_model, path=prior_checkpoint
                )
                self.prior_model = self._freeze(deepcopy(self.agent_model))

            self.best_agent_model = self._freeze(deepcopy(self.agent_model))

            print("-- Defining optimizer.", flush=True)
            self.optimizer = torch.optim.Adam(
                params=self.agent_model.parameters(), lr=self.constants.init_lr
            )

            # `rl_steps` (which arrives here as `epochs`) is the TOTAL for the
            # run, not a count of additional steps, for the same reason the
            # supervised branch below treats `epochs` that way: the one-cycle
            # learning-rate schedule spans the whole run and the restored
            # scheduler state carries the original `total_steps`. Computing
            # `start_epoch + epochs` ran `rl_steps` EXTRA steps against that
            # schedule, so a restart at step 150 of 200 ran to 350 and
            # `scheduler.step()` raised "Tried to step N times" part-way
            # through. The budget-capped loop was safe only because it ignores
            # these two values.
            start_epoch = self.restart_epoch + 1
            end_epoch = self.constants.epochs + 1
            if self.constants.oracle_budget is None and start_epoch >= end_epoch:
                raise ValueError(
                    f"restart: true, and the last checkpoint is at learning "
                    f"step {self.restart_epoch} of the configured rl_steps: "
                    f"{self.constants.epochs}, so there is nothing left to "
                    "run.\n`rl_steps` is the total for the run rather than a "
                    "number of additional steps, because the learning-rate "
                    "schedule is one cycle over the whole run. To optimize "
                    f"longer, raise `rl_steps` above {self.restart_epoch} or "
                    "start a new job directory."
                )

            print("-- Defining scheduler.", flush=True)
            # The number of RL steps depends on which loop will run:
            # `rl_training_phase` runs `epochs` steps, while the budget-capped
            # `constrained_rl_training_phase` runs until the oracle budget is
            # spent (one batch of molecules scored per step).  Sizing the cycle
            # from `epochs` in the budget-capped case makes scheduler.step()
            # overrun total_steps and raise part-way through training.
            if self.constants.oracle_budget is not None:
                n_rl_steps = math.ceil(
                    self.constants.oracle_budget / self.constants.batch_size
                )
            else:
                n_rl_steps = self.constants.epochs
            # ceil division: accounts for the final flush step when
            # n_rl_steps % accumulation_steps != 0 (avoids OneCycleLR ValueError).
            n_optimizer_steps = max(
                1, math.ceil(n_rl_steps / self.constants.accumulation_steps)
            )
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer=self.optimizer,
                max_lr=self.constants.max_rel_lr * self.constants.init_lr,
                div_factor=self.constants.max_rel_lr,
                final_div_factor=1.0 / self.constants.min_rel_lr,
                pct_start=0.05,
                total_steps=n_optimizer_steps,
            )

            if _opt_state is not None:
                print("-- Restoring optimizer state from checkpoint.", flush=True)
                self.optimizer.load_state_dict(_opt_state)
            if _sched_state is not None:
                print("-- Restoring scheduler state from checkpoint.", flush=True)
                self.scheduler.load_state_dict(_sched_state)

        elif (
            job_type in ("unconditional", "conditional") and self.constants.resume_from
        ):
            # Transfer learning or unconditional with resume_from: load a pretrained checkpoint,
            # then continue with supervised (KL-divergence) training on a new dataset.
            # Epoch counter resets to 1 for the new training run.
            print("* Defining model for transfer learning.", flush=True)
            self.model = self.create_model()

            print("-- Loading pretrained model checkpoint.", flush=True)
            self.model = util.load_saved_model(
                model=self.model,
                path=self.constants.resume_from,
                conditional_warm_start=getattr(
                    self.constants, "conditional_warm_start", False
                ),
            )

            print("-- Defining optimizer.", flush=True)
            self.optimizer = torch.optim.Adam(
                params=self.model.parameters(), lr=self.constants.init_lr
            )

            self.restart_epoch = 0
            start_epoch = 1
            end_epoch = start_epoch + self.constants.epochs

            print("-- Defining scheduler.", flush=True)
            self.scheduler = self._make_supervised_scheduler()

        elif self.constants.restart:
            # Resume a previously interrupted pretrain or transfer job from
            # the last saved checkpoint in the same job directory.
            print("* Defining model (resuming from checkpoint).", flush=True)
            self.model = self.create_model()

            print("-- Loading model from previous checkpoint.", flush=True)
            self.restart_epoch = util.get_restart_epoch()
            _ckpt_path = f"{self.constants.checkpoints_dir}model_restart_{self.restart_epoch}.pth"
            self.model = util.load_saved_model(model=self.model, path=_ckpt_path)
            _ckpt = torch.load(_ckpt_path, map_location="cpu", weights_only=False)
            _opt_state = _ckpt.get("optimizer") if isinstance(_ckpt, dict) else None
            _sched_state = _ckpt.get("scheduler") if isinstance(_ckpt, dict) else None

            print("-- Defining optimizer.", flush=True)
            self.optimizer = torch.optim.Adam(
                params=self.model.parameters(), lr=self.constants.init_lr
            )

            # On a restart `epochs` is the TOTAL for the run, not a count of
            # additional epochs. Treating it as additional ran
            # restart_epoch + epochs epochs against a one-cycle schedule sized
            # for epochs, and OneCycleLR raised "Tried to step N times. The
            # specified number of total steps is M" part-way through the first
            # resumed epoch. A one-cycle schedule spans the whole run; there is
            # no second cycle to extend it with.
            start_epoch = self.restart_epoch + 1
            end_epoch = self.constants.epochs + 1
            if start_epoch >= end_epoch:
                raise ValueError(
                    f"restart: true, and the last checkpoint is at epoch "
                    f"{self.restart_epoch} of the configured epochs: "
                    f"{self.constants.epochs}, so there is nothing left to "
                    "run.\n`epochs` is the total for the run rather than a "
                    "number of additional epochs, because the learning-rate "
                    "schedule is one cycle over the whole run. To train "
                    "longer, raise `epochs` above "
                    f"{self.restart_epoch} or start a new job directory."
                )

            print("-- Defining scheduler.", flush=True)
            # Sized from the same total as the original run. The restored state
            # below carries total_steps too and wins, which is correct: the
            # cycle belongs to the run, not to this invocation.
            self.scheduler = self._make_supervised_scheduler()

            if _opt_state is not None:
                print("-- Restoring optimizer state from checkpoint.", flush=True)
                self.optimizer.load_state_dict(_opt_state)
            if _sched_state is not None:
                print("-- Restoring scheduler state from checkpoint.", flush=True)
                self.scheduler.load_state_dict(_sched_state)
                consumed = _sched_state.get("_step_count", 0)
                total = _sched_state.get("total_steps")
                if total is not None and consumed > total:
                    raise ValueError(
                        f"The checkpoint's learning-rate schedule is already "
                        f"complete: {consumed - 1} of {total} steps were taken "
                        "before it was saved.\nThat checkpoint came from a run "
                        "that finished its schedule, so there is no cycle left "
                        "to resume. Start a new job directory, or use "
                        "resume_from to fine-tune from this checkpoint with a "
                        "fresh schedule."
                    )
            else:
                print(
                    "-- Warning: checkpoint has no optimizer/scheduler state "
                    "(saved by an older version); both restart from scratch.",
                    flush=True,
                )

        else:
            # Pretraining from scratch (random weight initialization).
            print("* Defining model for pretraining from scratch.", flush=True)
            self.model = self.create_model()
            self.restart_epoch = 0

            print("-- Defining optimizer.", flush=True)
            self.optimizer = torch.optim.Adam(
                params=self.model.parameters(), lr=self.constants.init_lr
            )

            start_epoch = 1
            end_epoch = start_epoch + self.constants.epochs

            print("-- Defining scheduler.", flush=True)
            self.scheduler = self._make_supervised_scheduler()

        return start_epoch, end_epoch

    def _make_supervised_scheduler(
        self, total_epochs: int | None = None
    ) -> torch.optim.lr_scheduler.OneCycleLR:
        """
        Builds the OneCycle learning-rate schedule for supervised training.

        The number of scheduler steps must match how often `train_epoch`
        actually calls `scheduler.step()` -- once per `accumulation_steps`
        batches, plus one flush for the remainder -- not once per batch.
        Sizing the cycle by batch count instead makes the schedule advance only
        1/accumulation_steps of the way, so the LR never reaches `max_lr` and
        never anneals back down.

        `div_factor` / `final_div_factor` are set so the cycle starts at
        `init_lr`, peaks at `max_rel_lr * init_lr`, and ends at
        `min_rel_lr * init_lr`, matching the documented meaning of those
        parameters (and the RL branch above).

        `total_epochs` is the length of the WHOLE cycle, which on a restart is
        not the number of epochs still to run. One cycle spans the entire
        training run, so a resumed job restores a scheduler that has already
        consumed the steps of the epochs it completed; sizing the cycle for
        only the remaining epochs then overruns it and raises "Tried to step N
        times. The specified number of total steps is M" part-way through the
        first resumed epoch.
        """
        n_batches = len(self.train_dataloader)
        steps_per_epoch = max(1, math.ceil(n_batches / self.accumulation_steps))
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer=self.optimizer,
            max_lr=self.constants.max_rel_lr * self.constants.init_lr,
            div_factor=self.constants.max_rel_lr,
            final_div_factor=1.0 / self.constants.min_rel_lr,
            steps_per_epoch=steps_per_epoch,
            epochs=total_epochs or self.constants.epochs,
        )

    @staticmethod
    def _freeze(model: torch.nn.Module) -> torch.nn.Module:
        """Disable gradient tracking for all parameters of a frozen model."""
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def create_model(self) -> torch.nn.Module:
        """
        Initializes the model to be trained. Only the GGNN option is possible in
        GraphINVENT2.

        Returns:
        -------
            net (torch.nn.Module) : Neural net model.
        """
        net = gnn.mpnn.GGNN(constants=self.constants)

        if self.constants.device != "cpu":
            net = net.to(self.constants.device)

        return net

    def _backup_stale_generation_files(self) -> None:
        """
        Before a fresh generation run, move any existing output (generation/
        directory, *_samples.* files) to a timestamped backup
        subdirectory, matching the pattern used by training. Preprocessing does
        not do this: its output belongs to the dataset rather than the job, and
        the split guard already rules out the only case worth preserving.
        """
        job_dir = self.constants.job_dir
        results_dir = self.constants.results_dir

        candidates = []
        gen_dir = results_dir + "generation"
        if os.path.isdir(gen_dir):
            candidates.append(gen_dir)
        for ext in (".smi", ".likelihood", ".valid"):
            f = results_dir + "molecules" + ext
            if os.path.exists(f):
                candidates.append(f)

        if not candidates:
            return

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = job_dir + f"_previous_run_{timestamp}/"
        os.makedirs(backup_dir, exist_ok=True)

        print(
            f"* Found {len(candidates)} file(s)/dir(s) from a previous generation "
            "run — moving to backup before starting fresh.",
            flush=True,
        )
        print(f"  Backup location: {backup_dir}", flush=True)
        for path in candidates:
            name = os.path.basename(path)
            shutil.move(path, backup_dir + name)
            print(f"  Moved: {name}", flush=True)

    def _concatenate_generation_batches(self) -> None:
        """
        After all generation batches are written, concatenate the per-batch
        batch_N.{smi,likelihood,valid} files into a single trio named
        {n_samples}_samples.{smi,likelihood,valid}, preserving line order
        (i.e. each line index corresponds to the same molecule across files).
        The individual batch files are removed afterwards.
        """
        import re as _re

        gen_dir = self.constants.results_dir + "generation/"

        batch_smis = sorted(
            Path(gen_dir).glob("batch_*.smi"),
            key=lambda p: int(_re.search(r"batch_(\d+)\.smi", p.name).group(1)),
        )
        if not batch_smis:
            return

        out_base = self.constants.results_dir + "molecules"
        for ext in (".smi", ".likelihood", ".valid"):
            with open(out_base + ext, "w") as out_f:
                for batch_smi in batch_smis:
                    batch_path = gen_dir + batch_smi.stem + ext
                    if not os.path.exists(batch_path):
                        continue
                    with open(batch_path) as in_f:
                        out_f.writelines(in_f.readlines())

        # remove individual batch files
        for batch_smi in batch_smis:
            for ext in (".smi", ".likelihood", ".valid"):
                p = gen_dir + batch_smi.stem + ext
                if os.path.exists(p):
                    os.remove(p)

        Path(gen_dir).rmdir()

        print(f"* Generated molecules written to: {out_base}.smi", flush=True)

    def _backup_stale_job_files(self) -> None:
        """
        If output files from a previous (non-restart) training, transfer, or RL
        job exist in the job directory, move them to a timestamped backup
        subdirectory so the new run starts cleanly.

        Backs up: convergence.log, validation.log,
        score.log (RL only), all model_restart_*.pth checkpoints, and
        the generation/ subdirectory.
        """
        job_dir = self.constants.job_dir
        results_dir = self.constants.results_dir
        logs_dir = self.constants.logs_dir
        checkpoints_dir = self.constants.checkpoints_dir
        job_type = self.constants.job_type

        # generation.log is not here: nothing writes it any more, metrics.json
        # superseded it, and a backup list naming a file that cannot exist
        # drifts from the set of files a job actually produces.
        log_names = ["convergence.log", "validation.log"]
        if job_type == "goal_directed":
            log_names.append("score.log")

        stale = [
            logs_dir + name for name in log_names if os.path.exists(logs_dir + name)
        ]
        # Collect any saved model checkpoints.
        stale += [str(p) for p in Path(checkpoints_dir).glob("model_restart_*.pth")]
        # Include the generation/ subdirectory if it exists.
        generation_dir = results_dir + "generation"
        if os.path.isdir(generation_dir):
            stale.append(generation_dir)
        # For goal_directed with oracle_budget: also back up the oracle
        # checkpoints. There is no eval CSV to back up any more; see the
        # deletion note on constrained_rl_training_phase.
        if job_type == "goal_directed":
            stale += [
                str(p) for p in Path(checkpoints_dir).glob("checkpoint_oracle_*.pth")
            ]

        if not stale:
            return

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = job_dir + f"_previous_run_{timestamp}/"
        os.makedirs(backup_dir, exist_ok=True)

        print(
            f"* Found {len(stale)} file(s)/dir(s) from a previous job run. "
            "Moving them to a backup directory before starting fresh.",
            flush=True,
        )
        print(f"  Backup location: {backup_dir}", flush=True)
        for path in stale:
            name = os.path.basename(path)
            shutil.move(path, backup_dir + name)
            print(f"  Moved: {name}", flush=True)

    # Changing one of these changes which molecules are in each split, so
    # rebuilding in place would leave a model already trained here evaluated
    # against a different test set. Fatal.
    #
    # max_n_nodes and use_chirality are here and not below because both act
    # before the split rather than after it: molecules above the cap are
    # dropped, and deduplication is keyed on the representation the model sees,
    # so lowering the cap or dropping the chiral tag moves molecules between
    # splits as surely as changing the seed does.
    SPLIT_IDENTITY_KEYS = (
        "strategy",
        "seed",
        "train_frac",
        "valid_frac",
        "max_n_nodes",
        "use_chirality",
    )

    # Changing one of these changes the HDF contents but not which molecule is
    # in which split. A rebuild from the same .smi files is correct and harms
    # nothing; only resuming a half-built HDF5 is wrong, so this returns False
    # rather than raising.
    VOCABULARY_KEYS = (
        "atom_types",
        "formal_charge",
        "imp_H",
        "chirality",
        "use_aromatic_bonds",
        # Beside `use_aromatic_bonds` since 2026-12-15, and absent before it.
        # Both set `n_edge_features` and so the width of every stored edge
        # tensor, so flipping either makes a half-built HDF5 unresumable in
        # exactly the same way; listing one and not the other meant a corpus
        # rebuilt with dative bonds newly on resumed on top of rows written
        # without them.
        "use_dative_bonds",
        "use_canon",
        "use_explicit_H",
        "ignore_H",
        "decoding_route",
    )

    def _guard_existing_split(self, split_dir: str) -> bool:
        """
        Decide whether an existing split set may be resumed, and raise if the
        split itself would be silently redefined.

        Returns False when there is no recorded split, which is a first build,
        or when the feature vocabulary has changed, which makes a half-built
        HDF5 unresumable but is otherwise harmless. Returns True when the
        recorded split and vocabulary both match, which is the legitimate
        re-run.

        Raises when a split-identity key differs. Rebuilding a split set under
        different parameters used to move the previous splits into
        ``_previous_run_<timestamp>/`` and write new ones, so a model trained
        against one split was then evaluated against another's test set with
        nothing failing. A split set is identified by split_type, seed,
        train_frac and valid_frac; changing any of them means a new dataset.
        """
        recorded = Path(split_dir) / "preprocessing.yaml"
        if not recorded.exists():
            return False

        with open(recorded) as f:
            saved = yaml.safe_load(f)
        saved.update(saved.pop("split", {}))

        # `strategy` is this file's name for split_type; the rest read straight
        # off constants. The file also holds bookkeeping written after the fact
        # (`run_info`, the split counts), which has no counterpart on
        # `constants` and would make every re-run look like a mismatch.
        current = {"strategy": self.constants.split_type}

        def differing(keys) -> dict:
            return {
                key: (saved[key], current.get(key, getattr(self.constants, key, None)))
                for key in keys
                if key in saved
                and saved[key] != current.get(key, getattr(self.constants, key, None))
            }

        redefined = differing(self.SPLIT_IDENTITY_KEYS)
        if redefined:
            lines = "\n".join(
                f"  {k}: recorded={v[0]!r}, this job={v[1]!r}"
                for k, v in redefined.items()
            )
            raise ValueError(
                f"{recorded} records a different split set than this job "
                "declares, and rebuilding it in place would leave every model "
                "already trained on it evaluated against a different test "
                f"split.\n  Mismatched keys:\n{lines}\n"
                "A split set is identified by split_type, seed, train_frac and "
                "valid_frac. Point this job at a new dataset_dir, or restore "
                "the parameters this split was built with."
            )

        stale_vocabulary = differing(self.VOCABULARY_KEYS)
        if stale_vocabulary:
            lines = "\n".join(
                f"  {k}: recorded={v[0]!r}, this job={v[1]!r}"
                for k, v in stale_vocabulary.items()
            )
            print(
                "* The split is unchanged but the feature vocabulary is not, so "
                "the existing HDF5 cannot be resumed and will be rebuilt from "
                f"the same splits.\n  Changed keys:\n{lines}",
                flush=True,
            )
            return False

        return True

    def _resolve_split_paths(self) -> None:
        """
        Point the split path attributes at the files that are actually there.

        Called again after `preprocess_phase` writes the splits, because the
        format is not known until then: `constants.training_set` is resolved
        when the config is, which is before any split file exists, so
        `config.split_file` could only return its `.smi` fallback. On an SDF
        corpus that left every `os.path.exists` check below False and
        preprocessing split the corpus and then decomposed nothing, exiting 0.
        """
        split_dir = self.constants.split_dir
        self.train_smi_path = config.split_file(split_dir, "train")
        self.valid_smi_path = config.split_file(split_dir, "valid")
        self.test_smi_path = config.split_file(split_dir, "test")
        self.train_h5_path = str(Path(self.train_smi_path).with_suffix(".h5"))
        self.valid_h5_path = str(Path(self.valid_smi_path).with_suffix(".h5"))
        self.test_h5_path = str(Path(self.test_smi_path).with_suffix(".h5"))

    def preprocess_phase(self) -> None:
        """
        Preprocesses all the datasets (validation, training, and testing).

        If ``constants.smiles_file`` is set, the single SMILES file is first
        split into train/valid/test using the chosen strategy
        (``constants.split_type``).  Otherwise the three .smi files are expected
        to already exist in the dataset directory (Mode B).
        """
        split_dir = self.constants.split_dir
        os.makedirs(split_dir, exist_ok=True)

        # Only Mode A splits, so only Mode A can drop anything for being too
        # large; the other routes take the .smi files as given.
        self.n_oversized = 0
        self.split_counts = None

        smiles_file = getattr(self.constants, "smiles_file", None)
        sdf_file = getattr(self.constants, "sdf_file", None)

        # Runs unconditionally, not only under restart: a mismatch against an
        # existing split set is fatal however the job was launched, because the
        # harm is overwriting a split other jobs have already been evaluated
        # against. `restart` then decides only whether to resume this split's
        # half-built HDF files or rebuild them.
        existing = self._guard_existing_split(split_dir)
        restart = self.constants.restart and existing
        if self.constants.restart and not existing:
            print(
                "* restart=True but no preprocessing.yaml found in "
                f"{split_dir} — starting fresh.",
                flush=True,
            )

        if not restart:
            # Leftover files from a previous run are overwritten rather than
            # moved aside: the HDF writer opens with mode "w" unless it is
            # resuming, and `_guard_existing_split` has already raised if this
            # run would redefine the split set, so whatever is here was built
            # from the same split parameters and is about to be rebuilt
            # identically. Copying it into `_previous_run_<timestamp>/` first
            # doubled the dataset's size on every re-run and preserved nothing.
            #
            # --- Mode A: split a single corpus file ---
            # Two formats, one of them mandatory for metal-organic molecules;
            # `config.resolve` has already refused a config that sets both.
            if sdf_file:
                self.n_oversized, self.split_counts = split_sdf_file(
                    sdf_file=sdf_file,
                    split_dir=split_dir,
                    split_type=self.constants.split_type,
                    train_frac=self.constants.train_frac,
                    valid_frac=self.constants.valid_frac,
                    seed=self.constants.seed,
                    max_n_nodes=self.constants.max_n_nodes,
                    condition_dim=self.constants.condition_dim,
                )
            elif smiles_file:
                self.n_oversized, self.split_counts = split_smiles_file(
                    smiles_file=smiles_file,
                    split_dir=split_dir,
                    split_type=self.constants.split_type,
                    train_frac=self.constants.train_frac,
                    valid_frac=self.constants.valid_frac,
                    seed=self.constants.seed,
                    max_n_nodes=self.constants.max_n_nodes,
                    condition_dim=self.constants.condition_dim,
                    conditioning=getattr(self.constants, "conditioning", None),
                    use_chirality=self.constants.use_chirality,
                )
            else:
                # --- Mode B: verify all three .smi files are present ---
                missing = [
                    name
                    for name in ("train", "valid", "test")
                    if not os.path.exists(config.split_file(split_dir, name))
                ]
                if missing:
                    raise FileNotFoundError(
                        f"The following required file(s) are missing from "
                        f"{split_dir}:\n"
                        + "".join(f"  - {m}\n" for m in missing)
                        + "\nSet 'smiles_file' in your params.json for "
                        "automatic splitting, or provide the missing files."
                    )
            # The splits exist now, so their format is known. `split_file`
            # could only return its `.smi` fallback when the config was
            # resolved, and on an SDF corpus that left all three checks below
            # False: preprocessing split the corpus, decomposed nothing and
            # exited 0.
            self._resolve_split_paths()

            if os.path.exists(self.valid_smi_path):
                self.preprocess_valid_data()
            if os.path.exists(self.test_smi_path):
                self.preprocess_test_data()
            if os.path.exists(self.train_smi_path):
                self.preprocess_train_data()

        else:  # resume an interrupted preprocessing job with matching params
            self._resolve_split_paths()

            # Which split to resume from, decided by the restart index file
            # rather than by a `.h5.chunked` intermediate. That intermediate is
            # gone: the HDF datasets are now created compressed and resizable
            # and written in one pass, so there is no separate in-progress file
            # to look for, and the three branches that looked for one were dead
            # -- every resume fell through to the "no in-progress HDF files"
            # error.
            #
            # `DataProcessor` writes `index.restart` while a split is in
            # progress and removes it when that split finishes, and the splits
            # are always processed valid, then test, then train. So the file's
            # presence means the last .h5 on disk is the incomplete one, and its
            # absence means everything on disk is complete.
            order = (
                ("valid", self.valid_smi_path, self.valid_h5_path),
                ("test", self.test_smi_path, self.test_h5_path),
                ("train", self.train_smi_path, self.train_h5_path),
            )
            # A `<split>.h5` exists only once its write completed, because
            # `DataProcessor.preprocess` builds it as `<split>.h5.partial` and
            # moves it into place at the end. So the `.partial` is the
            # in-progress marker and is a stronger one than `index.restart`:
            # it names WHICH split was interrupted, and it cannot be left
            # behind by a split that finished.
            partial = [name for name, _, h5 in order if os.path.exists(h5 + ".partial")]
            written = [name for name, _, h5 in order if os.path.exists(h5)]
            if partial:
                resume_from = partial[0]
            elif len(written) == 3:
                print(
                    "-- All three HDF files appear complete. Nothing to resume.",
                    flush=True,
                )
                resume_from = None
            elif written:
                resume_from = [name for name, _, _ in order if name not in written][0]
            else:
                raise ValueError(
                    "restart=True but no HDF files were found in "
                    f"{split_dir}. Set 'restart': false to start from scratch."
                )

            if resume_from is not None:
                print(f"-- Resuming preprocessing from '{resume_from}'.", flush=True)
                reached = False
                for name, smi_path, _ in order:
                    reached = reached or name == resume_from
                    if not reached or not os.path.exists(smi_path):
                        continue
                    {
                        "valid": self.preprocess_valid_data,
                        "test": self.preprocess_test_data,
                        "train": self.preprocess_train_data,
                    }[name]()

        self._preprocess_figure()

    def _preprocess_figure(self) -> None:
        """
        The heavy-atom distribution with `max_nodes` marked, and the molecule
        count per split.

        `max_nodes` is the one preprocessing parameter taken from the data
        rather than chosen, so the figure that shows where it falls in the
        distribution is the one that justifies it -- a tail past the line is
        molecules the representation cannot hold.

        A `preprocess` job writes no metrics.json, so this is the only output it
        produces beyond the HDF5 and the splits.
        """
        import parameters.load as load

        from metrics import _figures

        # Through `load.molecules`, which dispatches on the split's format.
        # `metrics._run.read_smiles` splits each line on whitespace and keeps
        # the first token, so on an SDF split it returns one "molecule" per
        # line of the connection table and the figure is drawn from nonsense.
        splits = {}
        for name, path in (
            ("train", self.train_smi_path),
            ("validation", self.valid_smi_path),
            ("test", self.test_smi_path),
        ):
            if not os.path.exists(path):
                splits[name] = []
                continue
            splits[name] = [
                mol.GetNumHeavyAtoms()
                for mol in load.molecules(path)
                if mol is not None
            ]

        for figure in _figures.preprocess_figures(
            self.constants.results_dir,
            splits,
            self.constants.max_n_nodes,
            self.constants.split_type,
            self.constants.seed,
        ):
            print(f"* Figure written to {figure}", flush=True)

    def training_phase(self) -> None:
        """
        Trains model and generates graphs.
        """
        print("* Setting up training job.", flush=True)
        self.train_dataloader = self.get_dataloader(
            hdf_path=self.train_h5_path, data_description="training set"
        )
        self.valid_dataloader = self.get_dataloader(
            hdf_path=self.valid_h5_path, data_description="validation set"
        )

        self.load_training_set_properties()
        self.analyzer = Analyzer(
            valid_dataloader=self.valid_dataloader,
            train_dataloader=self.train_dataloader,
            start_time=self.start_time,
            create_tensorboard=self.constants.use_tensorboard,
        )
        if not self.constants.restart:
            self._backup_stale_job_files()
        self.create_output_files()

        start_epoch, end_epoch = self.define_model_and_optimizer()

        print("* Beginning training.", flush=True)
        for epoch in range(start_epoch, end_epoch):
            self.current_epoch = epoch
            avg_train_loss = self.train_epoch()
            avg_valid_loss = self.validation_epoch()

            util.write_training_status(
                tb_writer=self.analyzer.tb_writer,
                epoch=self.current_epoch,
                lr=self.optimizer.param_groups[0]["lr"],
                training_loss=avg_train_loss,
                validation_loss=avg_valid_loss,
            )

            _ = self.evaluate_model(model_to_evaluate=self.model)

            if util.stop_requested():
                # Leaving the loop rather than raising: the final save below
                # and `evaluate_training` are what make an interrupted run
                # usable, and both sit after it. `current_epoch` is the step
                # the restart resumes from, and the save below names the file
                # after it, which is how `get_restart_epoch` finds it.
                print(
                    f"* Stopping on {util.stop_signal_name()} after epoch "
                    f"{self.current_epoch} of {end_epoch - 1}. Writing the "
                    "checkpoint and the training metrics, then exiting.",
                    flush=True,
                )
                break

        # Checkpoints are otherwise written only by `evaluate_model`, on the
        # `sample_every` schedule, so a run with fewer epochs than
        # `sample_every` trained a model, reported success and saved nothing.
        # CLAUDE.md says this job type produces a checkpoint; this is the one
        # that guarantees it exists.
        final_path = (
            f"{self.constants.checkpoints_dir}model_restart_{self.current_epoch}.pth"
        )
        if not os.path.exists(final_path):
            print(
                f"* Saving final model state at Epoch {self.current_epoch}.", flush=True
            )
            util.save_checkpoint(
                {
                    "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict(),
                    # So a run stopped by a signal resumes from the epoch it
                    # actually reached rather than from `epochs`.
                    "step": self.current_epoch,
                },
                final_path,
            )

        from metrics import _run as metrics_run

        metrics_run.evaluate_training(
            self.constants,
            model=self.model,
            train_wall_clock_s=time.time() - self.start_time,
        )

        self.print_time_elapsed()

    def generation_phase(self) -> None:
        """
        Generates molecules using a pre-trained model.
        """
        print("* Setting up generation job.", flush=True)
        self._backup_stale_generation_files()
        self.load_training_set_properties()
        self.analyzer = Analyzer(
            valid_dataloader=None, train_dataloader=None, start_time=self.start_time
        )

        model_path = self.constants.pretrained_model_path

        os.makedirs(self.constants.results_dir + "generation/", exist_ok=True)

        print(f"* Loading model from: {model_path}", flush=True)
        self.model = self.create_model()
        self.model = util.load_saved_model(model=self.model, path=model_path)

        self.model.eval()
        generation_started = time.time()
        with torch.no_grad():
            self.sample_molecules(n_samples=self.constants.n_samples)

        self._concatenate_generation_batches()
        generation_seconds = time.time() - generation_started

        # Everything already written is safe at this point: the molecules are
        # on disk and this is the last step of the job.
        # delta_nll scores held-out molecules under each condition, which is a
        # model property and needs the model still loaded. Outside the
        # inference timing on purpose: it is not part of generating a sample
        # and would inflate inference_s_per_10k by the cost of k passes over
        # the test split.
        per_class_nll: dict = {}
        if getattr(self.constants, "condition_classes", None):
            with torch.no_grad():
                per_class_nll = self.per_class_nll()

        from metrics import _run as metrics_run

        metrics_run.evaluate_generation(
            self.constants,
            generated_smiles=metrics_run.read_smiles(
                f"{self.constants.results_dir}molecules.smi"
            ),
            model=self.model,
            inference_seconds=generation_seconds,
            n_generated_raw=getattr(self, "n_generated_raw", None),
            per_class_nll=per_class_nll,
        )

        self.print_time_elapsed()

    def testing_phase(self) -> None:
        """
        Evaluates model using test set data.
        """
        self.train_dataloader = self.get_dataloader(self.train_h5_path, "training set")
        self.valid_dataloader = self.get_dataloader(
            self.valid_h5_path, "validation set"
        )
        self.test_dataloader = self.get_dataloader(self.test_h5_path, "test set")
        self.load_training_set_properties()
        self.analyzer = Analyzer(
            valid_dataloader=self.valid_dataloader,
            train_dataloader=self.train_dataloader,
            start_time=self.start_time,
        )
        model_path = self.constants.pretrained_model_path
        print(f"* Loading model from: {model_path}", flush=True)
        self.model = self.create_model()
        self.model = util.load_saved_model(model=self.model, path=model_path)

        self.model.eval()
        with torch.no_grad():
            self.sample_molecules(n_samples=self.constants.n_samples, evaluation=True)

            print("* Evaluating model.", flush=True)
            self.analyzer.model = self.model
            self.analyzer.test_dataloader = self.test_dataloader
            scores = self.analyzer.evaluate_model(
                likelihood_per_action=self.likelihood_per_action
            )

        from metrics import _run as metrics_run

        metrics_run.evaluate_model_scoring(
            self.constants,
            nll={
                key: scores[key] for key in ("nll_train", "nll_validation", "nll_test")
            },
            uc_jsd=scores["uc_jsd"],
            model=self.model,
        )

        self.print_time_elapsed()

    def evaluate_model(
        self, model_to_evaluate: torch.nn.Module, label: str = ""
    ) -> Union[float, None]:
        """
        Evaluates model.

        For regular training jobs, evaluates the model every `sample_every`
        epochs by calculating the UC-JSD from generated structures. Saves model
        scores in `validation.log` and then saves model state.

        For fine-tuning jobs, evaluates the model every time function is called
        (i.e., every fine-tuning step) by computing the score of molecules
        generated by the specified model.

        Args:
        ----
            model_to_evaluate (torch.nn.Module) : Specific model to evaluate
                                                  (e.g. SummationMPNN).
            label (str)                         : Label to use for saving generated
                                                  structures from a specific graph
                                                  generation step.

        Returns:
        -------
            score (float) : Model score for fine-tuning job, otherwise simply None.
        """
        if self.constants.job_type == "goal_directed":
            model_to_evaluate.eval()
            with torch.no_grad():
                # Unmetered, because this batch is the agent measuring itself
                # rather than optimization spend. `ScoringFunction.unmetered`
                # was written for exactly this and had no caller, so every
                # reporting sample was charged to the oracle budget: with
                # `rl_eval_every: 5` and `rl_batch_size: 256` that is a 256
                # molecule batch per 5 steps, and those molecules also entered
                # `_composite_log`, which `compute_at_budget_metrics`
                # integrates. So `best_at_1k` could be a molecule the reporting
                # sample produced, `auc_top10` integrated an x-axis counting
                # reporting spend, and `vs_delta_top10_at_*` compared against a
                # screening baseline that spends its whole budget on candidates
                # -- i.e. the matched-budget comparison was not matched.
                with self.scoring_function.unmetered():
                    _, score = self.sample_molecules_rl(
                        model_a=model_to_evaluate,
                        model_b=self.prior_model,
                        tb_writer=self.analyzer.tb_writer,
                        is_agent=True,
                        model_a_label=label,
                    )

                print(
                    f"* Saving model state at Epoch {self.current_epoch}.", flush=True
                )
                model_path = (
                    f"{self.constants.checkpoints_dir}"
                    f"model_restart_{self.current_epoch}.pth"
                )
                util.save_checkpoint(
                    obj={
                        "model": model_to_evaluate.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "scheduler": self.scheduler.state_dict(),
                        # What the budget-capped loop needs to resume its spend
                        # rather than start a second budget from zero.
                        "oracle_calls": self.oracle_calls,
                        "step": self.current_epoch,
                    },
                    path=model_path,
                )

        elif self.current_epoch % self.constants.sample_every == 0:
            model_to_evaluate.eval()  # sets layers to eval mode (e.g. norm, dropout)
            with torch.no_grad():  # deactivates autograd engine
                self.sample_molecules(
                    n_samples=self.constants.n_samples, evaluation=True
                )
                score = None

                print(
                    f"* Saving model state at Epoch {self.current_epoch}.", flush=True
                )
                model_path = (
                    f"{self.constants.checkpoints_dir}"
                    f"model_restart_{self.current_epoch}.pth"
                )
                # Save optimizer/scheduler alongside the weights so a restart
                # resumes Adam's moments and the LR cycle instead of silently
                # resetting both (the RL branch above already does this).
                util.save_checkpoint(
                    obj={
                        "model": model_to_evaluate.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "scheduler": self.scheduler.state_dict(),
                    },
                    path=model_path,
                )

                print("* Evaluating model.", flush=True)
                self.analyzer.model = model_to_evaluate
                self.analyzer.evaluate_model(
                    likelihood_per_action=self.likelihood_per_action
                )

        else:
            # score not computer, so use placeholder
            util.write_training_status(tb_writer=self.analyzer.tb_writer, score="NA")
            score = None

        return score

    def rl_training_phase(self) -> None:
        """
        Fine-tunes model (`self.prior_model`) via policy gradient reinforcement
        learning (`self.agent_model`).
        """
        print("* Setting up RL fine-tuning job.", flush=True)
        self.load_training_set_properties()

        self.analyzer = Analyzer(
            valid_dataloader=None,
            train_dataloader=None,
            start_time=self.start_time,
            create_tensorboard=self.constants.use_tensorboard,
        )

        if not self.constants.restart:
            self._backup_stale_job_files()
        self.create_output_files()

        # define the scoring function to be used
        self.scoring_function = ScoringFunction(constants=self.constants)

        start_step, end_step = self.define_model_and_optimizer()

        # set current_epoch before the pre-fine-tuning evaluation so that the
        # checkpoint is saved with the correct step number (not None)
        self.current_epoch = start_step

        # evaluate model before fine-tuning
        score = self.evaluate_model(
            model_to_evaluate=self.agent_model, label="pre-fine-tuning"
        )
        self._seed_best_avg_score(score)

        # for fresh starts, create the log; for restarts, append to it
        self.analyzer.save_metrics(
            step=start_step, score=score, append=self.constants.restart
        )

        print("* Begin learning.", flush=True)

        accum = self.constants.accumulation_steps
        self.agent_model.zero_grad()
        self.optimizer.zero_grad()
        accum_counter = 0

        for step in range(start_step, end_step):
            self.current_epoch = step
            loss, score_a = self.rl_training_step()

            # scale loss and accumulate gradients
            (loss / accum).backward()
            accum_counter += 1

            if accum_counter % accum == 0:
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                accum_counter = 0

            util.write_training_status(
                tb_writer=self.analyzer.tb_writer,
                epoch=step,
                lr=self.optimizer.param_groups[0]["lr"],
                training_loss=loss.detach(),
                score=torch.mean(score_a).item(),
            )

            # Evaluate when either cadence is due: the logged trajectory
            # follows `rl_eval_every` and the best agent follows
            # `rl_best_agent_every`, and the two are independent settings.
            due_eval = step % self.constants.sample_every == 0
            due_best = step % int(self.constants.rl_best_agent_every) == 0
            if due_eval or due_best:
                score = self.evaluate_model(
                    model_to_evaluate=self.agent_model, label="eval"
                )
                if due_eval:
                    self.analyzer.save_metrics(step=step, score=score)
                self._maybe_update_best_agent(step, score)

            if util.stop_requested():
                self.stopped_on_signal = True
                print(
                    f"* Stopping on {util.stop_signal_name()} after learning "
                    f"step {step} of {end_step - 1}. Writing the checkpoint, "
                    "the optimization log and the metrics, then exiting.",
                    flush=True,
                )
                util.save_checkpoint(
                    {
                        "model": self.agent_model.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "scheduler": self.scheduler.state_dict(),
                        "step": step,
                    },
                    f"{self.constants.checkpoints_dir}model_restart_{step}.pth",
                )
                break

        # flush any remaining accumulated gradients at end of training
        if accum_counter > 0:
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

        self._write_optimization_log()
        # Unconditionally, so this job type always leaves the model it produced
        # on disk even when no step ever beat the initial score.
        self._save_agent("final_agent", self.agent_model, step=step)
        self._write_goal_directed_metrics()

        self.print_time_elapsed()

    def _write_goal_directed_metrics(self) -> None:
        """metrics.json and report.html for a goal-directed run."""
        from metrics import _run as metrics_run

        log_path = Path(self.constants.results_dir) / "optimization_log.jsonl"
        optimization_log: list = []
        if log_path.exists():
            for line in log_path.read_text().splitlines():
                if line.strip():
                    entry = json.loads(line)
                    optimization_log.append((entry["oracle_calls"], entry["score"]))

        metrics_run.evaluate_goal_directed(
            self.constants,
            generated_smiles=self.rl_smiles,
            n_generated=self.rl_n_generated,
            scores=self.rl_scores,
            optimization_log=optimization_log,
            model=self.agent_model,
            train_wall_clock_s=time.time() - self.start_time,
            # So `auc_top10` is normalized by what the run spent rather than
            # by the budget it stopped short of. A signal stop leaves the same
            # short curve as a stall, so it sets the same flag; the two are
            # distinguished in the log line that reports the stop, not here.
            stalled_under_budget=self.stalled_under_budget or self.stopped_on_signal,
        )

    def constrained_rl_training_phase(self) -> None:
        """
        Oracle-budget-constrained RL fine-tuning.

        Runs the same augmented log-likelihood RL loop as rl_training_phase() but
        counts oracle calls instead of epochs. Saves checkpoints at milestones
        specified by ``constants.checkpoint_oracle_counts`` and stops once the
        total oracle calls exceed ``constants.oracle_budget``. After training,
        evaluates all saved checkpoints with a full metrics suite.

        Oracle calls are counted as: one oracle call = one molecule scored by the
        surrogate model during a training step (agent batch only).
        """
        print("* Setting up constrained_rl fine-tuning job.", flush=True)
        self.load_training_set_properties()

        self.analyzer = Analyzer(
            valid_dataloader=None,
            train_dataloader=None,
            start_time=self.start_time,
            create_tensorboard=self.constants.use_tensorboard,
        )

        if not self.constants.restart:
            self._backup_stale_job_files()
        self.create_output_files()

        self.scoring_function = ScoringFunction(constants=self.constants)

        self.define_model_and_optimizer()

        # The spend and the step this run starts from. Both were hard-coded to
        # zero, and `start_step` was bound from `define_model_and_optimizer`
        # and never read, so a campaign killed at 99% and restarted spent a
        # SECOND full budget and resumed a part-consumed OneCycleLR with a
        # whole budget's worth of steps left to take -- which is the
        # "Tried to step N times" failure the scheduler sizing was written to
        # prevent. The scoring function's counter is per process, so the
        # pre-restart spend is carried as an offset rather than read from it.
        #
        # One honest limit: the oracle cache is per process too, so a molecule
        # scored before the restart is charged again when the resumed run meets
        # it. The offset is the accounting that was missing; it does not make a
        # restarted campaign identical to an uninterrupted one.
        if self.constants.restart:
            if self._resumed_oracle_calls is None or self._resumed_step is None:
                raise RuntimeError(
                    "This budget-capped job was asked to restart from "
                    f"{self.constants.checkpoints_dir}model_restart_"
                    f"{self.restart_epoch}.pth, which records no `oracle_calls` "
                    "and no `step`.\n"
                    "Checkpoints written before 2026-10-29 carry neither, and "
                    "resuming from one would spend a second full oracle budget "
                    "of "
                    f"{self.constants.oracle_budget} calls against a scheduler "
                    "sized for one.\n"
                    "Either start the campaign fresh (unset `restart`) or "
                    "resume from a checkpoint written by the current code."
                )
            oracle_calls_before_restart = int(self._resumed_oracle_calls)
            start_step = int(self._resumed_step)
            print(
                f"-- Resuming at step {start_step} with "
                f"{oracle_calls_before_restart} of "
                f"{self.constants.oracle_budget} oracle calls already spent.",
                flush=True,
            )
            # The pre-restart curve, so the log is not truncated to this
            # process's share of it.
            log_path = Path(self.constants.results_dir) / "optimization_log.jsonl"
            if log_path.exists():
                # Kept as whole records rather than reduced to (calls, score)
                # pairs, so a restarted campaign's log keeps the molecule and
                # the per-component values of its pre-restart half instead of
                # rewriting that half without them.
                self._preserved_log = [
                    json.loads(line)
                    for line in log_path.read_text().splitlines()
                    if line.strip()
                ]
        else:
            oracle_calls_before_restart = 0
            start_step = 0

        oracle_calls = oracle_calls_before_restart
        self.oracle_calls = oracle_calls

        # Sorted list of checkpoint milestones still to save
        checkpoint_milestones = sorted(self.constants.checkpoint_oracle_counts)
        # A milestone already crossed before the restart is not written twice.
        remaining_milestones = [
            m for m in checkpoint_milestones if m > oracle_calls_before_restart
        ]

        self.current_epoch = start_step

        # Pre-fine-tuning evaluation
        score = self.evaluate_model(
            model_to_evaluate=self.agent_model, label="pre-fine-tuning"
        )
        self._seed_best_avg_score(score)
        self.analyzer.save_metrics(step=0, score=score, append=self.constants.restart)

        print("* Begin constrained_rl learning.", flush=True)
        print(
            f"* Oracle budget: {self.constants.oracle_budget} calls, "
            f"batch_size: {self.constants.batch_size}",
            flush=True,
        )

        accum = self.constants.accumulation_steps
        self.agent_model.zero_grad()
        self.optimizer.zero_grad()
        accum_counter = 0
        step = start_step
        # A step that adds no NEW unique molecule does not advance the budget,
        # because an oracle call is one unique canonical SMILES and cache hits
        # are free. Mode collapse onto a handful of molecules -- the expected
        # outcome of RL against a cheap surrogate, and what the diversity
        # metrics exist to detect -- therefore stalled this loop entirely: the
        # condition below never became false and the job spun until SLURM killed
        # it at walltime, losing the final agent and the metrics both, since
        # they are written after the loop.
        stalled_steps = 0
        # Generous, because a slow-but-progressing run is not a stalled one: a
        # near-converged agent can go many steps between new molecules and still
        # reach its budget. This bounds the pathological case rather than
        # policing efficiency.
        max_stalled_steps = 100

        while oracle_calls < self.constants.oracle_budget:
            self.current_epoch = step
            calls_before_step = oracle_calls
            loss, score_a = self.rl_training_step()

            # Ask the scoring function how many evaluations were actually
            # consumed.  Adding `batch_size` per step both ignored cache hits
            # and missed the second (best-agent-so-far) batch each step scores.
            # Its counter covers this process only, so a resumed run adds what
            # was already spent before it.
            oracle_calls = (
                oracle_calls_before_restart + self.scoring_function.oracle_calls
            )
            self.oracle_calls = oracle_calls

            if oracle_calls > calls_before_step:
                stalled_steps = 0
            else:
                stalled_steps += 1
                if stalled_steps >= max_stalled_steps:
                    # Stop the loop rather than raise. The budget is a cap on
                    # what the campaign may spend, not a quota it must spend,
                    # and an agent that cannot produce a molecule the oracle has
                    # not already scored has finished optimizing. Raising here
                    # would destroy exactly what this guard exists to protect:
                    # `_write_goal_directed_metrics` and the final agent are
                    # written after this loop, so the old behavior -- spin until
                    # SLURM kills the job at walltime -- lost both, and so would
                    # an exception.
                    self.stalled_under_budget = True
                    print(
                        "* Stopping: the agent produced no molecule the oracle "
                        f"had not already scored for {max_stalled_steps} "
                        f"consecutive learning steps, at step {step} with "
                        f"{oracle_calls} of {self.constants.oracle_budget} "
                        "oracle calls spent. The budget cannot advance, so the "
                        "loop would not terminate. This is mode collapse onto a "
                        "small set of molecules: read `top100_scaffold_count` "
                        "(or `top100_warhead_scaffold_count` on a bifunctional "
                        "dataset), and treat the reported budget as "
                        f"{oracle_calls} rather than "
                        f"{self.constants.oracle_budget}.",
                        flush=True,
                    )
                    break

            (loss / accum).backward()
            accum_counter += 1

            if accum_counter % accum == 0:
                self.optimizer.step()
                self._step_budget_scheduler()
                self.optimizer.zero_grad()
                accum_counter = 0

            util.write_training_status(
                tb_writer=self.analyzer.tb_writer,
                epoch=step,
                lr=self.optimizer.param_groups[0]["lr"],
                training_loss=loss.detach(),
                score=torch.mean(score_a).item(),
            )

            # Periodic evaluation, on either cadence. See the supervised RL
            # loop above: the best agent has its own interval.
            due_eval = step % self.constants.sample_every == 0
            due_best = step % int(self.constants.rl_best_agent_every) == 0
            if due_eval or due_best:
                score = self.evaluate_model(
                    model_to_evaluate=self.agent_model, label="eval"
                )
                if due_eval:
                    self.analyzer.save_metrics(step=step, score=score)
                self._maybe_update_best_agent(step, score)

            # Save checkpoint when a milestone is crossed
            while remaining_milestones and oracle_calls >= remaining_milestones[0]:
                milestone = remaining_milestones.pop(0)
                ckpt_path = (
                    f"{self.constants.checkpoints_dir}checkpoint_oracle_{milestone}.pth"
                )
                print(
                    f"* Saving oracle checkpoint at {milestone} oracle calls "
                    f"(step {step}).",
                    flush=True,
                )
                util.save_checkpoint(
                    {
                        "model": self.agent_model.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "scheduler": self.scheduler.state_dict(),
                        "oracle_calls": oracle_calls,
                        "step": step,
                    },
                    ckpt_path,
                )
                self._write_optimization_log()

            if util.stop_requested():
                self.stopped_on_signal = True
                print(
                    f"* Stopping on {util.stop_signal_name()} at step {step} "
                    f"with {oracle_calls} of {self.constants.oracle_budget} "
                    "oracle calls spent. Writing the checkpoint, the "
                    "optimization log and the metrics, then exiting.",
                    flush=True,
                )
                # `oracle_calls` and `step` are what the restart needs to
                # resume this campaign's spend rather than start a second
                # budget from zero; the guard at the top of this method
                # refuses a checkpoint that carries neither.
                util.save_checkpoint(
                    {
                        "model": self.agent_model.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "scheduler": self.scheduler.state_dict(),
                        "oracle_calls": oracle_calls,
                        "step": step,
                    },
                    f"{self.constants.checkpoints_dir}model_restart_{step}.pth",
                )
                break

            step += 1

        # Flush remaining accumulated gradients
        if accum_counter > 0:
            self.optimizer.step()
            self._step_budget_scheduler()
            self.optimizer.zero_grad()

        if not (self.stopped_on_signal or self.stalled_under_budget):
            print(
                f"* Oracle budget of {self.constants.oracle_budget} calls "
                f"exhausted after {step} steps ({oracle_calls} oracle calls).",
                flush=True,
            )
        self._write_optimization_log()
        # Unconditionally, as in `rl_training_phase`: the campaign's own model
        # on disk, whatever the trajectory did.
        self._save_agent("final_agent", self.agent_model, step=step)
        self._write_goal_directed_metrics()

        self.print_time_elapsed()

    def _write_optimization_log(self) -> None:
        """
        Persists the oracle's (call_count, score) curve to
        ``optimization_log.jsonl`` in the job directory.

        The curve exists only in memory on the `CachedOracle`, so without this
        the PMO-style AUC Top-k cannot be computed after the run: the evaluation
        script found no file and silently reported 0.0.  Nothing is written when
        the scoring function uses no external oracle, since the call-indexed
        curve the metric integrates over is then undefined.
        """
        # The in-memory curve covers this process only. On a restart the
        # pre-restart entries were read back at the top of the budget loop and
        # are written ahead of them, because opening this file in "w" from a
        # resumed run discarded the part of the curve the budget metrics
        # integrate over. Rewriting the whole file each time, rather than
        # appending, keeps this idempotent across the several calls per run.
        log = self._preserved_log + self.scoring_function.optimization_records
        if not log:
            return
        path = self.constants.results_dir + "optimization_log.jsonl"
        with open(path, "w") as f:
            for record in log:
                f.write(json.dumps(record) + "\n")
        print(
            f"* Wrote oracle optimization log ({len(log)} entries) to {path}.",
            flush=True,
        )

    def rl_training_step(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes the RL loss for one training step (one molecule batch).

        Does not call backward or update model weights; gradient accumulation
        and the optimizer step are handled by `rl_training_phase`.

        Returns:
        -------
            loss    (torch.Tensor) : Unscaled scalar RL loss for this step.
            score_a (torch.Tensor) : Per-molecule scores from the agent batch.
        """
        print(f"* Learning step {self.current_epoch}.", flush=True)
        self.agent_model.train()
        self.prior_model.eval()
        self.best_agent_model.eval()

        # generate molecules with agent model
        loss_a, score_a = self.sample_molecules_rl(
            model_a=self.agent_model,
            model_b=self.prior_model,
            tb_writer=self.analyzer.tb_writer,
            is_agent=True,
            model_a_label="agent",
        )

        # generate molecules with best agent so far ("basf")
        loss_b, _ = self.sample_molecules_rl(
            model_a=self.best_agent_model,
            model_b=self.agent_model,
            tb_writer=self.analyzer.tb_writer,
            is_agent=False,
            model_a_label="BASF",
        )

        loss = (1 - self.constants.alpha) * loss_a + self.constants.alpha * loss_b
        return loss, score_a

    def create_output_files(self) -> None:
        """
        Creates output files (with appropriate headers) for new (i.e.
        non-restart) jobs. If restart a job, all new output will be appended
        to existing output files.
        """
        if not self.constants.restart:
            print("* Touching output files.", flush=True)
            # begin writing `convergence.log` file
            util.write_training_status(tb_writer=self.analyzer.tb_writer, append=False)

            # create `generation/` subdirectory to write generation output to
            os.makedirs(self.constants.results_dir + "generation/", exist_ok=True)

    def _seed_best_avg_score(self, score) -> None:
        """
        Start the best-agent comparison from the prior's own score.

        `best_avg_score` was initialized to 0.0 while the pre-fine-tuning score
        was computed and only logged. Every composite score is a product of
        desirabilities in [0, 1], so the first candidate at step
        `rl_best_agent_every` beat 0.0 whatever it was: the update was
        unconditional, and the starting checkpoint -- which is what the agent
        has to improve on for the campaign to mean anything -- was never itself
        a candidate for best agent.
        """
        if score is None:
            return
        self.best_avg_score = float(score)
        print(
            f"* Best-agent score starts at the prior's own {self.best_avg_score:.5f}.",
            flush=True,
        )

    def _maybe_update_best_agent(self, step: int, score) -> None:
        """
        Update the best-agent-so-far on its own cadence, `rl_best_agent_every`.

        CLAUDE.md fixes "best agent updated every 5 learning steps" as a
        hyperparameter, and this used to follow `rl_eval_every` instead,
        because the update sat inside the evaluation branch. `rl_best_agent_every`
        was declared in the defaults, documented, and read by nothing. The two
        coincide at their defaults of 5, so the behavior was correct and the
        parameter was dead; raising `rl_eval_every` to cut evaluation cost
        would silently have changed a fixed hyperparameter.
        """
        if step % int(self.constants.rl_best_agent_every) != 0:
            return
        if score > self.best_avg_score:
            self.best_avg_score = score
            self.best_agent_model = self._freeze(deepcopy(self.agent_model))
            print("-- Updated best model.", flush=True)
            self._save_agent("best_agent", self.best_agent_model, step=step)

    def _step_budget_scheduler(self) -> None:
        """
        Advance the LR cycle, and stop at the end of it rather than raising.

        The budget-capped loop's step count is not knowable in advance.
        `OneCycleLR.total_steps` is sized as `oracle_budget / batch_size`,
        which assumes every step consumes `batch_size` *unique* molecules. An
        oracle call is one unique canonical SMILES and cache hits are free, so
        a step consumes at most that and usually fewer -- and ever fewer as the
        agent converges onto chemistry it has already been scored on. The
        estimate is therefore a lower bound on the number of steps, and
        OneCycleLR raises `Tried to step N times. The specified number of total
        steps is M` the moment it is passed, part-way through a campaign, after
        the budget has been spent.

        This is the failure the sizing comment in `define_model_and_optimizer`
        says it was written to prevent, and it was still live: the branch had
        no smoke test, so nothing exercised it. The caution was recorded in
        `tutorials/goal_directed.md` as a disagreement between the two counters
        rather than as a crash.

        The budget terminates the run, not the schedule, so the cycle completes
        and the learning rate then holds at its final (minimum) value for any
        remaining steps. Said once, not per step, because a silent change to
        the learning-rate schedule is the kind of thing that should appear in a
        log someone reads.
        """
        if self.scheduler.last_epoch < self.scheduler.total_steps - 1:
            self.scheduler.step()
            return
        if not getattr(self, "_lr_cycle_exhausted", False):
            self._lr_cycle_exhausted = True
            print(
                f"* The one-cycle learning-rate schedule completed after "
                f"{self.scheduler.total_steps} optimizer steps and the oracle "
                f"budget is not yet spent, so the learning rate now holds at "
                f"its final value. The cycle is sized from "
                f"oracle_budget / batch_size, which assumes every step "
                f"consumes batch_size UNIQUE molecules; cache hits make the "
                f"real number of steps larger.",
                flush=True,
            )

    def _save_agent(self, name: str, model, *, step: int) -> None:
        """
        Write an agent to `checkpoints/<name>.pth`, with the step and score.

        CLAUDE.md names the best agent twice -- as what an experiment's final
        sampling job draws from, and as the model the generation-quality
        metrics are computed over, "because that is the model you would
        deploy". It existed only as a `deepcopy` in an attribute: there was no
        `torch.save` of it anywhere in the repository, so after a
        10,000-call campaign the only thing on disk to point a `generate`
        job's `pretrained_model_path` at was a mid-run budget milestone.

        The supervised path learned this already -- see the final save in
        `training_phase`, added after a run "trained a model, reported success
        and saved nothing". Neither RL loop had it.
        """
        path = f"{self.constants.checkpoints_dir}{name}.pth"
        util.save_checkpoint(
            obj={
                "model": model.state_dict(),
                "step": step,
                "score": float(self.best_avg_score),
            },
            path=path,
        )

    def _drop_conditions(self, condition_vector):
        """
        Replace the condition with zeros for a fraction of the batch's rows.

        Not A regularizer, though it looks like one. Every conditional metric
        is reported against an unconditional baseline, which means the same
        model sampled with no condition set. With a one-hot condition, "no
        condition" is the all-zeros vector, and a model trained only on
        one-hot inputs has never seen it: the baseline would then measure what
        the model does when asked a question outside its training
        distribution, and the gap between conditional and baseline -- which is
        the entire claim -- would be partly an artifact of that.

        Dropping the condition on `condition_dropout` of the training examples
        makes the zero vector a legitimate input meaning "unspecified", so the
        baseline becomes a real measurement and the model keeps a usable
        unconditional mode.

        Training only. Validation keeps its conditions, because model
        selection should choose the best conditional model rather than the
        best average of two modes.

        The rows are drawn from a CPU generator seeded once from the job seed,
        so a rerun of the same job drops the same examples.
        """
        rate = float(getattr(self.constants, "condition_dropout", 0.0) or 0.0)
        if rate <= 0.0 or condition_vector is None:
            return condition_vector
        if getattr(self, "_condition_rng", None) is None:
            self._condition_rng = torch.Generator()
            self._condition_rng.manual_seed(int(self.constants.seed))
        keep = (
            torch.rand(condition_vector.size(0), generator=self._condition_rng) >= rate
        )
        keep = keep.to(condition_vector.device).view(-1, 1).to(condition_vector.dtype)
        return condition_vector * keep

    def _condition_requests(
        self, prop_names: list, sample_conds: dict, n_batches: int
    ) -> list:
        """
        The condition values to request, one dict per generation batch.

        A property whose configured value is the string "from_train" is spread
        across the deciles of its training distribution, so every decile of
        `condition_coverage_<property>` is exercised. Any other value is used
        as given for every batch.

        The requests are written to `results/condition_requests.json` so the
        metrics can attribute each generated molecule to what was asked of it.
        """
        import json as _json

        import numpy as _np

        from metrics._run import read_smiles_with_property

        # A categorical panel asked for as "all_classes" cycles the one-hot
        # across batches. CLAUDE.md reports the categorical metrics as a
        # macro-average over the panel, which needs molecules for every class,
        # and one class per job would mean one job per class and no way to
        # average them in a single metrics.json.
        if isinstance(sample_conds, str):
            if sample_conds.strip().lower() != "all_classes":
                raise ValueError(
                    f"sample_conditions: {sample_conds!r} is not a condition "
                    "request. Give a value per property, or 'all_classes' for "
                    "a categorical panel."
                )
            classes = list(getattr(self.constants, "condition_classes", None) or [])
            if not classes:
                raise ValueError(
                    "sample_conditions: all_classes needs condition_classes "
                    "set to the one-hot panel; without it there is no panel to "
                    "cycle."
                )
            requests = [
                {name: float(name == classes[idx % len(classes)]) for name in classes}
                for idx in range(max(1, n_batches))
            ]
            path = Path(self.constants.results_dir) / "condition_requests.json"
            path.write_text(_json.dumps(requests, indent=2) + "\n")
            return requests

        spread: dict = {}
        for name in prop_names:
            if str(sample_conds[name]).strip().lower() != "from_train":
                continue
            _, values = read_smiles_with_property(self.constants.training_set, name)
            finite = [v for v in values if v is not None and _np.isfinite(v)]
            if len(finite) < 10:
                raise ValueError(
                    f"sample_conditions[{name}] is 'from_train', but the "
                    f"training split at {self.constants.training_set} has "
                    f"{len(finite)} usable {name} values and ten deciles need "
                    "at least ten. Give an explicit value instead."
                )
            # Decile midpoints, so each request sits inside its own bucket.
            spread[name] = [
                float(_np.quantile(finite, q)) for q in _np.arange(0.05, 1.0, 0.1)
            ]

        requests = []
        for idx in range(max(1, n_batches)):
            request = {}
            for name in prop_names:
                if name in spread:
                    request[name] = spread[name][idx % len(spread[name])]
                else:
                    request[name] = float(sample_conds[name])
            requests.append(request)

        path = Path(self.constants.results_dir) / "condition_requests.json"
        path.write_text(_json.dumps(requests, indent=2) + "\n")
        return requests

    def per_class_nll(self) -> dict:
        """
        The model's NLL for each held-out molecule under each class in the panel.

        This is what `delta_nll` aggregates, and it is the one categorical
        metric that is a property of the model rather than of a sample: it asks
        whether a molecule of class p is more likely under condition p than
        under the competing conditions, which needs k forward passes over the
        same molecule with k different condition vectors.

        Returns the shape `metrics._run` expects, or an empty dict when the
        inputs are absent: a preprocessed test HDF5 carrying `condition_vector`
        and a declared `condition_classes`.

        The loader is built unshuffled on purpose. A molecule's NLL is the sum
        over its construction actions, the subgraphs of one molecule are
        contiguous in the HDF5, and the terminate column marks the last of
        them -- so the segmentation only works in file order, and the shuffled
        training loader would silently sum fragments of different molecules.
        """
        classes = list(getattr(self.constants, "condition_classes", None) or [])
        if not classes:
            return {}
        if not os.path.exists(self.test_h5_path):
            print(
                f"-- delta_nll needs a preprocessed test split at "
                f"{self.test_h5_path}, which does not exist; skipping.",
                flush=True,
            )
            return {}

        loader = BlockDataLoader(
            dataset=HDFDataset(self.test_h5_path),
            batch_size=self.constants.batch_size,
            block_size=self.constants.block_size,
            shuffle=False,
            n_workers=0,
            pin_memory=False,
        )
        softmax = torch.nn.Softmax(dim=1)
        one_hots = {
            name: torch.tensor(
                [[float(name == other) for other in classes]],
                dtype=torch.float32,
                device=self.constants.device,
            )
            for name in classes
        }

        per_molecule: dict = {}
        true_labels: list = []
        alternatives: dict = {}
        running = {name: 0.0 for name in classes}
        running_hot: list = []
        index = 0

        print(
            f"* Scoring the test split under each of {len(classes)} conditions "
            "for delta_nll.",
            flush=True,
        )
        with torch.no_grad():
            for batch in loader:
                if self.constants.device != "cpu":
                    batch = [b.to(self.constants.device) for b in batch]
                if len(batch) != 4:
                    print(
                        "-- delta_nll needs a test HDF5 carrying "
                        "condition_vector, and this one yields 3-tuples; "
                        "skipping.",
                        flush=True,
                    )
                    return {}
                nodes, edges, target_output, condition_vector = batch
                renormalized = target_output / torch.sum(
                    target_output, dim=1, keepdim=True
                ).clamp(min=1e-12)
                terminates = target_output[:, -1] > 0

                # One forward pass per class, over the whole batch. The stored
                # condition is replaced rather than ignored: the question is
                # what this molecule's NLL would be had the model been asked
                # for class q.
                nll_by_class = {}
                for name, one_hot in one_hots.items():
                    output = softmax(
                        self.model(
                            nodes,
                            edges,
                            condition_vector=one_hot.expand(nodes.size(0), -1),
                        )
                    )
                    correct = torch.sum(torch.mul(renormalized, output), dim=1)
                    nll_by_class[name] = (
                        -1 * torch.log(correct.clamp(min=1e-12))
                    ).cpu()

                hot = (condition_vector > 0.5).cpu()
                for row in range(nodes.size(0)):
                    for name in classes:
                        value = float(nll_by_class[name][row])
                        if value == value:  # not NaN
                            running[name] += value
                    running_hot.append(hot[row])
                    if not bool(terminates[row]):
                        continue
                    # The molecule ends here: its label is the class its stored
                    # condition vector marks, shared by all of its subgraphs.
                    marks = running_hot[0]
                    labels = [name for i, name in enumerate(classes) if bool(marks[i])]
                    if labels:
                        per_molecule[index] = dict(running)
                        true_labels.append(labels[0])
                        if len(labels) > 1:
                            alternatives[index] = labels[1:]
                        index += 1
                    running = {name: 0.0 for name in classes}
                    running_hot = []

        if not per_molecule:
            return {}
        return {
            "per_molecule": per_molecule,
            "true_labels": true_labels,
            "alternatives": alternatives,
            "n_alternatives_excluded": sum(len(v) for v in alternatives.values()),
        }

    def sample_molecules(self, n_samples: int, evaluation: bool = False) -> None:
        """
        Generates molecular graphs and evaluates them. Generates the graphs in
        batches of either the size of the mini-batches or `n_samples`, whichever
        is smaller.

        Args:
        ----
            n_samples (int)   : How many graphs to generate.
            evaluation (bool) : Indicates whether the model will be evaluated,
                                in which case we will also need the NLL per
                                action for the generated graphs.
        """
        print(f"* Generating {n_samples} molecules.", flush=True)
        # Every caller writes per-batch files here; `generation_phase` created
        # the directory but `testing_phase` did not, so sample_mode="evaluate"
        # died on a missing path after loading the model.
        os.makedirs(self.constants.results_dir + "generation/", exist_ok=True)
        generation_batch_size = min(self.constants.batch_size, n_samples)
        n_generation_batches = math.ceil(n_samples / generation_batch_size)

        # Build condition_vector from sample_conditions when conditioning is active.
        condition_vector = None
        if getattr(self.constants, "condition_dim", 0) > 0:
            sample_conds = getattr(self.constants, "sample_conditions", None)
            if sample_conds is None:
                raise ValueError(
                    "This is a conditional model (condition_dim="
                    f"{self.constants.condition_dim}) but 'sample_conditions' is "
                    'not set; add e.g. {"pLogS": -1.5} to the job config. '
                    "Without it the model would be sampled unconditionally, "
                    "silently ignoring the conditioning it was trained with."
                )
            # Order by the property list the model was trained on -- relying on
            # the JSON key order instead would silently permute the condition
            # vector if the user wrote the keys in a different order.
            conditioning = getattr(self.constants, "conditioning", None) or {}
            prop_names = conditioning.get("properties") or (
                list(getattr(self.constants, "condition_classes", None) or [])
                if isinstance(sample_conds, str)
                else list(sample_conds)
            )
            missing = (
                []
                if isinstance(sample_conds, str)
                else [k for k in prop_names if k not in sample_conds]
            )
            if missing:
                raise ValueError(
                    f"'sample_conditions' is missing value(s) for {missing}; "
                    f"this model was conditioned on {prop_names}."
                )
            # A property may ask for a single value, or for "from_train", which
            # spreads the requests across the deciles of the training
            # distribution. CLAUDE.md defines condition_coverage_<property> as a
            # per-decile success rate reported as ten numbers, and a single
            # broadcast value can only ever populate one decile and leave nine
            # null -- so the metric designed to expose "works only near the
            # middle of the distribution" could never fire.
            per_batch_requests = self._condition_requests(
                prop_names, sample_conds, n_generation_batches
            )
            cond_arr = np.array(
                [float(per_batch_requests[0][k]) for k in prop_names],
                dtype=np.float32,
            )
            condition_vector = torch.tensor(
                cond_arr, device=self.constants.device
            ).unsqueeze(0)

        generator = GraphGenerator(
            model=self.model,
            batch_size=generation_batch_size,
            condition_vector=condition_vector,
        )

        # A batch can come back larger than `batch_size`: observed 30 and 32
        # graphs from a batch_size of 20, so `n_generation_batches` batches can
        # exceed `n_samples`. Every funnel metric divides by `n_samples`, so
        # left untruncated a model with high validity reports validity above
        # 1.0 -- latent at the low validity of a briefly-trained model and
        # firing on exactly the runs worth reporting. Truncate to exactly
        # `n_samples` before anything measures the sample, and keep the raw
        # count so the over-production stays visible rather than hidden.
        n_emitted = 0
        self.n_generated_raw = 0

        # generate graphs in batches
        for idx in range(0, n_generation_batches):
            print("Batch", idx, "of", n_generation_batches)
            if condition_vector is not None:
                # One request per batch, so a stratified run covers the whole
                # distribution without the generator having to carry a
                # different condition per row through a shrinking batch.
                generator.condition_vector = torch.tensor(
                    np.array(
                        [float(per_batch_requests[idx][k]) for k in prop_names],
                        dtype=np.float32,
                    ),
                    device=self.constants.device,
                ).unsqueeze(0)

            # generate one batch of graphs
            graphs, action_likelihoods, final_loglikelihoods, termination = (
                generator.sample()
            )

            self.n_generated_raw += len(graphs)
            room = n_samples - n_emitted
            if len(graphs) > room:
                graphs = graphs[:room]
                final_loglikelihoods = final_loglikelihoods[:room]
                termination = termination[:room]
            # Captured before the increment: this is the index of this batch's
            # first graph in the whole sample, which is what `.valid` indices are
            # numbered from. Deriving it inside the analyzer from the batch index
            # was wrong as soon as two batches differed in length, which the
            # over-production above and the truncation below both cause.
            index_offset = n_emitted
            n_emitted += len(graphs)

            # analyze properties of new graphs and save results
            self.analyzer.evaluate_generated_graphs(
                generated_graphs=graphs,
                loglikelihoods=final_loglikelihoods,
                generation_batch_idx=idx,
                index_offset=index_offset,
            )

            # keep track of NLLs per action; only the first batch's are kept,
            # since evaluating the model needs a few rather than all of them
            if evaluation and idx == 0:
                self.likelihood_per_action = action_likelihoods

            if n_emitted >= n_samples:
                break

    def sample_molecules_rl(
        self,
        model_a: torch.nn.Module,
        model_b: torch.nn.Module,
        tb_writer,
        is_agent: bool = False,
        model_a_label: str = "",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generates molecular graphs during fine-tuning using two different models;
        these can be any pair of models, including the "agent", the "prior", or
        the "best-agent-so-far". The generated structures are then evaluated in
        terms of their validity and uniqueness, for use in the loss function
        (loss is not updated for invalid/duplicate molecules).

        Args:
        ----
            model_a (torch.nn.Module) : The first model, which is used for
                                        generating new molecular graphs.
            model_b (torch.nn.Module) : The second model, which is used only to
                                        compute the likelihood.
            is_agent (bool)           : Indicates if `model_a` is the agent model.
            model_a_label (str)       : Label to use when saving structures generated
                                        from `model_a`.

        Returns:
        -------
            loss_component (torch.Tensor) : Contribution to the loss from the
                                            sampled molecules.
            torch.Tensor : Average score for the sampled molecules.
        """
        n_samples = self.constants.batch_size  # how many molecules to generate

        print(f"* Generating {n_samples} molecules.", flush=True)
        if model_a_label != "":
            print(f"-- Model: {model_a_label}", flush=True)

        # GraphGeneratorRL uses agent_model/prior_model passed to .sample();
        # the constructor's `model` argument is unused during RL generation.
        generator = GraphGeneratorRL(model=None, batch_size=self.constants.batch_size)

        # generate one batch of graphs using `model_a`
        if is_agent:
            graphs, model_a_loglikelihoods, model_b_loglikelihoods, termination = (
                generator.sample(agent_model=model_a, prior_model=model_b)
            )
        else:
            graphs, model_b_loglikelihoods, model_a_loglikelihoods, termination = (
                generator.sample(agent_model=model_a, prior_model=model_b)
            )

        # The property analysis and its plots cost more than the learning step
        # itself and run twice per step, so they happen on the same schedule as
        # model evaluation. Validity and uniqueness are not optional: the loss
        # needs them every step, so they are always computed, and only the
        # files and the analysis are skipped.
        analyze = self.current_epoch % self.constants.sample_every == 0

        _, validity, uniqueness = util.write_molecules(
            molecules=graphs,
            final_likelihoods=model_a_loglikelihoods,
            epoch=f"Step {self.current_epoch} {model_a_label}",
            write=analyze,
            label=model_a_label,
        )

        # Compute scores with per-component breakdown
        scores, component_scores = self.scoring_function.compute_score_with_components(
            graphs=graphs,
            termination=termination,
            validity=validity,
            uniqueness=uniqueness,
        )

        # Analyze properties and save results (skip re-writing molecules)
        if analyze:
            validity, uniqueness = self.analyzer.evaluate_generated_graphs_rl(
                generated_graphs=graphs,
                termination=termination,
                agent_loglikelihoods=model_a_loglikelihoods,
                prior_loglikelihoods=model_b_loglikelihoods,
                training_set_properties=self.training_set_properties,
                step=self.current_epoch,
                is_agent=is_agent,
                label=model_a_label,
                scores=scores,
                component_scores=component_scores,
                precomputed_validity=validity,
                precomputed_uniqueness=uniqueness,
            )

        # Accumulated across the whole run, not just this step: the
        # goal-directed metrics are about everything the optimization
        # produced, and `best_at_<budget>` is cumulative by definition.
        # Learning-step batches only -- the evaluation and pre-fine-tuning
        # batches are the agent measuring itself, and folding them in would
        # mix two different samples into one reported number.
        if is_agent and model_a_label not in ("eval", "pre-fine-tuning"):
            self.rl_n_generated += len(graphs)
            for graph, score, is_valid in zip(
                graphs, scores.tolist(), validity.tolist()
            ):
                # `validity` is the authoritative verdict, and it comes from
                # `util.write_molecules`, which has already run on these graphs.
                # Reading it here is what keeps `rl_smiles` and `molecules.smi`
                # the same set of molecules. Deciding validity locally instead
                # applied a LOOSER rule than the writer's: the writer rejects an
                # open shell ("An open shell is not a molecule", and on the
                # first toy runs 253 of 253 generated molecules carried unpaired
                # electrons), while a radical-bearing graph passes the None and
                # zero-atom tests below, writes a perfectly good SMILES, and is
                # re-parsed as valid by `_core.canonical_smiles`, because RDKit
                # accepts radicals. So `validity`, `n_valid`, `n_unique_valid`,
                # `uniqueness` and `novelty` were all computed over a set the
                # project's own definition excludes, and `success_rate`'s
                # denominator was padded with zero-scoring non-molecules -- all
                # under the same key names a `generate` job reports, where the
                # strict rule did apply.
                if not is_valid:
                    continue
                molecule = graph.get_molecule()
                # Still tested, because `validity` being 1 means the writer
                # produced a SMILES, not that the graph is a usable RDKit
                # molecule here. A graph that terminates before its first atom
                # comes back as an empty RWMol rather than None.
                if molecule is None or molecule.GetNumAtoms() == 0:
                    continue
                # Anything past that point is a sanitized RDKit molecule, so a
                # failure to write SMILES for it is a real defect rather than
                # an invalid generation. It used to be swallowed, which dropped
                # the molecule from the trajectory after `rl_n_generated` had
                # already counted it and so skewed every trajectory numerator
                # by a silent amount. Let it raise.
                smiles = Chem.MolToSmiles(molecule)
                if not smiles:
                    raise ValueError(
                        "MolToSmiles returned an empty string for a sanitized "
                        f"molecule with {molecule.GetNumAtoms()} atoms at RL "
                        f"step {self.current_epoch}. That is a bug in the graph "
                        "construction, not an invalid generation, which is "
                        "already handled above."
                    )
                self.rl_smiles.append(smiles)
                self.rl_scores.append(float(score))

        if is_agent:
            util.log_likelihoods_to_tensorboard(
                tb_writer=tb_writer,
                step=self.current_epoch,
                agent_loglikelihoods=-torch.clone(model_a_loglikelihoods),
                prior_loglikelihoods=-torch.clone(model_b_loglikelihoods),
            )
        else:
            uniqueness = torch.where(
                scores > self.best_avg_score,
                uniqueness,
                torch.zeros(len(scores), device=self.constants.device),
            )

        loss_component = torch.mean(
            self.compute_loss_component(
                scores=scores,
                agent_loglikelihoods=model_a_loglikelihoods,
                prior_loglikelihoods=model_b_loglikelihoods,
                uniqueness=uniqueness,
            )
        )

        return loss_component, torch.mean(scores)

    def print_time_elapsed(self) -> None:
        """
        Prints elapsed time since the program started running.
        """
        stop_time = time.time()
        elapsed_time = stop_time - self.start_time
        print(f"-- time elapsed: {elapsed_time:.5f} s", flush=True)

    def train_epoch(
        self,
    ) -> float:
        """
        Performs one training epoch.

        Returns:
        -------
            torch.Tensor : Average training loss.
        """
        print(f"* Training epoch {self.current_epoch}.", flush=True)
        training_loss_tensor = torch.zeros(
            len(self.train_dataloader), device=self.constants.device
        )

        self.model.train()  # ensure model is in train mode
        self.model.zero_grad()
        self.optimizer.zero_grad()
        accumulation_counter = 0  # initialize the accumulation counter
        for batch_idx, batch in tqdm(
            enumerate(self.train_dataloader), total=len(self.train_dataloader)
        ):
            if self.constants.device != "cpu":
                batch = [b.to(self.constants.device, non_blocking=True) for b in batch]

            if len(batch) == 4:
                nodes, edges, target_output, condition_vector = batch
                condition_vector = self._drop_conditions(condition_vector)
                output = self.model(nodes, edges, condition_vector=condition_vector)
            else:
                nodes, edges, target_output = batch
                output = self.model(nodes, edges)

            batch_loss = self.loss(output=output, target_output=target_output)
            # `.detach()`, not `.item()`. Both drop the autograd graph, which is
            # all this line needs, but `.item()` also forces a CUDA
            # synchronization: it blocks the host until every queued kernel has
            # finished, copies one scalar device-to-host, and the assignment
            # copies it straight back, because `training_loss_tensor` is
            # allocated on the device. Kernel launches are asynchronous so the
            # host can run ahead queueing the next batch; a sync in the inner
            # loop gives that up once per batch. It matters more here than it
            # usually would, because `n_workers` is pinned to 0 (the HDF5
            # handle is not picklable), so the host is also the data loader and
            # stalling it stalls loading too.
            training_loss_tensor[batch_idx] = batch_loss.detach()

            batch_loss = (
                batch_loss / self.accumulation_steps
            )  # scale the loss down by the number of accumulation steps
            batch_loss.backward()  # accumulate gradients

            accumulation_counter += 1
            if accumulation_counter % self.accumulation_steps == 0:
                self.optimizer.step()  # update parameters only after `accumulation_steps` batches
                self.scheduler.step()  # update the learning rate
                self.optimizer.zero_grad()  # clear gradients after updating
                accumulation_counter = 0  # reset the counter

        # ensure any remaining gradients are applied
        if accumulation_counter != 0:
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

        return torch.mean(training_loss_tensor)

    def validation_epoch(self) -> torch.Tensor:
        """
        Performs one validation epoch.

        Args:
        ----
            return_batch (bool) : If True, returns the validation loss
                                  tensor for the entire batch.

        Returns:
        -------
            torch.Tensor : Average validation loss.
        """
        print(f"* Evaluating epoch {self.current_epoch}.", flush=True)
        validation_loss_tensor = torch.zeros(
            len(self.valid_dataloader), device=self.constants.device
        )

        self.model.eval()
        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(self.valid_dataloader), total=len(self.valid_dataloader)
            ):
                if self.constants.device != "cpu":
                    batch = [
                        b.to(self.constants.device, non_blocking=True) for b in batch
                    ]

                if len(batch) == 4:
                    nodes, edges, target_output, condition_vector = batch
                    output = self.model(nodes, edges, condition_vector=condition_vector)
                else:
                    nodes, edges, target_output = batch
                    output = self.model(nodes, edges)

                batch_loss = self.loss(output=output, target_output=target_output)
                # `.detach()` rather than `.item()`, for the reason given in
                # `train_epoch`: the destination is already on the device and
                # `.item()` would synchronize once per batch.
                validation_loss_tensor[batch_idx] = batch_loss.detach()

        return torch.mean(validation_loss_tensor)

    def loss(self, output: torch.Tensor, target_output: torch.Tensor) -> torch.Tensor:
        """
        The graph generation loss is the KL divergence between the target and
        predicted actions.

        Args:
        ----
            output (torch.Tensor)        : Predicted action probabilities tensor.
            target_output (torch.Tensor) : Target action probabilities tensor.

        Returns:
        -------
            loss (torch.Tensor) : Average loss for this output.
        """
        # define activation function; the KLDiv needs the softmax and never the
        # sigmoid, since the distribution must sum to 1
        output = torch.nn.functional.log_softmax(output, dim=1)

        # normalize the target output (as can contain information on > 1 graph);
        # clamp the denominator so an all-zero target row yields zeros rather
        # than NaNs, which would otherwise poison the whole batch's gradients
        target_output = target_output / torch.sum(
            target_output, dim=1, keepdim=True
        ).clamp(min=1e-12)

        return torch.nn.functional.kl_div(
            input=output, target=target_output, reduction="batchmean"
        )

    def compute_loss_component(
        self,
        scores: torch.Tensor,
        agent_loglikelihoods: torch.Tensor,
        prior_loglikelihoods: torch.Tensor,
        uniqueness: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes the contributions to the loss from the log-likelihoods/scores
        of the two input models.

        Args:
        ----
            scores (torch.Tensor)               : Scores for sampled molecules based
                                                  on the user-defined scoring function.
            agent_loglikelihoods (torch.Tensor) : Log-likelihoods of generating
                                                  the sampled structures using the
                                                  agent model.
            prior_loglikelihoods (torch.Tensor) : Log-likelihoods of generating
                                                  the sampled structures using the
                                                  prior model.
            uniqueness (torch.Tensor)           : Vector specifying the uniqueness
                                                  of each sampled structure (1 -->
                                                  unique, 0 --> duplicate).

        Returns:
        -------
            torch.Tensor: The loss contributions from the input log-likelihoods.
        """
        augmented_prior_loglikelihoods = (
            prior_loglikelihoods + self.constants.sigma * scores
        )

        difference = agent_loglikelihoods - augmented_prior_loglikelihoods
        loss = difference * difference
        mask = (uniqueness != 0).int()
        loss = loss * mask

        # Loss modulation: reweight how much each molecule contributes to the
        # gradient by how much its property predictions can be trusted, leaving
        # the objective itself unchanged (Medina & Janet, arXiv:2606.24990,
        # Eq. 8).  The weights are already normalized to mean 1, so this
        # redistributes learning signal rather than rescaling it -- an
        # unnormalised weighting would act as a covert learning-rate change.
        weights = self.scoring_function.loss_weights(len(loss))
        if weights is not None:
            loss = loss * torch.tensor(weights, device=loss.device, dtype=loss.dtype)

        return loss

    def unconditional_training_phase(self) -> None:
        """
        Trains or fine-tunes an unconditional model.

        Replaces the former `pretrain` and `transfer` job types.
        When ``constants.resume_from`` is set, loads that checkpoint before
        training (equivalent to the old transfer job type).
        """
        self.training_phase()

    def goal_directed_training_phase(self) -> None:
        """
        RL fine-tuning with optional oracle-budget cap.

        Replaces the former `rl` (no budget) and `constrained_rl` (with budget)
        job types.  Set ``constants.oracle_budget`` to an integer to enable the
        budget-capped variant.
        """
        if self.constants.oracle_budget is None:
            self.rl_training_phase()
        else:
            self.constrained_rl_training_phase()

    def sample_phase(self) -> None:
        """
        Generates molecules or evaluates a trained model.

        `sample_mode` selects which.
        """
        mode = self.constants.sample_mode
        if mode == "generate":
            self.generation_phase()
        elif mode == "evaluate":
            self.testing_phase()
        else:
            raise ValueError(
                f"Unknown sample_mode '{mode}'. Must be 'generate' or 'evaluate'."
            )

    def conditional_training_phase(self) -> None:
        """
        Trains or fine-tunes a property-conditioning-aware generative model.

        The training data must have been preprocessed with ``condition_dim > 0``
        so that the HDF5 files contain a ``condition_vector`` dataset.  At each
        training step the condition vector is encoded into a virtual seed node
        embedding and injected into the GGNN message-passing rounds.

        All other aspects (optimizer, scheduler, evaluation, TensorBoard logging)
        are identical to ``training_phase``.
        """
        if self.constants.condition_dim <= 0:
            raise ValueError(
                "conditional job requires condition_dim > 0. "
                "Ensure the dataset was preprocessed with 'conditioning' enabled "
                "and that condition_dim is set in the job config."
            )

        # Validate that the training HDF5 has a condition_vector dataset.
        import h5py as _h5py

        with _h5py.File(self.train_h5_path, "r") as _f:
            if "condition_vector" not in _f:
                raise ValueError(
                    f"The training HDF5 file '{self.train_h5_path}' does not "
                    "contain a 'condition_vector' dataset. Re-run preprocessing "
                    "with condition_dim > 0 and a tab-separated input file."
                )

        # The standard training_phase already handles 4-tuple batches
        # (nodes, edges, target_output, condition_vector) transparently via the
        # HDFDataset / train_epoch / validation_epoch code paths.
        self.training_phase()
