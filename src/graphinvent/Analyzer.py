"""
The `Analyzer` evaluates molecular sets produced at various stages of training.

Responsibilities
----------------
- Compute and log per-epoch metrics (NLL, UC-JSD, validity, uniqueness) for
  the validation set and the most recently generated molecules.
- Compute summary statistics of the training set (used as a reference during
  model evaluation and for normalizing scoring functions).
- Write scalar metrics and molecular property histograms to TensorBoard.
"""

# load general packages and functions
import os
import time
from typing import Tuple, Union

import numpy as np
import rdkit
import torch
import util

# load GraphINVENT-specific functions
from parameters.config import constants
from torch.utils.tensorboard import SummaryWriter

from metrics import (
    compute_core_metrics,
    compute_internal_diversity,
    compute_test_set_similarity,
)

# Pairwise Tanimoto over the generated set is O(n^2), so it runs on a
# subsample once the set is larger than this.
DIVERSITY_MAX_MOLECULES = 10000

# K for the top-K nearest-neighbor similarity against the test set.
TEST_SIMILARITY_TOP_K = 10


def _is_number(value) -> bool:
    """Whether a configured condition value is a number rather than a sentinel."""
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


class Analyzer:
    """
    Evaluates and logs molecular generation quality throughout training.

    The Analyzer is used in two contexts:

    1. During training (pass all four constructor args): after each epoch,
       `evaluate_model()` computes NLL on the validation and training sets,
       NLL on the freshly generated molecules, and the UC-JSD between the
       training and generated distributions.  All scalars are written to
       TensorBoard and to `validation.log`.

    2. During preprocessing (no constructor args needed): `evaluate_training_set()`
       computes summary statistics (property histograms, scaffold counts, etc.)
       for the training set molecules; these are saved alongside the HDF5 data
       and used as the reference distribution during evaluation.

    Args:
        valid_dataloader:   DataLoader for the validation split.
        train_dataloader:   DataLoader for the training split.
        start_time:         Wall-clock start time of the run (for elapsed-time logs).
        create_tensorboard: If True, open a TensorBoard `SummaryWriter`.
    """

    def __init__(
        self,
        valid_dataloader: Union[torch.utils.data.DataLoader, None] = None,
        train_dataloader: Union[torch.utils.data.DataLoader, None] = None,
        start_time: Union[time.time, None] = None,
        create_tensorboard: bool = False,
    ) -> None:
        self.valid_dataloader = valid_dataloader
        self.train_dataloader = train_dataloader
        self.start_time = start_time
        self.create_tensorboard = create_tensorboard
        if self.create_tensorboard:
            self.tb_writer = SummaryWriter(
                log_dir=constants.tensorboard_dir, flush_secs=10
            )
        else:
            self.tb_writer = None

        self.model = None  # placeholder

    def evaluate_model(self, likelihood_per_action: torch.Tensor) -> None:
        """
        Calculates the model score, which is the UC-JSD. Also calculates the
        mean NLL per action of the validation, training, and generated sets.
        Writes the scores to `validation.log`.

        Args:
        ----
            likelihood_per_action (torch.Tensor) : Contains NLLs per action for a
              batch of generated graphs.
        """

        from metrics import nll_summary
        from metrics import uc_jsd as _uc_jsd

        epoch_key = util.get_last_epoch()

        print("-- Calculating NLL statistics for validation set.", flush=True)
        valid_likelihood_list, avg_valid_likelihood = self.get_validation_likelihood(
            dataset="validation"
        )

        print("-- Calculating NLL statistics for training set.", flush=True)
        train_likelihood_list, avg_train_likelihood = self.get_validation_likelihood(
            dataset="training"
        )

        # Average final NLL for the generation set.  `likelihood_per_action`
        # holds raw action *probabilities*, whereas the train/valid figures are
        # NLLs, so it must be negated-log'd before the three are compared or
        # written side by side.  It is also captured for the first generation
        # batch only, so the divisor is that batch's size, not `n_samples`.
        likelihood_per_action = -torch.log(
            torch.as_tensor(likelihood_per_action).clamp(min=1e-12)
        )
        n_generated = min(constants.batch_size, constants.n_samples)
        avg_gen_likelihood = torch.sum(likelihood_per_action) / n_generated

        # initialize dictionary with NLL statistics
        model_scores = {
            "likelihood_val": valid_likelihood_list,
            "avg_likelihood_val": avg_valid_likelihood,
            "likelihood_train": train_likelihood_list,
            "avg_likelihood_train": avg_train_likelihood,
            "likelihood_gen": likelihood_per_action,
            "avg_likelihood_gen": avg_gen_likelihood,
        }

        # get the UC-JSD and add it to the dictionary
        model_scores["UC-JSD"] = _uc_jsd(
            likelihood_valid=model_scores["likelihood_val"],
            likelihood_train=model_scores["likelihood_train"],
            likelihood_sampled=model_scores["likelihood_gen"],
        )

        # write results to disk
        import os as _os

        _val_log = constants.logs_dir + "validation.log"
        util.write_validation_scores(
            output_dir=constants.logs_dir,
            epoch_key=epoch_key,
            model_scores=model_scores,
            tb_writer=self.tb_writer,
            append=_os.path.exists(_val_log),
        )
        util.write_training_status(
            tb_writer=self.tb_writer, score=model_scores["UC-JSD"]
        )

        # Returned, not just logged: metrics.json needs these under AGENTS.md's
        # names, and recomputing them there would be a second implementation.
        nll_test = None
        if getattr(self, "test_dataloader", None) is not None:
            print("-- Calculating NLL statistics for test set.", flush=True)
            _, nll_test = self.get_validation_likelihood(dataset="test")
        return {
            **nll_summary(avg_train_likelihood, avg_valid_likelihood, nll_test),
            "uc_jsd": float(model_scores["UC-JSD"]),
        }

    def evaluate_generated_graphs(
        self,
        generated_graphs: list,
        loglikelihoods: torch.Tensor,
        generation_batch_idx: int,
        index_offset: int,
    ) -> None:
        """
        Write one batch of generated graphs to disk as the aligned
        `.smi`/`.likelihood`/`.valid` trio.

        This used to also compute molecular properties and append a row to
        `logs/generation.log`, and it did both for the first batch only, because
        the properties were expensive. That made every logged rate describe the
        first `batch_size` molecules while the `.smi` file held the whole
        sample: at the reporting convention of N = 10,000 with a batch of 1,000,
        a tenth of the sample reported as the run's result. `results/metrics.json`
        now computes every metric once over the whole sample, so the log, its
        three first-batch guards and the two figures drawn from it are gone
        rather than fixed.

        What remains is the part nothing else does: writing the molecules.

        Args:
        ----
            generated_graphs (list)    : Contains `GenerationGraph`s.
            loglikelihoods (torch.Tensor) : Final NLL of each graph.
            generation_batch_idx (int) : Index of this batch in the sample,
                                         used only to label the output files.
            index_offset (int)         : Number of graphs already emitted before
                                         this batch, i.e. the index of its first
                                         graph in the whole generated set. Passed
                                         in rather than derived from
                                         `generation_batch_idx`, because batches
                                         do not all hold the same number of
                                         graphs: a batch can come back larger
                                         than `batch_size` (30 and 32 observed
                                         from a batch_size of 20) and the last
                                         one is truncated to land exactly on
                                         `n_samples`. Multiplying the batch index
                                         by this batch's length therefore gave a
                                         different answer from the running count
                                         as soon as two batches differed in size,
                                         so `.valid` indices collided across
                                         batches -- breaking their alignment with
                                         `.smi` and making
                                         `_run.requested_per_molecule` score
                                         molecules against a condition that was
                                         never requested of them.
        """
        epoch_key = util.get_last_epoch()

        if constants.job_type == "generate":
            label = f"batch_{generation_batch_idx}"
        else:
            label = f"epoch_{epoch_key[6:]}_batch_{generation_batch_idx}"

        util.write_molecules(
            molecules=generated_graphs,
            final_likelihoods=loglikelihoods,
            epoch=epoch_key,
            write=True,
            label=label,
            index_offset=index_offset,
        )

    def evaluate_generated_graphs_rl(
        self,
        generated_graphs: list,
        termination: torch.Tensor,
        agent_loglikelihoods: torch.Tensor,
        prior_loglikelihoods: torch.Tensor,
        training_set_properties: dict,
        step: int,
        is_agent: bool = False,
        label: str = "",
        scores=None,
        component_scores=None,
        precomputed_validity=None,
        precomputed_uniqueness=None,
    ) -> Union[torch.Tensor, torch.Tensor]:
        """
        Computes molecular properties for input set of generated graphs, saves
        results to CSV, and writes `generated_graphs` to disk as a SMILES file.
        Properties are expensive to calculate, so only done for the first batch
        of generated molecules.

        Args:
        ----
            generated_graphs (list)             : Contains `GenerationGraph`s.
            termination (torch.Tensor)          : Molecular termination details;
                                                  contains 1 at index if graph from
                                                  `generated_graphs` was "properly"
                                                  terminated, 0 otherwise.
            agent_loglikelihoods (torch.Tensor) : Contains final NLL of each item
                                                  in `generated_graphs` (agent).
            prior_loglikelihoods (torch.Tensor) : Contains final NLL of each item
                                                  in `generated_graphs` (prior).
            training_set_properties (dict)      : Contains training set properties.
            step (int)                          : Training step.
            is_agent (bool)                     : Indicates whether the `agent_loglikelihoods`
                                                  correspond to the agent.
            label (str)                         : Label to use for saving files.
            scores                              : Optional pre-computed score tensor.
            component_scores                    : Optional dict of per-component score tensors.
            precomputed_validity                : Optional pre-computed validity tensor.
            precomputed_uniqueness              : Optional pre-computed uniqueness tensor.

        Returns:
        -------
            validity (torch.Tensor)   : Indicates the validity of the generated
                                        structures with a 1 for valid, 0 for invalid.
            uniqueness (torch.Tensor) : Indicates the uniqueness of the generated
                                        structures with a 1 for unique (and or first
                                        duplicate), and 0 for duplicate.
        """
        # epoch_key = util.get_last_epoch()
        epoch_key = f"Step {step} {label}"

        # calculate molecular properties of generated set
        prop_dict = self.get_molecular_properties(
            molecules=generated_graphs, epoch_key=epoch_key, termination=termination
        )

        # add a few additional properties to the propery dictionary
        prop_dict[(epoch_key, "final_agent_loglikelihood")] = agent_loglikelihoods
        prop_dict[(epoch_key, "final_prior_loglikelihood")] = prior_loglikelihoods
        prop_dict[(epoch_key, "run_time")] = round(time.time() - self.start_time, 2)

        if precomputed_validity is not None:
            validity = precomputed_validity
            uniqueness = precomputed_uniqueness
            n = len(generated_graphs)
            fraction_valid = float(validity.float().sum().item()) / n if n > 0 else 0.0
        else:
            fraction_valid, validity, uniqueness = util.write_molecules(
                molecules=generated_graphs,
                final_likelihoods=agent_loglikelihoods,
                epoch=epoch_key,
                write=True,
                label=label,
            )
        prop_dict[(epoch_key, "fraction_valid")] = fraction_valid
        prop_dict[(epoch_key, "validity_tensor")] = validity
        prop_dict[(epoch_key, "uniqueness_tensor")] = uniqueness

        # compute ±std across 3 molecule subsets
        stds = self._compute_error_bars(generated_graphs, termination)
        for k, v in stds.items():
            prop_dict[(epoch_key, k)] = v

        # Compute extended metrics (novelty, SA score, success rate) for agent batch
        if is_agent:
            ext = self._compute_extended_metrics(
                generated_graphs=generated_graphs,
                validity_tensor=validity,
                scores=scores,
            )
            for k, v in ext.items():
                prop_dict[(epoch_key, k)] = v
            if component_scores is not None:
                for comp_name, comp_tensor in component_scores.items():
                    _comp_key = f"score_{comp_name}_mean"
                    prop_dict[(epoch_key, _comp_key)] = float(
                        comp_tensor.float().mean().item()
                    )

        # The per-step series goes to TensorBoard, which AGENTS.md names as the
        # place to watch a run, rather than to logs/generation.log, which is
        # gone. Every scalar in prop_dict is written, not the five
        # properties_to_csv used to forward: internal_diversity, novelty and
        # fraction_unique are the ones that matter, because the collapse of
        # diversity over optimization steps is what the metric suite exists to
        # make visible, and they were CSV-only before.
        self._rl_step_scalars_to_tensorboard(prop_dict, epoch_key)

        return validity, uniqueness

    def _rl_step_scalars_to_tensorboard(self, prop_dict: dict, epoch_key: str) -> None:
        """
        Write every scalar for one RL evaluation step to TensorBoard.

        `use_tensorboard` is false by default, so this is silent unless the job
        asks for it. The three goal-directed experiment directories set it to
        true for that reason: without it an optimization run keeps no per-step
        record of validity, uniqueness, novelty or internal diversity at all,
        and those four are the trajectory the diversity-collapse figure is
        drawn from.
        """
        if self.tb_writer is None:
            return

        # "Step 12 agent" -> 12. The label carries the model as well as the
        # step, so the model becomes part of the tag and the step the x-axis.
        parts = epoch_key.split()
        try:
            step = int(parts[1])
        except (IndexError, ValueError):
            return
        model_label = "_".join(parts[2:]) or "agent"

        for (key_epoch, name), value in prop_dict.items():
            if key_epoch != epoch_key:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            self.tb_writer.add_scalar(f"RL/{model_label}/{name}", float(value), step)

    def evaluate_training_set(self, preprocessing_graphs: list) -> dict:
        """
        Computes molecular properties for structures in training set.

        Args:
        ----
            preprocessing_graphs (list) : Contains `PreprocessingGraph`s.

        Returns:
        -------
            training_set_properties (dict) : Dictionary of training set
                                             molecular properties.
        """
        training_set_properties = self.get_molecular_properties(
            molecules=preprocessing_graphs, epoch_key="Training set"
        )
        return training_set_properties

    def get_molecular_properties(
        self,
        molecules: list,
        epoch_key: str,
        termination: Union[torch.Tensor, None] = None,
    ) -> dict:
        """
        Calculates properties for input `molecules` (`list` of
        `MolecularGraph`s). Properties include the distribution in number of
        nodes per molecule, the distribution of atom types, the distribution of
        edge features (bond types), the distribution of the chirality (if used),
        and the fraction of unique molecules.

        Args:
        ----
            molecules (list)           : `PreprocessingGraph`s or `GenerationGraph`s,
                                          depending on job type.
            epoch_key (str)            : For example, "Training set" or "Epoch {n}".
            termination (torch.Tensor) : If specified, contains molecular termination
                                         details for generated graphs; contains 1
                                         at index if graph was "properly" terminated,
                                         0 otherwise.

        Returns:
        -------
            properties (dict) : Contains properties of generated and training
                                set molecules. Keys are string tuples, e.g. ("Training set",
                                "{property}") or ("Epoch {n}", "{property}").
        """

        def _get_n_edges_distribution(
            molecular_graphs: list, n_edges_to_bin: int = 10
        ) -> Tuple[torch.Tensor, float]:
            """
            Returns a histogram of the number of edges per node present in the
            `molecular_graphs`. The histogram is a `list` where the first item
            corresponds to the count of the number of nodes with one edge, the
            second item to the count of the number of nodes with two edges, etc,
            up until the count of the number of nodes with `n_edges_to_bin`
            edges. Also returns the average number of edges per node.
            """
            # One reduction per molecule over its whole edge tensor, rather
            # than one per (node, bond type) pair. A node's degree is the sum
            # of its row across neighbors and bond types, which the array
            # library does in a single call; the old form made
            # `n_nodes * n_edge_features` single-element reductions per
            # molecule, each with an `int()` that forces a host sync and a
            # `try`/`except TypeError` used to tell torch from numpy. Over a
            # 100,000-molecule training set at 40 nodes that is about 16
            # million of them, and this runs on every preprocessing group and
            # on every generated sample. Measured at `max_n_nodes: 34` it was
            # 1.66 s of a 13.25 s preprocess for 637 molecules; at 108 nodes
            # and a million molecules it would be hours.
            degrees: list = []
            for molecular_graph in molecular_graphs:
                edges = molecular_graph.edge_features
                n_nodes = molecular_graph.n_nodes
                if isinstance(edges, torch.Tensor):
                    per_node = edges[:n_nodes].sum(dim=(1, 2)).to(torch.long)
                else:
                    per_node = torch.from_numpy(
                        np.asarray(edges[:n_nodes]).sum(axis=(1, 2)).astype(np.int64)
                    )
                degrees.append(per_node.to(constants.device))

            n_edges_histogram = torch.zeros(n_edges_to_bin, device=constants.device)
            if degrees:
                all_degrees = torch.cat(degrees)
                # An isolated node has no bond to bin, and a node with more
                # edges than `n_edges_to_bin` goes in the last bin.
                all_degrees = all_degrees[all_degrees > 0].clamp(max=n_edges_to_bin)
                if all_degrees.numel():
                    n_edges_histogram += torch.bincount(
                        all_degrees - 1, minlength=n_edges_to_bin
                    ).to(n_edges_histogram.dtype)

            # The average follows the histogram rather than the raw degrees, so
            # it inherits the same clamp at `n_edges_to_bin` the bins do.
            total = torch.sum(n_edges_histogram, dim=0)
            if total > 0:
                bins = torch.arange(
                    1,
                    n_edges_to_bin + 1,
                    device=constants.device,
                    dtype=n_edges_histogram.dtype,
                )
                avg_n_edges = torch.sum(bins * n_edges_histogram) / total
            else:
                # An `except ValueError` used to sit here, which torch never
                # raises: the division produced nan and was reported as a
                # measurement.
                avg_n_edges = 0

            return n_edges_histogram, avg_n_edges

        def _get_n_nodes_distribution(
            molecular_graphs: list,
        ) -> Tuple[torch.Tensor, float]:
            """
            Returns a histogram of the number of nodes per graph present in the
            `molecular_graphs`. The histogram is a `list` where the first item
            corresponds to the count of the number of graphs with one node, the
            second item corresponds to the count of the number of graphs with
            two nodes, etc, up until the count of the number of graphs with the
            largest number of nodes. Also returns the average number of nodes
            per graph.
            """
            # initialize histogram
            n_nodes_histogram = torch.zeros(
                constants.max_n_nodes + 1, device=constants.device
            )

            # populate histogram
            for molecular_graph in molecular_graphs:
                n_nodes = molecular_graph.n_nodes
                n_nodes_histogram[n_nodes] += 1

            # compute the average number of nodes per graph
            sum_n_nodes = 0
            for key, count in enumerate(n_nodes_histogram):
                n_nodes = key
                sum_n_nodes += n_nodes * count

            avg_n_nodes = sum_n_nodes / len(molecular_graphs)

            return n_nodes_histogram, avg_n_nodes

        def _get_node_feature_distribution(
            molecular_graphs: list,
        ) -> Tuple[Union[torch.Tensor, np.ndarray], ...]:
            """
            Returns a `tuple` of histograms (`torch.Tensor`s) for atom types,
            formal charges, number of implicit Hs, and chiral states that are
            present in the input `molecular_graphs`. Each histogram is a `list`
            where the nth item corresponds to the count of the nth property in
            `atom_types`, `formal_charge`, `imp_H`, and `chirality`.
            """
            # sum up all node feature vectors to get an un-normalized histogram
            if isinstance(molecular_graphs[0].node_features, torch.Tensor):
                nodes_hist = torch.zeros(
                    constants.n_node_features, device=constants.device
                )
            else:
                nodes_hist = np.zeros(constants.n_node_features)

            # loop over all the node feature matrices of the input
            # `TrainingGraph`s. The torch-or-numpy decision is made once from
            # the first graph above, rather than per molecule by catching a
            # TypeError from `torch.sum` on an ndarray.
            for molecular_graph in molecular_graphs:
                features = molecular_graph.node_features
                if isinstance(features, torch.Tensor):
                    nodes_hist += torch.sum(features, dim=0)
                else:
                    nodes_hist += np.sum(features, axis=0)

            idc = util.get_feature_vector_indices()  # "idc" means "indices"

            # split up `nodes_hist` into atom types hist, formal charge hist, etc
            atom_type_histogram = nodes_hist[: idc[0]]
            formal_charge_histogram = nodes_hist[idc[0] : idc[1]]
            if not constants.use_explicit_H and not constants.ignore_H:
                numh_histogram = nodes_hist[idc[1] : idc[2]]
            else:
                numh_histogram = [0] * constants.n_imp_H
            if constants.use_chirality:
                correction = int(
                    not constants.use_explicit_H and not constants.ignore_H
                )
                chirality_histogram = nodes_hist[
                    idc[1 + correction] : idc[2 + correction]
                ]
            else:
                chirality_histogram = [0] * constants.n_chirality

            return (
                atom_type_histogram,
                formal_charge_histogram,
                numh_histogram,
                chirality_histogram,
            )

        def _get_edge_feature_distribution(molecular_graphs: list) -> torch.Tensor:
            """
            Returns a histogram of edge features present in the input
            `molecular_graphs`. The histogram is a `torch.Tensor` where the
            first item corresponds to the count of the first edge type, etc. The
            edge types correspond to those defined in `BONDTYPE_TO_INT`.
            """
            # initialize and populate the histogram
            edge_feature_hist = torch.zeros(
                constants.n_edge_features, device=constants.device
            )

            # One reduction per molecule across all bond types at once, rather
            # than one per bond type with a `try`/`except TypeError` inside the
            # loop to tell a torch tensor from a numpy array.
            n_edge_features = constants.n_edge_features
            for molecular_graph in molecular_graphs:
                edges = molecular_graph.edge_features
                if isinstance(edges, torch.Tensor):
                    per_type = edges.sum(dim=(0, 1))
                else:
                    per_type = torch.from_numpy(
                        np.asarray(np.sum(edges, axis=(0, 1)))
                    ).to(constants.device)
                edge_feature_hist += (
                    per_type[:n_edge_features].to(edge_feature_hist.dtype) / 2
                )
            return edge_feature_hist

        def _get_fraction_unique(molecular_graphs: list) -> float:
            """
            Returns the fraction of unique graphs in `molecular_graphs`by
            comparing their canonical SMILES strings.
            """
            smiles_list = []
            for molecular_graph in molecular_graphs:
                smiles = molecular_graph.get_smiles()
                smiles_list.append(smiles)
            smiles_set = set(smiles_list)
            try:
                smiles_set.remove(None)  # remove placeholder for invalid SMILES
            except KeyError:  # no invalid SMILES in set!
                pass
            n_repeats = len(smiles_set)
            try:
                fraction_unique = n_repeats / len(smiles_list)
            except (ValueError, ZeroDivisionError):
                fraction_unique = 0
            return fraction_unique

        def _get_fraction_valid(
            molecular_graphs: list, termination: torch.Tensor
        ) -> Tuple[float, ...]:
            """
            Determines which graphs in `molecular_graphs` correspond to valid
            molecular structures. Uses RDKit which admittedly isn't perfect.
            `termination` is a `torch.Tensor` containing 0s or 1s corresponding
            to the validity of the structures in `molecular_graphs`.

            Returns:
            -------
                fraction_valid (float)               : Fraction of valid structures
                                                       in the input set.
                fraction_valid_properly_terminated (float) : Fraction of valid structures
                                                             in the input set, excluding
                                                             structures which were
                                                             improperly terminated.
                fraction_properly_terminated (float) : Fraction of generated structures
                                                       which were properly terminated.
            """
            n_invalid = 0  # start counting
            n_valid_and_properly_terminated = 0  # start counting
            n_graphs = len(molecular_graphs)

            for idx, molecular_graph in enumerate(molecular_graphs):
                mol = molecular_graph.get_molecule()
                if mol is None:
                    n_invalid += 1
                    continue
                # determine if valid
                try:
                    rdkit.Chem.SanitizeMol(mol)
                    n_valid_and_properly_terminated += int(termination[idx])
                except (ValueError, RuntimeError):  # invalid molecule
                    n_invalid += 1
            fraction_valid = (n_graphs - n_invalid) / n_graphs
            if 1 in termination:
                fraction_valid_properly_terminated = (
                    n_valid_and_properly_terminated / torch.sum(termination)
                )
            else:
                fraction_valid_properly_terminated = 0.0
            fraction_properly_terminated = torch.sum(termination) / len(termination)
            return (
                fraction_valid,
                fraction_valid_properly_terminated,
                fraction_properly_terminated,
            )

        # get the distribution of the number of atoms per graph
        n_nodes_hist, avg_n_nodes = _get_n_nodes_distribution(
            molecular_graphs=molecules
        )

        # get the distributions of node features (e.g. atom types) in the graphs
        atom_type_hist, formal_charge_hist, numh_hist, chirality_hist = (
            _get_node_feature_distribution(molecular_graphs=molecules)
        )

        # get the distribution of the number of edges per node and the average
        # number of edges per graph
        n_edges_hist, avg_n_edges = _get_n_edges_distribution(
            molecular_graphs=molecules, n_edges_to_bin=10
        )

        # get the distribution of bond types present in the graphs
        edge_feature_hist = _get_edge_feature_distribution(molecular_graphs=molecules)

        # get the fraction of unique molecules in the input graphs
        fraction_unique = _get_fraction_unique(molecular_graphs=molecules)

        if epoch_key == "Training set":
            # for the training set, we assume everything is valid (otherwise,
            # what are you doing)
            fraction_valid, fraction_valid_pt, fraction_pt = 1.0, 1.0, 1.0
        else:
            # get the fraction of valid molecules in the graphs
            (
                fraction_valid,  # fraction valid
                fraction_valid_pt,  # fraction valid and properly terminated
                fraction_pt,  # fraction properly terminated
            ) = _get_fraction_valid(molecular_graphs=molecules, termination=termination)

        properties = {
            (epoch_key, "n_nodes_hist"): n_nodes_hist,
            (epoch_key, "avg_n_nodes"): avg_n_nodes,
            (epoch_key, "atom_type_hist"): atom_type_hist,
            (epoch_key, "formal_charge_hist"): formal_charge_hist,
            (epoch_key, "n_edges_hist"): n_edges_hist,
            (epoch_key, "avg_n_edges"): avg_n_edges,
            (epoch_key, "edge_feature_hist"): edge_feature_hist,
            (epoch_key, "fraction_unique"): fraction_unique,
            (epoch_key, "fraction_valid"): fraction_valid,
            (epoch_key, "fraction_valid_properly_terminated"): fraction_valid_pt,
            (epoch_key, "fraction_properly_terminated"): fraction_pt,
            (epoch_key, "numh_hist"): numh_hist,
            (epoch_key, "chirality_hist"): chirality_hist,
        }

        return properties

    def merge_training_set_properties(
        self, prev_properties: dict, next_properties: dict, weight_next: int
    ) -> dict:
        """
        Averages the properties of `prev_properties` and `next_properties` (both
        dictionaries). This is used when calculating the properties of the
        training set in separate "groups", as is done during preprocessing.

        Args:
        ----
            prev_properties (dict) : Dictionary of old training set properties.
            next_properties (dict) : Dictionary of new training set properties.
            weight_next (int)      : Weight given to `next_properties`, equal to
                                     the number of graphs in the group used to calculate
                                     it (the weight is assumed to be `constants.batch_size`
                                     for `prev_properties`).

        Returns:
        -------
            training_set_properties (dict) : Averaged training set properties from the two
              input dictionaries.
        """
        # convert any CUDA (torch.Tensor)s to CPU tensors
        for dictionary in [prev_properties, next_properties]:
            for key, value in dictionary.items():
                try:
                    if value.is_cuda:
                        dictionary[key] = value.cpu()
                except AttributeError:
                    pass

        # `weight_prev` says how much to weight the properties of the old structures
        weight_prev = constants.batch_size

        # bundle properties in a tuple for some readibility
        bundle_properties = (prev_properties, next_properties, weight_prev, weight_next)

        # take a weighted average of the "old properties" with the "new properties"
        n_nodes_hist = self.weighted_average(b=bundle_properties, key="n_nodes_hist")
        avg_n_nodes = self.weighted_average(b=bundle_properties, key="avg_n_nodes")
        atom_type_hist = self.weighted_average(
            b=bundle_properties, key="atom_type_hist"
        )
        formal_charge_hist = self.weighted_average(
            b=bundle_properties, key="formal_charge_hist"
        )
        n_edges_hist = self.weighted_average(b=bundle_properties, key="n_edges_hist")
        avg_n_edges = self.weighted_average(b=bundle_properties, key="avg_n_edges")
        edge_feature_hist = self.weighted_average(
            b=bundle_properties, key="edge_feature_hist"
        )
        fraction_unique = self.weighted_average(
            b=bundle_properties, key="fraction_unique"
        )
        fraction_valid = self.weighted_average(
            b=bundle_properties, key="fraction_valid"
        )
        numh_hist = self.weighted_average(b=bundle_properties, key="numh_hist")
        chirality_hist = self.weighted_average(
            b=bundle_properties, key="chirality_hist"
        )

        # return the weighted averages in a new dictionary
        training_set_properties = {
            ("Training set", "n_nodes_hist"): n_nodes_hist,
            ("Training set", "avg_n_nodes"): avg_n_nodes,
            ("Training set", "atom_type_hist"): atom_type_hist,
            ("Training set", "formal_charge_hist"): formal_charge_hist,
            ("Training set", "n_edges_hist"): n_edges_hist,
            ("Training set", "avg_n_edges"): avg_n_edges,
            ("Training set", "edge_feature_hist"): edge_feature_hist,
            ("Training set", "fraction_unique"): fraction_unique,
            ("Training set", "fraction_valid"): fraction_valid,
            ("Training set", "numh_hist"): numh_hist,
            ("Training set", "chirality_hist"): chirality_hist,
        }
        return training_set_properties

    def weighted_average(self, b: Tuple[dict, dict, int, int], key: str) -> np.ndarray:
        """
        Takes a weighted average of two training set property dictionaries.

        Args:
        ----
            b (tuple) : Bundle of the following four items:
              p (dict) : "Previous" dictionary.
              n (dict) : "Next" dictionary.
              wp (int) : Weight for `p`.
              wn (int) : Weight for `n`.
            key (str) : 2nd string in the tuple keys.

        Returns:
        -------
            weighted_average (dict) : Dictionary is weighted average of `p` and `n`.
        """
        p, n, wp, wn = b

        def _to_numpy(v):
            if isinstance(v, torch.Tensor):
                return v.cpu().numpy()
            return np.array(v)

        weighted_average = np.around(
            (
                _to_numpy(p[("Training set", key)]) * wp
                + _to_numpy(n[("Training set", key)]) * wn
            )
            / (wp + wn),
            decimals=3,
        )

        return weighted_average

    def get_validation_likelihood(self, dataset: str) -> Tuple[torch.Tensor, float]:
        """
        Computes validation NLL (e.g. the NLL for taking the "correct" action
        for a specific fragment/atom) for graphs in the validation and training
        sets (whichever is specified by the `dataloader`). The subsets are equal
        in size to the number of structures generated per batch (`n_samples`
        below). Note: do not use for generation set structures, as there is no
        "correct" action!

        Returns:
        -------
            likelihoods (torch.Tensor) : Contains all NLLs per action for generating
                                         a set of molecules via the "correct" set
                                         of actions.
            avg_final_likelihood (torch.Tensor) : Contains average final NLLs for
                                                  generating a set of molecules
                                                  via the "correct" set of actions.
        """
        if dataset == "validation":
            dataloader = self.valid_dataloader
        elif dataset == "training":
            dataloader = self.train_dataloader
        elif dataset == "test":
            # Only a generate job with sample_mode: evaluate sets this, which
            # is final evaluation; the test split is not read during training.
            dataloader = self.test_dataloader
        else:
            raise ValueError(
                f"dataset: {dataset} is not a split. "
                "Use one of: training, validation, test."
            )

        Softmax = torch.nn.Softmax(dim=1)
        n_samples = min(100000, constants.n_samples)  # n graphs to evaluate
        # Collected per batch and concatenated, rather than written into a
        # worst-case buffer of `n_samples * (max_n_nodes + 5)` zeros. Only about
        # `n_samples` of those slots were ever written -- the rest stayed 0.0 and
        # were returned as if they were per-action likelihoods, and there were
        # gaps inside the written region too, because NaN rows are dropped from
        # each batch while the write offset advanced by a full `batch_size`.
        # `uc_jsd` treats this tensor element by element as a probability mass
        # function, so those zeros became mass that the sampled distribution had
        # and the reference distributions did not: the divergence picked up
        # roughly 0.33 of its 1.099 maximum from padding alone, which made the
        # reported value a function of `n_samples`, `batch_size` and
        # `max_n_nodes` rather than of the model, and not comparable between
        # datasets. `avg_final_likelihood` below is a sum and so was unaffected.
        chunks: list = []
        n_structures = torch.zeros(1, device=constants.device)

        # `batch` contains constants.n_samples subgraphs during validation
        for idx, batch in enumerate(dataloader):
            # Stop once we have evaluated at least `n_samples` subgraphs AND
            # observed at least one completed molecule (terminal row), so a
            # small slice never returns NaN purely by shuffle luck.
            if idx * constants.batch_size > n_samples and n_structures[0] > 0:
                break

            if constants.device != "cpu":
                batch = [b.to(constants.device) for b in batch]
            # conditional datasets yield (nodes, edges, target, condition)
            if len(batch) == 4:
                nodes, edges, target_output, condition_vector = batch
            else:
                nodes, edges, target_output = batch
                condition_vector = None

            renormalized_target_output = target_output / torch.sum(
                target_output, dim=1, keepdim=True
            ).clamp(min=1e-12)

            # return the output and normalize; the condition must be passed
            # through, otherwise the reported NLL measures an unconditional
            # forward pass rather than the model actually being trained
            normalized_output = Softmax(
                self.model(nodes, edges, condition_vector=condition_vector)
                if condition_vector is not None
                else self.model(nodes, edges)
            )

            # multiplication with `target_output` zeros out the "incorrect" actions
            correct_action_probabilities = torch.mul(
                renormalized_target_output, normalized_output
            )
            likelihood = torch.sum(correct_action_probabilities, dim=1)
            likelihood = likelihood[~torch.isnan(likelihood)]
            # Clamp before the log.  A correct action the model assigns zero
            # probability gives -log(0) = +inf, which propagates through the
            # mean into `inf` and then makes the UC-JSD normalization inf/inf,
            # i.e. nan -- the model score was silently unusable whenever any
            # single action underflowed.
            likelihood = -1 * torch.log(likelihood.clamp(min=1e-12))
            chunks.append(likelihood)

            # in computing the number of structures, important to use
            # `target_output` and not `renormalized_target_output` (unnormalized
            # means the sum is number of subgraphs)
            n_structures += torch.sum(target_output[:, -1]).unsqueeze(dim=0)

        likelihoods = (
            torch.cat(chunks) if chunks else torch.zeros(0, device=constants.device)
        )

        # A per-molecule average is undefined when the evaluated slice happens
        # to contain no completed molecule (possible on small datasets, since
        # only enough batches to cover `n_samples` are scored).  Report NaN
        # rather than 0.0, which would read as a perfect likelihood.  Both
        # branches are 0-dim: formatting a one-ELEMENT tensor with "{:.5f}"
        # raises TypeError.
        if n_structures[0] > 0:
            avg_final_likelihood = torch.sum(likelihoods, dim=0) / n_structures[0]
        else:
            print(
                f"-- Warning: no complete molecules in the {dataset} slice used "
                "for NLL evaluation; reporting NaN. Increase `n_samples` or use "
                "a larger dataset.",
                flush=True,
            )
            avg_final_likelihood = torch.tensor(float("nan"), device=constants.device)

        return likelihoods, avg_final_likelihood

    def save_metrics(self, step, score, append=True) -> None:
        """
        Save the fine-tuning metrics, such as the model score, to a log file.

        Args:
        ----
            step (int)              : The fine-tuning step.
            score (float)           : Model score.
            append (bool, optional) : Indicates whether to append to an existing
                                      file, or create a new file. Defaults to True.
        """
        score_val = float(score)
        if not append:
            with open(constants.logs_dir + "score.log", "w") as output_file:
                output_file.write("Step, Score\n")
                output_file.write(f"Step {step}, {score_val:.8f}\n")
        else:
            with open(constants.logs_dir + "score.log", "a") as output_file:
                output_file.write(f"Step {step}, {score_val:.8f}\n")

        if self.create_tensorboard:
            self.tb_writer.add_scalar("Evaluation/score", score, step)

    # ------------------------------------------------------------------
    # Error-bar helpers
    # ------------------------------------------------------------------

    def _scalar_metrics(
        self,
        molecules: list,
        termination: torch.Tensor,
    ) -> dict:
        """
        Compute lightweight scalar generation metrics for a subset of molecules.
        Mirrors the logic in ``get_molecular_properties`` but skips histograms.

        Returns:
            dict with keys: fraction_valid, fraction_valid_pt, fraction_pt,
                            avg_n_nodes, avg_n_edges, fraction_unique
        """
        n = len(molecules)
        if n == 0:
            return {
                k: 0.0
                for k in (
                    "fraction_valid",
                    "fraction_valid_pt",
                    "fraction_pt",
                    "avg_n_nodes",
                    "avg_n_edges",
                    "fraction_unique",
                )
            }

        n_invalid = 0
        n_valid_pt = 0
        total_nodes = 0
        total_node_edge_sum = 0
        smiles_list = []

        for idx, graph in enumerate(molecules):
            mol = graph.get_molecule()
            if mol is None:
                n_invalid += 1
            else:
                try:
                    rdkit.Chem.SanitizeMol(mol)
                    n_valid_pt += int(termination[idx])
                except (ValueError, RuntimeError):
                    n_invalid += 1

            nn = graph.n_nodes
            total_nodes += nn
            edges = graph.edge_features
            for node_idx in range(nn):
                ne = 0
                for bond_type in range(constants.n_edge_features):
                    try:
                        ne += int(torch.sum(edges[node_idx, :, bond_type]))
                    except TypeError:
                        ne += int(np.sum(edges[node_idx, :, bond_type]))
                total_node_edge_sum += ne

            smiles_list.append(graph.get_smiles())

        n_pt = int(torch.sum(termination))
        frac_valid = (n - n_invalid) / n
        frac_pt = n_pt / n
        frac_valid_pt = n_valid_pt / n_pt if n_pt > 0 else 0.0
        avg_n_nodes = total_nodes / n
        avg_n_edges = total_node_edge_sum / total_nodes if total_nodes > 0 else 0.0
        valid_smiles = [s for s in smiles_list if s is not None]
        frac_unique = len(set(valid_smiles)) / n

        return {
            "fraction_valid": frac_valid,
            "fraction_valid_pt": frac_valid_pt,
            "fraction_pt": frac_pt,
            "avg_n_nodes": avg_n_nodes,
            "avg_n_edges": avg_n_edges,
            "fraction_unique": frac_unique,
        }

    def _compute_error_bars(
        self,
        molecules: list,
        termination: torch.Tensor,
        n_splits: int = 3,
    ) -> dict:
        """
        Split ``molecules`` into ``n_splits`` equal subsets, compute scalar
        generation metrics per subset, and return the standard deviation across
        subsets as a proxy for uncertainty.

        Returns:
            dict with keys: fraction_valid_std, fraction_valid_pt_std,
                            fraction_pt_std, avg_n_nodes_std,
                            avg_n_edges_std, fraction_unique_std
        """
        n = len(molecules)
        if n < n_splits:
            return {
                "fraction_valid_std": 0.0,
                "fraction_valid_pt_std": 0.0,
                "fraction_pt_std": 0.0,
                "avg_n_nodes_std": 0.0,
                "avg_n_edges_std": 0.0,
                "fraction_unique_std": 0.0,
            }

        split_indices = np.array_split(np.arange(n), n_splits)
        metrics_per_split = []
        for idx_arr in split_indices:
            sub_mols = [molecules[i] for i in idx_arr]
            # Convert numpy indices to a torch LongTensor to avoid unreliable
            # numpy-array indexing of torch.Tensor across different PyTorch versions.
            idx_t = torch.from_numpy(idx_arr.astype(np.int64))
            sub_term = termination[idx_t]
            metrics_per_split.append(self._scalar_metrics(sub_mols, sub_term))

        result = {}
        for key in metrics_per_split[0]:
            values = [m[key] for m in metrics_per_split]
            result[f"{key}_std"] = float(np.std(values))
        return result

    def _load_test_smiles(
        self,
    ) -> tuple:
        """
        Reads the test-set SMILES file and returns a (smiles, conditions) pair.

        For plain ``.smi`` files returns ``(list[str], None)``.
        For tab-separated files with a header row returns
        ``(list[str], list[dict[str, float]])`` where the second element is a
        parallel list of per-molecule property dicts.

        Results are cached after the first call.
        """
        if hasattr(self, "_test_smiles_cache"):
            return self._test_smiles_cache

        path = constants.test_set
        smiles: list = []
        conditions: list = []
        has_conditions = False

        if os.path.exists(path):
            with open(path) as fh:
                first = fh.readline()
                cols = first.strip().split("\t")
                if cols[0].upper() == "SMILES" and len(cols) > 1:
                    # Tab-separated with property header
                    has_conditions = True
                    prop_names = cols[1:]
                    for line in fh:
                        parts = line.strip().split("\t")
                        if not parts or not parts[0]:
                            continue
                        smiles.append(parts[0])
                        cond: dict = {}
                        for i, name in enumerate(prop_names):
                            try:
                                cond[name] = float(parts[i + 1])
                            except (IndexError, ValueError):
                                pass
                        conditions.append(cond)
                else:
                    # Plain SMILES, first line may be SMILES or a molecule
                    smi0 = cols[0]
                    if smi0.upper() != "SMILES":
                        smiles.append(smi0)
                    for line in fh:
                        parts = line.strip().split()
                        if not parts:
                            continue
                        smi = parts[0]
                        if smi.upper() != "SMILES":
                            smiles.append(smi)

        result = (smiles, conditions if has_conditions else None)
        self._test_smiles_cache = result
        return result

    def _load_training_smiles(self) -> set:
        """
        The reference corpora `novelty` is measured against, as one set.

        Every training split in the checkpoint's lineage, which is what
        AGENTS.md defines novelty over and what `constants.novelty_reference_sets`
        resolves. This read `constants.training_set` -- one split -- while
        `src/metrics/_run.py` read the resolved lineage, so the novelty a
        maintainer watched in TensorBoard during a campaign was measured
        against a strictly smaller corpus than the novelty in `metrics.json`,
        and was therefore the flattering one. Every goal-directed campaign
        resumes from a prior or a transfer arm, so the lineage always holds
        more than one corpus and the two never agreed.

        The pure function that computes novelty was never the bug; which list
        each caller handed it was. One resolver, read in both places.

        Result is cached after the first call.
        """
        if hasattr(self, "_training_smiles_cache"):
            return self._training_smiles_cache
        paths = getattr(constants, "novelty_reference_sets", None) or [
            constants.training_set
        ]
        smiles_set = set()
        for path in paths:
            if not os.path.exists(path):
                continue
            with open(path) as fh:
                for line in fh:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    smi = parts[0]
                    if smi.upper() != "SMILES":  # skip header
                        smiles_set.add(smi)
        self._training_smiles_cache = smiles_set
        return smiles_set

    def _compute_extended_metrics(
        self,
        generated_graphs: list,
        validity_tensor,
        scores=None,
        include_expensive: bool = False,
        reference_smiles: list = None,
    ) -> dict:
        """
        Computes novelty, SA score, success rate, and (optionally) diversity,
        FCD, and rediscovery rate.

        Args:
            generated_graphs  : list of GenerationGraph objects.
            validity_tensor   : binary torch.Tensor (1=valid, 0=invalid).
            scores            : optional 1-D score tensor for success_rate.
            include_expensive : if True, also compute diversity, FCD,
                                rediscovery_rate.
            reference_smiles  : list of reference SMILES for FCD/rediscovery.

        Returns:
            dict with float values (or None for optional metrics that failed).
        """
        all_smiles = [g.get_smiles() for g in generated_graphs]

        training_smiles = self._load_training_smiles()

        # One implementation per metric. This used to call a second copy in
        # src/graphinvent/_metrics.py whose definitions had drifted from
        # src/metrics/: success_rate compared with a strict `>` where the
        # config key reads as "at least", internal diversity subsampled to
        # 1,000 against the specified 10,000, and SA score averaged over valid
        # rather than unique valid molecules. AGENTS.md requires exactly one
        # implementation, so the numbers come from src/metrics/_core.py.
        #
        # Four keys this function used to return are gone rather than ported:
        # success_rate, rediscovery_rate, sa_score_std and
        # internal_diversity_successful. The first is defined in
        # src/metrics/_budget.py and reported in metrics.json, which is where
        # AGENTS.md puts it; the other three are not in the specification at
        # all. Reporting them from here was the duplication.
        core = compute_core_metrics(
            all_smiles,
            n_sampled=len(generated_graphs),
            training_smiles=sorted(training_smiles),
            isomeric=bool(getattr(constants, "use_chirality", False)),
        )
        core.pop("_filter_unavailable", None)
        result = {
            "novelty": core["novelty"],
            "sa_score_mean": core["sa_score_mean"],
            "sa_score_median": core["sa_score_median"],
            "internal_diversity": core["internal_diversity"],
        }

        valid_smiles = [s for s in all_smiles if s is not None]

        # `mean_internal_similarity` is `1 - internal_diversity` by
        # construction, so it is derived rather than recomputed. It used to come
        # from a second pairwise pass over `sorted(set(valid_smiles))` -- the RAW
        # string set -- while `internal_diversity` above comes from the core
        # table's CANONICAL unique set, so the two numbers logged side by side in
        # the same TensorBoard row were over slightly different sets of
        # molecules and did not sum to 1.
        diversity = result["internal_diversity"]
        result["mean_internal_similarity"] = (
            1.0 - diversity if diversity is not None else float("nan")
        )

        # `max_internal_similarity` is the one quantity here that the core table
        # does not define, so it still needs its own pass. It is a TensorBoard
        # diagnostic only and reaches no metrics.json.
        if len(valid_smiles) >= 2:
            from metrics._core import canonical_smiles

            unique_canonical = sorted(
                {s for s in canonical_smiles(valid_smiles, isomeric=False) if s}
            )
            result["max_internal_similarity"] = (
                compute_internal_diversity(
                    unique_canonical,
                    max_mols=DIVERSITY_MAX_MOLECULES,
                    seed=int(getattr(constants, "seed", 0) or 0),
                )["max_internal_similarity"]
                if len(unique_canonical) >= 2
                else float("nan")
            )
        else:
            result["max_internal_similarity"] = float("nan")

        if include_expensive and reference_smiles is not None:
            from metrics._unconditional import _compute_fcd

            isomeric = bool(getattr(constants, "use_chirality", False))
            from metrics._core import canonical_smiles as _canon

            fcd_result = _compute_fcd(
                [x for x in _canon(valid_smiles, isomeric=isomeric) if x],
                [x for x in _canon(reference_smiles, isomeric=isomeric) if x],
            )
            result["fcd"] = fcd_result["value"]
            result["fcd_n_generated"] = fcd_result["n_generated"]
            result["fcd_n_reference"] = fcd_result["n_reference"]

        # --- Test-set similarity ---
        # The test split is the reference set for final evaluation and is read
        # only there: a `generate` job, or the budget-capped checkpoint
        # evaluation that sets `include_expensive`. It used to be loaded
        # unconditionally, which made every goal_directed learning step read it
        # during training. AGENTS.md holds the split back until the model is
        # fixed, because a number computed during training is a choice made
        # during development, and the split stops being held out once read.
        final_evaluation = include_expensive or constants.job_type == "generate"
        valid_smiles_for_sim = [s for s in all_smiles if s is not None]
        test_smi_list, test_cond_list = (
            self._load_test_smiles() if final_evaluation else ([], None)
        )
        if test_smi_list and valid_smiles_for_sim:
            # Build condition_filter from sample_conditions for conditional jobs
            cond_filter = None
            sample_conds = constants.sample_conditions
            if sample_conds and test_cond_list is not None:
                # A stratified job records "from_train" rather than a number,
                # because it asks a different value of each batch. There is no
                # single value to filter the reference set by, so skip those.
                cond_filter = {
                    name: {"value": float(val), "tolerance": 0.3}
                    for name, val in sample_conds.items()
                    if _is_number(val)
                }
            top_k = TEST_SIMILARITY_TOP_K
            max_refs = None
            sim = compute_test_set_similarity(
                valid_smiles_for_sim,
                test_smi_list,
                top_k=top_k,
                condition_filter=cond_filter,
                test_conditions=test_cond_list,
                max_refs=max_refs,
                # The chemistry the graph representation can express. Without
                # it both sides took RDKit's isomeric default, so a flat
                # generated molecule could never equal a stereo-bearing
                # reference and `exact_rediscovery_count` was structurally 0.
                isomeric=bool(constants.use_chirality),
            )
            result["sim_mean"] = sim["mean_similarity"]
            result["sim_median"] = sim["median_similarity"]
            result[f"sim_top{top_k}"] = sim["top_k_similarity"]
            result["sim_gt_0_4"] = sim["sim_gt_0_4"]
            result["sim_gt_0_6"] = sim["sim_gt_0_6"]
            result["sim_gt_0_8"] = sim["sim_gt_0_8"]
            result["sim_gt_0_9"] = sim["sim_gt_0_9"]
            result["exact_rediscovery_count"] = sim["exact_rediscovery_count"]

        return result

    # ------------------------------------------------------------------
    # Progress plot
    # ------------------------------------------------------------------
