"""
Autoregressive molecular graph generation.

The `GraphGenerator` takes a trained GGNN model and repeatedly queries it to
sample one action at a time per molecule in a batch.  Each action is one of:

  add       -- append a new atom (node) of a given type and bond it to an
               existing atom in the current graph
  connect   -- draw a new bond between two atoms that are already in the graph
  terminate -- declare the molecule complete and stop building it

Generation continues until all molecules in the batch have been terminated
(or the maximum node count is reached).  The final `GenerationGraph` objects,
per-action NLLs, and termination flags are returned for downstream analysis.
"""

# load general packages and functions
import time
from typing import Tuple

import numpy as np
import rdkit
import torch
import util
from MolecularGraph import GenerationGraph

# load GraphINVENT-specific functions
from parameters.config import constants
from tqdm import tqdm


class GraphGenerator:
    """
    Generates a batch of molecular graphs by autoregressively sampling actions.

    The generator maintains a batch of partially built graphs in parallel.  At
    each step the current node and edge tensors are fed into the model to obtain
    an action probabilities, one action is sampled per graph, and the corresponding graph is
    updated.  Once a graph emits a "terminate" action it is moved to a finished
    buffer; generation ends when all graphs in the batch have terminated or the
    maximum number of nodes has been reached.

    Vectorised batch operations are used throughout to keep GPU utilization high;
    this does make some methods harder to follow, but the overall flow is:
    ``__init__`` → ``sample()`` → ``build_graphs()`` (loop) → clean up & return.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        batch_size: int,
        condition_vector: torch.Tensor = None,
    ) -> None:
        """
        Args:
        ----
            model (torch.nn.Module)              : Trained model.
            batch_size (int)                     : Generation batch size.
            condition_vector (torch.Tensor|None) : Optional property condition
                repeated across the batch.  Shape (1, condition_dim) or
                (batch_size, condition_dim).
        """
        self.start_time = time.time()  # start the timer
        self.batch_size = batch_size
        self.model = model
        if condition_vector is not None and condition_vector.dim() == 1:
            condition_vector = condition_vector.unsqueeze(0)
        self.condition_vector = condition_vector

        # Upper-triangular mask used when decoding bonds, so that a bond is not
        # added twice. It depends only on `max_n_nodes`, so rebuilding it inside
        # `graph_to_graph()` meant allocating the same matrix once per molecule.
        # It is kept on the CPU because decoding runs there.
        n_max_nodes = constants.dim_nodes[0]
        self.edge_mask = torch.triu(
            torch.ones((n_max_nodes, n_max_nodes)), diagonal=1
        ).view(n_max_nodes, n_max_nodes, 1)

        # initializes `self.nodes`, `self.edges`, and `self.n_nodes`, which are
        # tensors for keeping track of the batch of graphs
        self.initialize_graph_batch()

        # allocate tensors for finished graphs; these will get filled in gradually
        # as graphs terminate: `self.generated_nodes`, `self.generated_edges`,
        # `self.generated_n_nodes`, `self.generated_likelihoods`, and
        # `self.properly_terminated`
        self.allocate_graph_tensors()

    def sample(self) -> Tuple[list, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Samples the model for new molecular graphs, and cleans up after
        `build_graphs()`.

        Returns:
        -------
            graphs (list)                        : Generated molecular graphs
                                                   (`GenerationGraphs`s).
            generated_likelihoods (torch.Tensor) : Sampled likelihoodss per action
                                                   for generated graphs.
            final_loglikelihoods (torch.Tensor)  : Final total NLLs (sum) for
                                                   generated graphs.
            properly_terminated (torch.Tensor)   : Binary vector indicating if graphs
                                                   were properly terminated or not.
        """
        # build the graphs (these are stored as `self` attributes)
        n_generated_graphs = self.build_graphs()

        self._report_generation_rate(n_generated_graphs)

        # convert the molecular graphs (currently separate node and edge
        # features tensors) into `GenerationGraph` objects; sometimes
        # `n_generated_graphs` > `self.batch_size`, in which case the extra
        # generated graphs are discarded below
        graphs = [self.graph_to_graph(idx) for idx in range(self.batch_size)]

        # sum log-likelihoods per action to get the total NLL for each structure.
        # Padding positions are exactly 0 (from zero-initialization); replace
        # them with 1 so that log(1) = 0 and they contribute nothing to the sum.
        # Non-zero likelihoods are clamped to 1e-6 to guard against underflow.
        gen_ll = self.generated_likelihoods[: self.batch_size]
        gen_ll_safe = torch.where(
            gen_ll == 0, torch.ones_like(gen_ll), gen_ll.clamp(min=1e-6)
        )
        final_loglikelihoods = torch.sum(torch.log(gen_ll_safe), dim=1)

        # remove extra zero padding from NLLs, over the same `batch_size` rows
        # the graphs and `final_loglikelihoods` above are taken from. The buffer
        # is allocated `batch_size * 2` rows because a batch can over-produce,
        # and stripping zeros from all of them folded the discarded graphs'
        # actions into the per-action list: `avg_likelihood_gen` was then a sum
        # over up to twice as many actions divided by `batch_size`, and the same
        # over-long list is `likelihood_sampled` in `uc_jsd`.
        kept = self.generated_likelihoods[: self.batch_size]
        generated_likelihoods = kept[kept != 0]

        # remove extra padding from `properly_terminated` tensor
        properly_terminated = self.properly_terminated[: self.batch_size]

        return (
            graphs,
            generated_likelihoods,
            final_loglikelihoods,
            properly_terminated,
        )

    def _report_generation_rate(self, n_generated_graphs: int) -> None:
        """Prints how long the batch took, once `build_graphs` has returned."""
        elapsed = time.time() - self.start_time
        print(f"Generated {n_generated_graphs} molecules in {elapsed:.4} s")
        print(f"--{n_generated_graphs / max(elapsed, 1e-9):4.5} molecules/s")

    def _running_likelihood_buffers(self) -> list:
        """
        The likelihood buffers for the graphs still being built, which
        `reset_graphs` clears per graph.  This is the one axis on which
        `GraphGeneratorRL` differs structurally: it tracks an agent and a prior
        buffer where this class tracks one.
        """
        return [self.likelihoods]

    def _likelihood_buffers(self) -> list:
        """Every likelihood buffer, running and generated, to zero per batch."""
        return [*self._running_likelihood_buffers(), self.generated_likelihoods]

    def _reset_batch_state(self) -> None:
        """
        Resets all per-batch state.  `Workflow.sample_molecules` reuses one
        generator across batches; without this, half-built graphs from the
        previous batch are carried over and finish as "new" molecules, and
        their stale likelihood columns corrupt the reported NLLs.
        """
        self.initialize_graph_batch()
        self.generated_nodes.zero_()
        self.generated_edges.zero_()
        self.generated_n_nodes.zero_()
        self.properly_terminated.zero_()
        for buffer in self._likelihood_buffers():
            buffer.zero_()

    def _mark_terminations(
        self, term: torch.Tensor, invalid: torch.Tensor, n_generated_so_far: int
    ) -> torch.Tensor:
        """
        Collects this round's terminating graphs and marks which of the output
        slots about to be filled hold properly-terminated molecules.

        Excludes the dummy graph at index 0 from both sets before any counting.
        The dummy is a synthetic placeholder that exists only to prevent
        all-zero input to the message-passing network; it must never be written
        to the output buffer.

        Returns:
        -------
            termination_idc (torch.Tensor) : Graphs terminating this round,
                                             properly-terminated ones first.
        """
        term_real = term[term != 0]
        invalid_real = invalid[invalid != 0]
        termination_idc = torch.cat((term_real, invalid_real))

        # The properly-terminated graphs are copied first (they come from
        # term_real), so the first len(term_real) positions starting at
        # n_generated_so_far are the correct ones to mark.
        self.properly_terminated[
            n_generated_so_far : (n_generated_so_far + len(term_real))
        ] = 1

        return termination_idc

    def build_graphs(self) -> int:
        """
        Builds molecular graphs in batches, starting from empty graphs.

        Returns:
        -------
            n_generated_so_far (int) : Number molecules built (may be >
                                       `self.batch_size` due to buffer).
        """
        softmax = torch.nn.Softmax(dim=1)

        # keep track of a few things...
        n_generated_so_far = 0
        t_bar = tqdm(total=self.batch_size)

        self._reset_batch_state()

        # generate graphs in a batch, saving graphs when either the terminate
        # action or an invalid action is sampled, until `self.batch_size` number
        # of graphs have been generated
        while n_generated_so_far < self.batch_size:
            # predict the action probabilities for this batch of graphs
            if self.condition_vector is not None:
                cond = self.condition_vector.expand(self.nodes.shape[0], -1)
                action_probs = softmax(
                    self.model(self.nodes, self.edges, condition_vector=cond)
                )
            else:
                action_probs = softmax(self.model(self.nodes, self.edges))

            # sample the actions from the predicted action probabilities
            add, conn, term, invalid, likelihoods_just_sampled = self.get_actions(
                action_probs
            )

            termination_idc = self._mark_terminations(term, invalid, n_generated_so_far)

            # copy the graphs indicated by `termination_idc` to the tensors for
            # finished graphs (i.e. `generated_{nodes/edges}`)
            n_generated_so_far = self.copy_terminated_graphs(
                termination_idc,
                n_generated_so_far,
                likelihoods_just_sampled,
            )

            # apply actions to all graphs (note: applies dummy actions to
            # terminated graphs, since output will be reset anyways)
            self.apply_actions(add, conn, likelihoods_just_sampled)

            # after actions are applied, reset graphs which were set to
            # terminate this round (including the dummy at index 0 if needed)
            self.reset_graphs(termination_idc)

            # update variables for tracking the progress
            t_bar.update(len(termination_idc))

        t_bar.close()  # done sampling

        return n_generated_so_far

    def allocate_graph_tensors(self) -> None:
        """
        Allocates tensors for the node features, edge features, NLLs, and
        termination status for all graphs to be generated. These then get filled
        in during the graph generation process.
        """
        # define tensor shapes
        node_shape = (self.batch_size, *constants.dim_nodes)
        edge_shape = (self.batch_size, *constants.dim_edges)
        # One column per action.  A molecule takes one action per atom plus
        # one per ring-closure bond plus a terminate, so 4 x max_n_nodes is a
        # generous bound; graphs that would exceed it are force-terminated in
        # `build_graphs` rather than overflowing the buffer.
        likelihoods_shape = (self.batch_size, constants.max_n_nodes * 4)

        # allocate a buffer equal to the size of an extra batch
        n_allocate = self.batch_size * 2

        # create the placeholder tensors:

        # placeholder for node features tensor for all graphs
        self.generated_nodes = torch.zeros(
            (n_allocate, *node_shape[1:]), dtype=torch.float32, device=constants.device
        )

        # placeholder for edge features tensor for all graphs
        self.generated_edges = torch.zeros(
            (n_allocate, *edge_shape[1:]), dtype=torch.float32, device=constants.device
        )

        # placeholder for number of nodes per graph in all graphs.
        # int16, not int8: `apply_actions` does `self.n_nodes[batch] += 1`, and
        # int8 wraps to -128 at the 128th atom. Every subsequent add action then
        # fails `f_add_idc[1] >= self.n_nodes[...]` and the graph is silently
        # reset as invalid, so generation capped at 127 heavy atoms with no
        # error -- just under the 108 this project's largest program used, which
        # is why it never surfaced. `config.py` asserts `max_n_nodes` fits.
        self.generated_n_nodes = torch.zeros(
            n_allocate, dtype=torch.int16, device=constants.device
        )

        self._allocate_likelihood_tensors(likelihoods_shape, n_allocate)

        # placeholder for graph termination status (1 == properly terminated,
        # 0 == improper)
        self.properly_terminated = torch.zeros(
            n_allocate, dtype=torch.int8, device=constants.device
        )

    def _allocate_likelihood_tensors(
        self, likelihoods_shape: tuple, n_allocate: int
    ) -> None:
        """
        Allocates the per-action likelihood buffers.  `GraphGeneratorRL`
        overrides this to allocate an agent and a prior buffer instead of one.
        """
        # placeholder for sampled NLL per action for all graphs
        self.likelihoods = torch.zeros(likelihoods_shape, device=constants.device)

        # placeholder for sampled NLLs per action for all finished graphs
        self.generated_likelihoods = torch.zeros(
            (n_allocate, *likelihoods_shape[1:]), device=constants.device
        )

    def apply_actions(
        self,
        add: Tuple[torch.Tensor, ...],
        conn: Tuple[torch.Tensor, ...],
        likelihoods_sampled: torch.Tensor,
    ) -> None:
        """
        Applies the batch of sampled actions (specified by `add` and `conn`) to
        the batch of graphs under construction. Also adds the NLLs for the newly
        sampled actions (`likelihoods_sampled`) to the running list of NLLs.
        Updates the following tensors:
            self.nodes (torch.Tensor)       : Updated node features tensor (batch).
            self.edges (torch.Tensor)       : Updated edge features tensor (batch).
            self.n_nodes (torch.Tensor)     : Updated number of nodes per graph
                                              (batch).
            self.likelihoods (torch.Tensor) : Updated sampled NLL per action
                                              for graphs (batch).

        Args:
        ----
            add (tuple)            : Indices for "add" actions sampled for batch
                                     of graphs.
            conn (tuple)           : Indices for "connect" actions sampled for
                                     batch of graphs.
            likelihoods_sampled (torch.Tensor) : NLL per action sampled for the
                                                 most recent set of actions.
        """
        # first applies the "add" action to all graphs in batch (note: does
        # nothing if a graph did not sample "add")
        self._record_likelihoods(self._add_nodes(add), likelihoods_sampled)

        # then applies the "connect" action to all graphs in batch (note: does
        # nothing if a graph did not sample "connect")
        self._record_likelihoods(self._conn_nodes(conn), likelihoods_sampled)

    def _record_likelihoods(
        self, batch: torch.Tensor, likelihoods_sampled: torch.Tensor
    ) -> None:
        """
        Records the sampled likelihood at each graph's own action index, then
        advances that index.  `GraphGeneratorRL` overrides this to record an
        agent and a prior likelihood for the same action.
        """
        self.likelihoods[batch, self.action_counter[batch]] = likelihoods_sampled[batch]
        self.action_counter[batch] += 1

    def _add_nodes(self, add: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        """
        Adds new nodes to graphs which sampled the "add" action.

        Args:
        ----
            add (tuple) : Indices for "add" actions sampled for batch of graphs.

        Returns:
        -------
            batch (torch.Tensor) : The graphs an "add" action was applied to, so
                                   the caller can fill their likelihood slot.
        """
        # get the action indices
        add = [idx.long() for idx in add]
        n_node_features = [
            constants.n_atom_types,
            constants.n_formal_charge,
            constants.n_imp_H,
            constants.n_chirality,
        ]

        if not constants.use_explicit_H and not constants.ignore_H:
            if constants.use_chirality:
                (
                    batch,
                    bond_to,
                    atom_type,
                    charge,
                    imp_h,
                    chirality,
                    bond_type,
                    bond_from,
                ) = add

                # add the new nodes to the node features tensors
                self.nodes[batch, bond_from, atom_type] = 1
                self.nodes[batch, bond_from, charge + n_node_features[0]] = 1
                self.nodes[batch, bond_from, imp_h + sum(n_node_features[0:2])] = 1
                self.nodes[
                    batch, bond_from, chirality + sum(n_node_features[0:3])
                ] = 1
            else:
                batch, bond_to, atom_type, charge, imp_h, bond_type, bond_from = add

                # add the new nodes to the node features tensors
                self.nodes[batch, bond_from, atom_type] = 1
                self.nodes[batch, bond_from, charge + n_node_features[0]] = 1
                self.nodes[batch, bond_from, imp_h + sum(n_node_features[0:2])] = 1
        elif constants.use_chirality:
            batch, bond_to, atom_type, charge, chirality, bond_type, bond_from = add

            # add the new nodes to the node features tensors
            self.nodes[batch, bond_from, atom_type] = 1
            self.nodes[batch, bond_from, charge + n_node_features[0]] = 1
            self.nodes[batch, bond_from, chirality + sum(n_node_features[0:2])] = 1
        else:
            batch, bond_to, atom_type, charge, bond_type, bond_from = add

            # add the new nodes to the node features tensors
            self.nodes[batch, bond_from, atom_type] = 1
            self.nodes[batch, bond_from, charge + n_node_features[0]] = 1

        # mask dummy edges (self-loops) introduced from adding node to empty graph
        batch_masked = batch[torch.nonzero(self.n_nodes[batch] != 0)]
        bond_to_masked = bond_to[torch.nonzero(self.n_nodes[batch] != 0)]
        bond_from_masked = bond_from[torch.nonzero(self.n_nodes[batch] != 0)]
        bond_type_masked = bond_type[torch.nonzero(self.n_nodes[batch] != 0)]

        # connect newly added nodes to the graphs
        self.edges[
            batch_masked, bond_to_masked, bond_from_masked, bond_type_masked
        ] = 1
        self.edges[
            batch_masked, bond_from_masked, bond_to_masked, bond_type_masked
        ] = 1

        # keep track of the newly added node
        self.n_nodes[batch] += 1

        return batch

    def _conn_nodes(self, conn: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        """
        Connects nodes in graphs which sampled the "connect" action.

        Args:
        ----
            conn (tuple) : Indices for "connect" actions sampled for batch of
                           graphs.

        Returns:
        -------
            batch (torch.Tensor) : The graphs a "connect" action was applied to,
                                   so the caller can fill their likelihood slot.
        """
        # get the action indices
        conn = [idx.long() for idx in conn]
        batch, bond_to, bond_type, bond_from = conn

        # apply the connect actions
        self.edges[batch, bond_from, bond_to, bond_type] = 1
        self.edges[batch, bond_to, bond_from, bond_type] = 1

        return batch

    def _copy_graph_tensors(
        self, terminate_idc: torch.Tensor, n_graphs_generated: int
    ) -> Tuple[int, int]:
        """
        Copies the node, edge and node-count tensors of the terminating graphs
        into the output buffers, and returns the slice they were written to so
        the caller can write its own likelihood buffers at the same rows.
        """
        begin_idx = n_graphs_generated
        end_idx = n_graphs_generated + len(terminate_idc)

        self.generated_nodes[begin_idx:end_idx] = self.nodes[terminate_idc]
        self.generated_edges[begin_idx:end_idx] = self.edges[terminate_idc]
        self.generated_n_nodes[begin_idx:end_idx] = self.n_nodes[terminate_idc]

        return begin_idx, end_idx

    def copy_terminated_graphs(
        self,
        terminate_idc: torch.Tensor,
        n_graphs_generated: int,
        likelihoods_sampled: torch.Tensor,
    ) -> int:
        """
        Copies terminated graphs (either because "terminate" action sampled, or
        invalid action sampled) to `generated_nodes` and `generated_edges`
        before they are removed from the running batch of graphs being generated.

        Args:
        ----
            terminate_idc (torch.Tensor) : Indices for graphs that will terminate
                                           this round.
            n_graphs_generated (int)     : Number of graphs generated thus far (not
                                           including those about to be copied).
            likelihoods_sampled (torch.Tensor) : NLLs for the newest sampled action
                                                 for each graph in a batch of graphs
                                                 (not yet included in `likelihoods`).

        Returns:
        -------
            n_graphs_generated (int) : Number of graphs generated thus far.
        """
        # record the terminating action's own likelihood before the copy
        self.likelihoods[terminate_idc, self.action_counter[terminate_idc]] = (
            likelihoods_sampled[terminate_idc]
        )

        begin_idx, end_idx = self._copy_graph_tensors(terminate_idc, n_graphs_generated)
        self.generated_likelihoods[begin_idx:end_idx] = self.likelihoods[terminate_idc]

        return end_idx

    def initialize_graph_batch(self) -> None:
        """
        Initializes a batch of empty graphs (zero `torch.Tensor`s) to begin the
        generation process. Creates the following:
            self.nodes (torch.Tensor)   : Empty node features tensor (batch).
            self.edges (torch.Tensor)   : Empty edge features tensor (batch).
            self.n_nodes (torch.Tensor) : Number of nodes per graph in (batch),
                                          currently all 0.

        Also, creates a dummy "non-empty" graph at index 0, so that the models
        do not freak out when they receive entirely zero torch tensors as input
        (haven't found a more elegant solution to this problem; without the
        dummy non-empty graph, there is a silent error in the message update
        function of the MPNNs).
        """
        # define tensor shapes
        node_shape = [self.batch_size] + constants.dim_nodes
        edge_shape = [self.batch_size] + constants.dim_edges
        n_nodes_shape = [self.batch_size]

        # initialize tensors
        self.nodes = torch.zeros(
            node_shape, dtype=torch.float32, device=constants.device
        )
        self.edges = torch.zeros(
            edge_shape, dtype=torch.float32, device=constants.device
        )
        # int16 for the reason given in `allocate_graph_tensors`: int8 wraps at
        # the 128th atom and every later add action is then discarded as invalid.
        self.n_nodes = torch.zeros(
            n_nodes_shape, dtype=torch.int16, device=constants.device
        )

        # Per-graph action counter.  The likelihood buffer must be indexed by
        # how many actions *this graph* has taken, not by the global generation
        # round: a slot that terminates is immediately reused for a new
        # molecule, so a global index both overflows the buffer and writes each
        # molecule's likelihoods at the wrong columns.
        self.action_counter = torch.zeros(
            self.batch_size, dtype=torch.long, device=constants.device
        )

        # add a dummy non-empty graph at idx 0, since models cannot receive
        # purely empty graphs
        self.nodes[0] = torch.ones(([1] + constants.dim_nodes), device=constants.device)
        self.edges[0, 0, 0, 0] = 1
        self.n_nodes[0] = 1

    def reset_graphs(self, idc: torch.Tensor) -> None:
        """
        Resets the `nodes` and `edges` tensors by reseting graphs which sampled
        invalid actions (indicated by `idc`). Updates the following:
            self.nodes_reset (torch.Tensor)   : Reset node features tensor (batch).
            self.edges_reset (torch.Tensor)   : Reset edge features tensor (batch).
            self.n_nodes_reset (torch.Tensor) : Reset number of nodes per graph
                                                (batch).
            self.likelihoods_reset (torch.Tensor) : Reset sampled NLL per action
                                                    for graphs (batch).

        Args:
        ----
            idc (torch.Tensor) : Indices corresponding to graphs to reset.
        """
        # Reset the "bad" graphs by writing zeros straight into the existing
        # buffers. Building a zero tensor for each field only to assign it away
        # allocated one tensor per field the size of the reset slice on every
        # one of the hundreds of rounds in a batch, which at `max_n_nodes` 108
        # is tens of megabytes of churn per molecule built.
        if len(idc) > 0:
            self.nodes[idc] = 0
            self.edges[idc] = 0
            self.n_nodes[idc] = 0
            for buffer in self._running_likelihood_buffers():
                buffer[idc] = 0

            self.action_counter[idc] = 0

        # create a dummy non-empty graph
        self.nodes[0] = 1.0
        self.edges[0, 0, 0, 0] = 1
        self.n_nodes[0] = 1

    def _action_indices(
        self, action_probs_one_hot: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        """
        Turns a one-hot sample over the flattened action space into per-action
        index tuples, and flags the graphs whose sampled action is invalid.

        Args:
        ----
            action_probs_one_hot (torch.Tensor) : One sampled action per graph,
                                                  one-hot over the flat action
                                                  space.

        Returns:
        -------
            f_add_idc (torch.Tensor)   : Indices corresponding to "add" action.
            f_conn_idc (torch.Tensor)  : Indices corresponding to "connect" action.
            f_term_idc (torch.Tensor)  : Indices corresponding to "terminate" action.
            invalid_idc (torch.Tensor) : Indices corresponding graphs which sampled
                                         an invalid action.
        """
        # reshape the one-hot sample back out of the flattened action space
        f_add_shape = (self.batch_size, *constants.dim_f_add)
        f_conn_shape = (self.batch_size, *constants.dim_f_conn)

        # get len of flattened segment of action probabilities corresponding to "add" action
        f_add_size = np.prod(constants.dim_f_add)

        f_add = torch.reshape(action_probs_one_hot[:, :f_add_size], f_add_shape)
        f_conn = torch.reshape(
            action_probs_one_hot[:, f_add_size:-1], f_conn_shape
        )
        f_term = action_probs_one_hot[:, -1]

        f_add_idc = torch.nonzero(f_add, as_tuple=True)
        f_conn_idc = torch.nonzero(f_conn, as_tuple=True)
        f_term_idc = torch.nonzero(f_term).view(-1)

        # get indices for the "add" action
        f_add_from = self.n_nodes[f_add_idc[0]]
        f_add_idc = (*f_add_idc, f_add_from)

        # get indices for the "connect" action
        f_conn_from = self.n_nodes[f_conn_idc[0]] - 1
        f_conn_idc = (*f_conn_idc, f_conn_from)

        # get indices for the invalid add and connect actions
        invalid_idc, max_node_idc = self.get_invalid_actions(f_add_idc, f_conn_idc)

        # change "connect to" index for graphs trying to add more than max n nodes
        f_add_idc[-1][max_node_idc] = 0

        return f_add_idc, f_conn_idc, f_term_idc, invalid_idc

    def get_actions(self, action_probs: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        Samples the input batch of action probabilities for a batch of actions to apply to the
        graphs, and separates the action indices.

        Args:
        ----
            action_probs (torch.Tensor) : action probabilities for a batch of graphs.

        Returns:
        -------
            f_add_idc (torch.Tensor)   : Indices corresponding to "add" action.
            f_conn_idc (torch.Tensor)  : Indices corresponding to "connect" action.
            f_term_idc (torch.Tensor)  : Indices corresponding to "terminate" action.
            invalid_idc (torch.Tensor) : Indices corresponding graphs which sampled
                                         an invalid action.
            likelihoods (torch.Tensor) : NLLs per action corresponding to graphs
                                         in batch.
        """
        action_dist = torch.distributions.Multinomial(1, probs=action_probs)
        action_probs_one_hot = action_dist.sample()

        likelihoods = action_probs[action_probs_one_hot == 1]

        f_add_idc, f_conn_idc, f_term_idc, invalid_idc = self._action_indices(
            action_probs_one_hot
        )

        return f_add_idc, f_conn_idc, f_term_idc, invalid_idc, likelihoods

    def get_invalid_actions(
        self, f_add_idc: Tuple[torch.Tensor, ...], f_conn_idc: Tuple[torch.Tensor, ...]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Gets the indices corresponding to any invalid sampled actions.

        Args:
        ----
            f_add_idc (torch.Tensor)  : Indices for "add" actions for batch of
                                        graphs.
            f_conn_idc (torch.Tensor) : Indices for the "connect" actions for
                                        batch of graphs.

        Returns:
        -------
            invalid_action_idc (torch.Tensor) : Indices corresponding to all invalid
                                                actions (include the indices below).
            invalid_action_idc_needing_reset (torch.Tensor) : Indices corresponding
                                                              to add actions attempting
                                                              to add more than the
                                                              maximum number of nodes.
                                                              These must be treated
                                                              separately because
                                                              the "connect to" index
                                                              needs to be reset.
        """
        n_max_nodes = constants.dim_nodes[0]

        # empty graphs for which "add" action sampled
        f_add_empty_graphs = torch.nonzero(self.n_nodes[f_add_idc[0]] == 0)

        # get invalid indices for when adding a new node to a non-empty graph
        invalid_add_idx_tmp = torch.nonzero(f_add_idc[1] >= self.n_nodes[f_add_idc[0]])
        combined = torch.cat((invalid_add_idx_tmp, f_add_empty_graphs)).squeeze(1)
        uniques, counts = combined.unique(return_counts=True)
        invalid_add_idc = uniques[counts == 1].unsqueeze(dim=1)  # set diff

        # get invalid indices for when adding a new node to an empty graph
        invalid_add_empty_idc = torch.nonzero(
            f_add_idc[1] != self.n_nodes[f_add_idc[0]]
        )
        combined = torch.cat((invalid_add_empty_idc, f_add_empty_graphs)).squeeze(1)
        uniques, counts = combined.unique(return_counts=True)
        invalid_add_empty_idc = uniques[counts > 1].unsqueeze(dim=1)  # set intersection

        # get invalid indices for when adding more nodes than possible
        invalid_madd_idc = torch.nonzero(f_add_idc[-1].float() >= n_max_nodes)

        # get invalid indices for when connecting a node to nonexisting node
        invalid_conn_idc = torch.nonzero(f_conn_idc[1] >= self.n_nodes[f_conn_idc[0]])

        # get invalid indices for when "connecting" a node in a graph with zero nodes
        invalid_conn_nonex_idc = torch.nonzero(self.n_nodes[f_conn_idc[0]] == 0)

        # get invalid indices for when creating self-loops
        invalid_sconn_idc = torch.nonzero(f_conn_idc[1] == f_conn_idc[-1])

        # Get invalid indices for when attempting to add multiple edges. The
        # handful of positions are gathered before the bond-type axis is summed,
        # because summing first reduced the whole (batch, N, N, n_edge_features)
        # tensor and allocated a (batch, N, N) intermediate -- 9M elements and
        # 12 MB per generation round at `max_n_nodes` 108 and batch 256 -- to
        # read a few dozen of its entries.
        invalid_dconn_idc = torch.nonzero(
            self.edges[
                f_conn_idc[0].long(), f_conn_idc[1].long(), f_conn_idc[-1].long()
            ].sum(-1)
            == 1
        )

        # only need one invalid index per graph
        invalid_action_idc = torch.unique(
            torch.cat(
                (
                    f_add_idc[0][invalid_add_idc],
                    f_add_idc[0][invalid_add_empty_idc],
                    f_conn_idc[0][invalid_conn_idc],
                    f_conn_idc[0][invalid_conn_nonex_idc],
                    f_conn_idc[0][invalid_sconn_idc],
                    f_conn_idc[0][invalid_dconn_idc],
                    f_add_idc[0][invalid_madd_idc],
                )
            )
        )

        # keep track of invalid indices which require reseting during the final
        # `apply_action()`
        invalid_action_idc_needing_reset = torch.unique(
            torch.cat((invalid_madd_idc, f_add_empty_graphs))
        )

        return invalid_action_idc, invalid_action_idc_needing_reset

    def graph_to_graph(self, idx: int) -> GenerationGraph:
        """
        Converts a molecular graph representation from the individual node and
        edge feature tensors into `GenerationGraph` objects.

        Args:
        ----
            idx (int) : Index for the molecular graph to convert.

        Returns:
        -------
            graph (GenerationGraph) : Generated graph.
        """

        # node_idx -> desired CIP code for the graph currently being decoded
        desired_cip: dict = {}

        def _apply_chirality(molecule: rdkit.Chem.Mol, centers: dict) -> None:
            """
            Restores R/S stereochemistry recorded while decoding the atoms.

            A CIP code depends on the neighbor ordering, so it cannot be
            written onto an isolated atom.  Each center is given a tetrahedral
            tag, RDKit recomputes the codes, and centers that came out with the
            wrong handedness are flipped.
            """
            from rdkit.Chem import ChiralType

            wanted = {
                i: c
                for i, c in centers.items()
                if c in ("R", "S") and i < molecule.GetNumAtoms()
            }
            if not wanted:
                return
            try:
                rdkit.Chem.SanitizeMol(molecule)
            except (ValueError, RuntimeError):
                return
            for i in wanted:
                molecule.GetAtomWithIdx(i).SetChiralTag(ChiralType.CHI_TETRAHEDRAL_CW)
            rdkit.Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)
            flipped = False
            for i, code in wanted.items():
                atom = molecule.GetAtomWithIdx(i)
                if atom.GetPropsAsDict().get("_CIPCode") != code:
                    atom.SetChiralTag(ChiralType.CHI_TETRAHEDRAL_CCW)
                    flipped = True
            if flipped:
                rdkit.Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)

        def _features_to_atom(
            node_idx: int, node_features: torch.Tensor
        ) -> rdkit.Chem.Atom:
            """
            Converts the node feature vector corresponding to the specified node
            into an atom object.

            Args:
            ----
                node_idx (int)               : Index denoting the specific node
                                               on the graph to convert.
                node_features (torch.Tensor) : Node features tensor for one graph.

            Returns:
            -------
                new_atom (rdkit.Atom) : Atom object corresponding to specified
                                        node features.
            """
            # get all the nonzero indices in the specified node feature vector
            nonzero_idc = torch.nonzero(node_features[node_idx])

            # determine atom symbol
            atom_idx = nonzero_idc[0]
            atom_type = constants.atom_types[atom_idx]

            # initialize atom
            new_atom = rdkit.Chem.Atom(atom_type)

            # determine formal charge
            fc_idx = nonzero_idc[1] - constants.n_atom_types
            formal_charge = constants.formal_charge[fc_idx]

            new_atom.SetFormalCharge(formal_charge)  # set property

            # determine number of implicit Hs (if used)
            if not constants.use_explicit_H and not constants.ignore_H:
                total_num_h_idx = (
                    nonzero_idc[2] - constants.n_atom_types - constants.n_formal_charge
                )
                total_num_h = constants.imp_H[total_num_h_idx]

                # `_TotalNumHs` is a property RDKit never reads, so the H count
                # was discarded and every aromatic N-H heterocycle failed to
                # kekulize -- i.e. was scored invalid however good it was.
                new_atom.SetNumExplicitHs(int(total_num_h))
                new_atom.SetNoImplicit(True)
            elif constants.ignore_H:
                # Hs will be set with structure is "sanitized" (corrected) later
                # in `mol_to_graph()`
                pass

            # determine chirality (if used)
            if constants.use_chirality:
                cip_code_idx = (
                    nonzero_idc[-1]
                    - constants.n_atom_types
                    - constants.n_formal_charge
                    - (not constants.use_explicit_H and not constants.ignore_H)
                    * constants.n_imp_H
                )
                # Recorded, not set: RDKit recomputes CIP codes from chiral
                # tags during sanitisation and discards the property, so R and
                # S both decoded to the same achiral molecule.
                desired_cip[node_idx] = constants.chirality[cip_code_idx]

            return new_atom

        def _graph_to_mol(
            node_features: torch.Tensor, edge_features: torch.Tensor, n_nodes: int
        ) -> rdkit.Chem.Mol:
            """
            Converts input graph represenetation (node and edge features) into
            an `rdkit.Mol` object.

            Args:
            ----
                node_features (torch.Tensor) : Node features tensor.
                edge_features (torch.Tensor) : Edge features tensor.
                n_nodes (int)                : Number of nodes in the graph representation.

            Returns:
            -------
                molecule (rdkit.Chem.Mol) : Molecule object.
            """

            # create empty editable `rdkit.Chem.Mol` object
            molecule = rdkit.Chem.RWMol()
            desired_cip.clear()

            # add atoms to editable mol object. `AddAtom` returns the index it
            # placed the atom at, which on a fresh `RWMol` filled in node order
            # is the node index itself -- so the node-to-atom map this used to
            # build was `{0: 0, 1: 1, ...}` and both of its lookups per bond
            # below were indirection through an identity.
            for node_idx in range(n_nodes):
                molecule.AddAtom(_features_to_atom(node_idx, node_features))

            # add bonds to atoms in editable mol object; to not add the same bond twice
            # (which leads to an error), mask half of the edge features beyond diagonal.
            # Converted to lists once: the loop below reads three scalars per
            # bond, and reading them off the tensor cost three `.item()` calls
            # each, about 330 on a 110-bond molecule.
            edges_idc = torch.nonzero(edge_features * self.edge_mask).tolist()

            for begin, end, bond_idx in edges_idc:
                bond_type = constants.int_to_bondtype[bond_idx]
                if bond_type == rdkit.Chem.BondType.DATIVE:
                    # `self.edge_mask` is an upper triangle, so without this the
                    # bond is added from the LOWER node index to the higher one
                    # -- an ordering with nothing to do with which atom is the
                    # metal. A dative bond contributes valence to the atom it
                    # points at, so half of every generated metal complex came
                    # out with its coordination reversed, sanitizing cleanly
                    # into a different molecule. See `util.orient_dative_bond`.
                    oriented = util.orient_dative_bond(
                        molecule, begin, end, constants.dative_acceptors
                    )
                    if oriented is None:
                        # A dative bond between two non-metals, or between two
                        # metals. The model is free to propose one and this is
                        # what the validity funnel is for: returning None here
                        # counts the molecule invalid, where repairing the bond
                        # into a single bond would be exactly the repair
                        # CLAUDE.md's validity definition forbids.
                        return None
                    begin, end = oriented
                molecule.AddBond(begin, end, bond_type)

            try:  # convert editable mol object to non-editable mol object
                molecule = molecule.GetMol()
            except AttributeError:  # will throw an error if molecule is `None`
                pass

            if constants.ignore_H and molecule:
                try:  # correct for ignored Hs
                    rdkit.Chem.SanitizeMol(molecule)
                except (
                    ValueError
                ):  # throws exception if molecule is too ugly to correct
                    pass

            if constants.use_chirality and molecule and desired_cip:
                _apply_chirality(molecule, desired_cip)

            return molecule

        try:
            # first get the `rdkit.Mol` object corresponding to the selected
            # graph. Decoding reads the tensors element by element, and on CUDA
            # or MPS every such read blocks on a device-to-host sync -- one per
            # atom in `_features_to_atom()` alone, roughly 120 per molecule and
            # 600k over a 10,000-molecule sample. Copying to the host once
            # replaces all of them with a single transfer per molecule.
            mol = _graph_to_mol(
                self.generated_nodes[idx].cpu(),
                self.generated_edges[idx].cpu(),
                self.generated_n_nodes[idx].cpu(),
            )
        except (KeyError, IndexError, AttributeError):  # raised when graph is empty
            mol = None

        # use the `rdkit.Mol` object, and node and edge features tensors, to get
        # the `GenerationGraph` object. These stay on `constants.device`, since
        # `Analyzer` accumulates its feature histograms there.
        graph = GenerationGraph(
            constants=constants,
            molecule=mol,
            node_features=self.generated_nodes[idx],
            edge_features=self.generated_edges[idx],
        )
        return graph
