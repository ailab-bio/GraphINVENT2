"""
Autoregressive molecular graph generation for the RL training loop.

`GraphGeneratorRL` extends the supervised-generation logic to also record
per-action log-likelihoods under the *prior* model in addition to the *agent*
model.  Both sets of likelihoods are needed to compute the augmented
log-likelihood RL objective:

    loss = ( log p_agent(a) - log p_prior(a) - σ · score(mol) )²

where σ (sigma) is a scaling constant that controls how strongly the score
signal pulls the agent away from the prior.

Like `GraphGenerator`, this class processes a whole batch of molecules in
parallel and supports the same three action types: add, connect, terminate.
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


class GraphGeneratorRL:
    """
    Generates a batch of molecular graphs while tracking agent *and* prior likelihoods.

    At each generation step both the agent model and the frozen prior model are
    queried.  The agent's action probabilities is used to sample the next action; both the agent
    log-probability and the prior log-probability for that action are recorded.
    These per-action likelihoods are summed at the end and returned alongside
    the finished molecules so the RL loss can be computed.

    The overall generation flow mirrors `GraphGenerator`:
    ``__init__`` → ``sample(agent, prior)`` → ``build_graphs()`` (loop) → return.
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

        # allocate tensors for finished graphs; these will get filled in
        # gradually as graphs terminate: `self.generated_nodes`,
        # `self.generated_edges`, `self.generated_n_nodes`,
        # `self.generated_agent_likelihoods`, and `self.properly_terminated`
        self.allocate_graph_tensors()

        # placeholder
        self.agent_model = None
        self.prior_model = None

    def sample(
        self, agent_model, prior_model
    ) -> Tuple[list, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Samples the model for new molecular graphs, and cleans up after
        `build_graphs()`.

        Args:
        ----
            agent_model (torch.nn.Module) : The agent model.
            prior_model (torch.nn.Module) : The prior model.

        Returns:
        -------
            graphs (list)                        : Generated molecular graphs
                                                   (`GenerationGraphs`s).
            generated_likelihoods (torch.Tensor) : Sampled likelihoods per action
                                                   for the generated graphs.
            final_loglikelihoods (torch.Tensor)  : Final total NLLs (sum) for the
                                                   generated graphs.
            properly_terminated (torch.Tensor)   : Binary vector indicating if graphs
                                                   were properly terminated (or not).
        """
        self.agent_model = agent_model
        self.prior_model = prior_model

        # build the graphs (these are stored as `self` attributes)
        n_generated_graphs = self.build_graphs()

        # get the time it took to generate graphs
        elapsed = time.time() - self.start_time
        print(f"Generated {n_generated_graphs} molecules in {elapsed:.4} s")
        print(f"--{n_generated_graphs / max(elapsed, 1e-9):4.5} molecules/s")

        # convert the molecular graphs (currently separate node and edge
        # features tensors) into `GenerationGraph` objects; sometimes
        # `n_generated_graphs` > `self.batch_size`, in which case the extra
        # generated graphs are discarded below
        graphs = [self.graph_to_graph(idx) for idx in range(self.batch_size)]

        # remove extra zero padding from NLLs
        generated_agent_loglikelihoods_sum = torch.sum(
            self.generated_agent_loglikelihoods, dim=1
        )[: self.batch_size]
        generated_prior_loglikelihoods_sum = torch.sum(
            self.generated_prior_loglikelihoods, dim=1
        )[: self.batch_size]

        # remove extra padding from `properly_terminated` tensor
        properly_terminated = self.properly_terminated[: self.batch_size]

        return (
            graphs,
            generated_agent_loglikelihoods_sum,
            generated_prior_loglikelihoods_sum,
            properly_terminated,
        )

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
        generation_round = 0

        # Reset all per-batch state.  `Workflow.sample_molecules` reuses one
        # generator across batches; without this, half-built graphs from the
        # previous batch are carried over and finish as "new" molecules, and
        # their stale likelihood columns corrupt the reported NLLs.
        self.initialize_graph_batch()
        self.generated_nodes.zero_()
        self.generated_edges.zero_()
        self.generated_n_nodes.zero_()
        self.agent_likelihoods.zero_()
        self.generated_agent_loglikelihoods.zero_()
        self.prior_likelihoods.zero_()
        self.generated_prior_loglikelihoods.zero_()
        self.properly_terminated.zero_()

        # generate graphs in a batch, saving graphs when either the terminate
        # action or an invalid action is sampled, until `self.batch_size` number
        # of graphs have been generated
        while n_generated_so_far < self.batch_size:
            # predict the action probabilities for this batch of graphs
            if self.condition_vector is not None:
                cond = self.condition_vector.expand(self.nodes.shape[0], -1)
                agent_action_probs = softmax(
                    self.agent_model(self.nodes, self.edges, condition_vector=cond)
                )
                prior_action_probs = softmax(
                    self.prior_model(self.nodes, self.edges, condition_vector=cond)
                )
            else:
                agent_action_probs = softmax(self.agent_model(self.nodes, self.edges))
                prior_action_probs = softmax(self.prior_model(self.nodes, self.edges))

            # sample the actions from the predicted action probabilities
            add, conn, term, invalid, agent_likelihoods, prior_likelihoods = (
                self.get_actions(
                    agent_action_probs=agent_action_probs,
                    prior_action_probs=prior_action_probs,
                )
            )

            # Exclude the dummy graph at index 0 from both sets before any
            # counting.  The dummy must never be written to the output buffer.
            term_real = term[term != 0]
            invalid_real = invalid[invalid != 0]
            termination_idc = torch.cat((term_real, invalid_real))

            # Mark output-buffer slots for properly-terminated graphs as 1.
            # term_real graphs are copied first, so the first len(term_real)
            # positions from n_generated_so_far are the correct ones to mark.
            self.properly_terminated[
                n_generated_so_far : (n_generated_so_far + len(term_real))
            ] = 1

            # copy the graphs indicated by `termination_idc` to the tensors for
            # finished graphs (i.e. `generated_{nodes/edges}`)
            n_generated_so_far = self.copy_terminated_graphs(
                termination_idc,
                n_generated_so_far,
                generation_round,
                agent_likelihoods,
                prior_likelihoods,
            )

            # apply actions to all graphs (note: applies dummy actions to
            # terminated graphs, since output will be reset anyways)
            self.apply_actions(
                add,
                conn,
                generation_round,
                agent_likelihoods_sampled=agent_likelihoods,
                prior_likelihoods_sampled=prior_likelihoods,
            )

            # after actions are applied, reset graphs which were set to
            # terminate this round (including the dummy at index 0 if needed)
            self.reset_graphs(termination_idc)

            # update variables for tracking the progress
            t_bar.update(len(termination_idc))
            generation_round += 1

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

        # placeholder for sampled NLL per action for all graphs
        self.agent_likelihoods = torch.zeros(likelihoods_shape, device=constants.device)
        self.prior_likelihoods = torch.zeros(likelihoods_shape, device=constants.device)

        # placeholder for sampled NLLs per action for all finished graphs
        self.generated_agent_loglikelihoods = torch.zeros(
            (n_allocate, *likelihoods_shape[1:]), device=constants.device
        )
        self.generated_prior_loglikelihoods = torch.zeros(
            (n_allocate, *likelihoods_shape[1:]), device=constants.device
        )

        # placeholder for graph termination status (1 == properly terminated,
        # 0 == improper)
        self.properly_terminated = torch.zeros(
            n_allocate, dtype=torch.int8, device=constants.device
        )

    def apply_actions(
        self,
        add: Tuple[torch.Tensor, ...],
        conn: Tuple[torch.Tensor, ...],
        generation_round: int,
        agent_likelihoods_sampled: torch.Tensor,
        prior_likelihoods_sampled: torch.Tensor,
    ) -> None:
        """
        Applies the batch of sampled actions (specified by `add` and `conn`) to
        the batch of graphs under construction. Also adds the NLLs for the newly
        sampled actions (`likelihoods_sampled`) to the running list of NLLs.
        Updates the following tensors:
            self.nodes (torch.Tensor)             : Updated node features tensor
                                                    (batch).
            self.edges (torch.Tensor)             : Updated edge features tensor
                                                    (batch).
            self.n_nodes (torch.Tensor)           : Updated number of nodes per
                                                    graph (batch).
            self.agent_likelihoods (torch.Tensor) : Updated agent-sampled likelihood
                                                    per action for graphs (batch).
            self.prior_likelihoods (torch.Tensor) : Updated prior-sampled likelihood
                                                    per action for graphs (batch).

        Args:
        ----
            add (tuple)            : Indices for "add" actions sampled for batch
                                     of graphs.
            conn (tuple)           : Indices for "connect" actions sampled for batch
                                     of graphs.
            generation_round (int) : Indicates current generation round.
            agent_likelihoods_sampled (torch.Tensor) : Likelihood per action sampled
                                                       for the most recent set of
                                                       actions (agent).
            prior_likelihoods_sampled (torch.Tensor) : Likelihood per action sampled
                                                       for the most recent set of
                                                       actions (prior).
        """

        def _add_nodes(
            add: Tuple[torch.Tensor, ...],
            generation_round: int,
            agent_likelihoods_sampled: torch.Tensor,
            prior_likelihoods_sampled: torch.Tensor,
        ) -> None:
            """
            Adds new nodes to graphs which sampled the "add" action.

            Args:
            ----
                add (tuple)            : Indices for "add" actions sampled for batch
                                         of graphs.
                generation_round (int) : Indicates current generation round.
                agent_likelihoods_sampled (torch.Tensor) : Likelihood per action
                                                           sampled for the most recent
                                                           set of actions (agent).
                prior_likelihoods_sampled (torch.Tensor) : Likelihood per action
                                                           sampled for the most recent
                                                           set of actions (prior).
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

            # mask dummy edges (self-loops) introduced from adding node to empty
            # graph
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

            # record at this graph's own action index, then advance it
            self.agent_likelihoods[batch, self.action_counter[batch]] = (
                agent_likelihoods_sampled[batch]
            )
            self.prior_likelihoods[batch, self.action_counter[batch]] = (
                prior_likelihoods_sampled[batch]
            )
            self.action_counter[batch] += 1

        def _conn_nodes(
            conn: Tuple[torch.Tensor, ...],
            generation_round: int,
            agent_likelihoods_sampled: torch.Tensor,
            prior_likelihoods_sampled: torch.Tensor,
        ) -> None:
            """
            Connects nodes in graphs which sampled the "connect" action.

            Args:
            ----
                conn (tuple)           : Indices for "connect" actions sampled for
                                         batch of graphs.
                generation_round (int) : Indicates current generation round.
                agent_likelihoods_sampled (torch.Tensor) : Likelihood per action
                                                           sampled for the most recent
                                                           set of actions (agent).
                prior_likelihoods_sampled (torch.Tensor) : Likelihood per action
                                                           sampled for the most recent
                                                           set of actions (prior).
            """
            # get the action indices
            conn = [idx.long() for idx in conn]
            batch, bond_to, bond_type, bond_from = conn

            # apply the connect actions
            self.edges[batch, bond_from, bond_to, bond_type] = 1
            self.edges[batch, bond_to, bond_from, bond_type] = 1

            # record at this graph's own action index, then advance it
            self.agent_likelihoods[batch, self.action_counter[batch]] = (
                agent_likelihoods_sampled[batch]
            )
            self.prior_likelihoods[batch, self.action_counter[batch]] = (
                prior_likelihoods_sampled[batch]
            )
            self.action_counter[batch] += 1

        # first applies the "add" action to all graphs in batch (note: does nothing
        # if a graph did not sample "add")
        _add_nodes(
            add, generation_round, agent_likelihoods_sampled, prior_likelihoods_sampled
        )

        # then applies the "connect" action to all graphs in batch (note: does
        # nothing if a graph did not sample "connect")
        _conn_nodes(
            conn, generation_round, agent_likelihoods_sampled, prior_likelihoods_sampled
        )

    def copy_terminated_graphs(
        self,
        terminate_idc: torch.Tensor,
        n_graphs_generated: int,
        generation_round: int,
        agent_likelihoods: torch.Tensor,
        prior_likelihoods: torch.Tensor,
    ) -> int:
        """
        Copies terminated graphs (either because "terminate" action or invalid
        action sampled) to `generated_nodes` and `generated_edges` before they
        are removed from the running batch of graphs being generated.

        Args:
        ----
            terminate_idc (torch.Tensor)     : Indices for graphs that will terminate
                                               this round.
            n_graphs_generated (int)         : Number of graphs generated thus far
                                               (not including those about to be copied).
            generation_round (int)           : Indicates the current generation
                                               round (running count).
            agent_likelihoods (torch.Tensor) : Agent likelihoods for the newest
                                               sampled action for each graph in
                                               a batch of graphs (not yet included
                                               in `likelihoods`).
            prior_likelihoods (torch.Tensor) : Prior likelihoods for the newest
                                               sampled action for each graph in
                                               a batch of graphs (not yet included
                                               in `likelihoods`).

        Returns:
        -------
            n_graphs_generated (int) : Number of graphs generated thus far.
        """
        # sum the sampled likelihoods
        self.agent_likelihoods[terminate_idc, self.action_counter[terminate_idc]] = (
            agent_likelihoods[terminate_idc]
        )
        self.prior_likelihoods[terminate_idc, self.action_counter[terminate_idc]] = (
            prior_likelihoods[terminate_idc]
        )

        # number of graphs to be terminated
        n_done_graphs = len(terminate_idc)

        # copy the new graphs to the finished tensors
        nodes_local = self.nodes[terminate_idc]
        edges_local = self.edges[terminate_idc]
        n_nodes_local = self.n_nodes[terminate_idc]
        generated_agent_likelihoods_local = self.agent_likelihoods[terminate_idc]
        generated_prior_likelihoods_local = self.prior_likelihoods[terminate_idc]

        begin_idx = n_graphs_generated
        end_idx = n_graphs_generated + n_done_graphs
        self.generated_nodes[begin_idx:end_idx] = nodes_local
        self.generated_edges[begin_idx:end_idx] = edges_local
        self.generated_n_nodes[begin_idx:end_idx] = n_nodes_local

        # Padding columns are exactly 0; map them to 1 so log() gives 0 and they
        # contribute nothing.  Slicing by the global round instead (as this used
        # to) clamped a restarted slot's leading zeros to 1e-6, adding a spurious
        # -13.8 per padded column to every reported log-likelihood.
        def _safe_log(x: torch.Tensor) -> torch.Tensor:
            return torch.log(torch.where(x == 0, torch.ones_like(x), x.clamp(min=1e-6)))

        self.generated_agent_loglikelihoods[begin_idx:end_idx] = _safe_log(
            generated_agent_likelihoods_local
        )
        self.generated_prior_loglikelihoods[begin_idx:end_idx] = _safe_log(
            generated_prior_likelihoods_local
        )

        n_graphs_generated += n_done_graphs  # update count

        return n_graphs_generated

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

        # add a dummy non-empty graph at idx 0, since models cannot receive purely empty graphs
        self.nodes[0] = torch.ones(([1] + constants.dim_nodes), device=constants.device)
        self.edges[0, 0, 0, 0] = 1
        self.n_nodes[0] = 1

    def reset_graphs(self, idc: torch.Tensor) -> None:
        """
        Resets the `nodes` and `edges` tensors by reseting graphs which sampled
        invalid actions (indicated by `idc`). Updates the following:
            self.nodes_reset (torch.Tensor)       : Reset node features tensor (batch).
            self.edges_reset (torch.Tensor)       : Reset edge features tensor (batch).
            self.n_nodes_reset (torch.Tensor)     : Reset number of nodes per graph
                                                    (batch).
            self.likelihoods_reset (torch.Tensor) : Reset sampled NLL per action
                                                    for graphs (batch).

        Args:
        ----
            idc (torch.Tensor) : Indices corresponding to graphs to reset.
        """
        # Reset the "bad" graphs by writing zeros straight into the existing
        # buffers. Building a zero tensor for each field only to assign it away
        # allocated five tensors the size of the reset slice on every one of the
        # hundreds of rounds in a batch, which at `max_n_nodes` 108 is tens of
        # megabytes of churn per molecule built.
        if len(idc) > 0:
            self.nodes[idc] = 0
            self.edges[idc] = 0
            self.n_nodes[idc] = 0
            self.agent_likelihoods[idc] = 0
            self.prior_likelihoods[idc] = 0

            self.action_counter[idc] = 0

        # create a dummy non-empty graph
        self.nodes[0] = 1.0
        self.edges[0, 0, 0, 0] = 1
        self.n_nodes[0] = 1

    def get_actions(
        self, agent_action_probs: torch.Tensor, prior_action_probs: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        """
        Samples the input batch of action probabilities for a batch of actions to apply to the
        graphs, and separates the action indices.

        Args:
        ----
            agent_action_probs (torch.Tensor) : action probabilities for a batch of graphs (agent).
            prior_action_probs (torch.Tensor) : action probabilities for a batch of graphs (prior).

        Returns:
        -------
            f_add_idc (torch.Tensor)   : Indices corresponding to "add" action.
            f_conn_idc (torch.Tensor)  : Indices corresponding to "connect" action.
            f_term_idc (torch.Tensor)  : Indices corresponding to "terminate" action.
            invalid_idc (torch.Tensor) : Indices corresponding graphs which sampled
                                         an invalid action.
            agent_likelihoods (torch.Tensor) : Likelihoods per action corresponding
                                               to graphs in batch (agent).
            prior_likelihoods (torch.Tensor) : Likelihoods per action corresponding
                                               to graphs in batch (prior).
        """

        def _reshape_action_probs(
            action_probs: torch.Tensor, batch_size: int
        ) -> Tuple[torch.Tensor, ...]:
            """
            Reshapes the input batch of action probabilities (inverse to flattening).

            Args:
            ----
                action_probs (torch.Tensor) : action probabilities for a batch of graphs.
                batch_size (int)    : Batch size.

            Returns:
            -------
                f_add (torch.Tensor)  : Reshaped action probabilities segment for "add" action.
                f_conn (torch.Tensor) : Reshaped action probabilities segment for "connect" action.
                f_term (torch.Tensor) : Reshaped action probabilities segment for "terminate" action.
            """
            # get shapes of "add" and "connect" actions
            f_add_shape = (batch_size, *constants.dim_f_add)
            f_conn_shape = (batch_size, *constants.dim_f_conn)

            # get length of flattened segment of action probabilities corresponding to "add"
            # action
            f_add_size = np.prod(constants.dim_f_add)

            # reshape the various action probabilities components
            f_add = torch.reshape(action_probs[:, :f_add_size], f_add_shape)
            f_conn = torch.reshape(action_probs[:, f_add_size:-1], f_conn_shape)
            f_term = action_probs[:, -1]

            return f_add, f_conn, f_term

        def _sample_action_probs(
            agent_action_probs: torch.Tensor,
            prior_action_probs: torch.Tensor,
            batch_size: int,
        ) -> Tuple[torch.Tensor, ...]:
            """
            Samples the input action probabilities for all graphs in the batch.

            Args:
            ----
                action_probs (torch.Tensor) : action probabilities for a batch of graphs.
                batch_size (int)    : Batch size.

            Returns:
            -------
                add_idc (torch.Tensor)  : Nonzero elements in `f_add`.
                conn_idc (torch.Tensor) : Nonzero elements in `f_conn`.
                term_idc (torch.Tensor) : Nonzero elements in `f_term`.
                agent_likelihoods (torch.Tensor) : Contains agent likelihoods
                                                   for sampled actions.
                prior_likelihoods (torch.Tensor) : Contains prior likelihoods
                                                   for sampled actions.
            """
            action_dist = torch.distributions.Multinomial(1, probs=agent_action_probs)
            action_probs_one_hot = action_dist.sample()
            f_add, f_conn, f_term = _reshape_action_probs(
                action_probs_one_hot, batch_size
            )

            agent_likelihoods = agent_action_probs[action_probs_one_hot == 1]
            prior_likelihoods = prior_action_probs[action_probs_one_hot == 1]

            add_idc = torch.nonzero(f_add, as_tuple=True)
            conn_idc = torch.nonzero(f_conn, as_tuple=True)
            term_idc = torch.nonzero(f_term).view(-1)

            return add_idc, conn_idc, term_idc, agent_likelihoods, prior_likelihoods

        # sample the action probabilities for all graphs in the batch for action indices
        f_add_idc, f_conn_idc, f_term_idc, agent_likelihoods, prior_likelihoods = (
            _sample_action_probs(
                agent_action_probs=agent_action_probs,
                prior_action_probs=prior_action_probs,
                batch_size=self.batch_size,
            )
        )

        # get indices for the "add" action
        f_add_from = self.n_nodes[f_add_idc[0]]
        f_add_idc = (*f_add_idc, f_add_from)

        # get indices for the "connect" action
        f_conn_from = self.n_nodes[f_conn_idc[0]] - 1
        f_conn_idc = (*f_conn_idc, f_conn_from)

        # get indices for the invalid add and connect actions
        invalid_idc, max_node_idc = self.get_invalid_actions(f_add_idc, f_conn_idc)

        # change "connect to" index for graphs trying to add more than max num nodes
        f_add_idc[-1][max_node_idc] = 0

        return (
            f_add_idc,
            f_conn_idc,
            f_term_idc,
            invalid_idc,
            agent_likelihoods,
            prior_likelihoods,
        )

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
        invalid_add_idc = uniques[counts == 1].unsqueeze(dim=1)  # set difference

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
        invalid_sconn_idc = torch.nonzero(f_conn_idc[1] == f_conn_idc[3])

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
        # "apply_action()"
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
            node_to_idx = {}
            desired_cip.clear()

            # add atoms to editable mol object
            for node_idx in range(n_nodes):
                atom_to_add = _features_to_atom(node_idx, node_features)
                molecule_idx = molecule.AddAtom(atom_to_add)
                node_to_idx[node_idx] = molecule_idx

            # add bonds to atoms in editable mol object; to not add the same
            # bond twice (which leads to an error), mask half of the edge
            # features beyond diagonal
            edges_idc = torch.nonzero(edge_features * self.edge_mask)

            for node_idx1, node_idx2, bond_idx in edges_idc:
                begin = node_to_idx[node_idx1.item()]
                end = node_to_idx[node_idx2.item()]
                bond_type = constants.int_to_bondtype[bond_idx.item()]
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
            # graph. Decoding reads the tensors one element at a time, and on
            # CUDA or MPS every such read blocks on a device-to-host sync: one
            # per atom in `_features_to_atom()` and one per bond in the `.item()`
            # calls that add it, roughly 120 per molecule and 600k over a
            # 10,000-molecule sample. Copying to the host once replaces all of
            # them with a single transfer per molecule.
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
