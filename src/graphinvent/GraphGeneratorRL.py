"""
Autoregressive molecular graph generation for the RL training loop.

`GraphGeneratorRL` extends `GraphGenerator` to also record per-action
log-likelihoods under the *prior* model in addition to the *agent* model.  Both
sets of likelihoods are needed to compute the augmented log-likelihood RL
objective:

    loss = ( log p_agent(a) - log p_prior(a) - σ · score(mol) )²

where σ (sigma) is a scaling constant that controls how strongly the score
signal pulls the agent away from the prior.

Everything about *how a graph is built* is inherited: the action validity rules,
the empty-graph batch initialization and the whole tensor-to-`rdkit.Mol` decode
live in `GraphGenerator` and are not repeated here.  What this subclass
overrides is exactly the likelihood bookkeeping -- two buffers instead of one,
filled from two models instead of one -- plus the `sample()` signature that
takes those two models.
"""

# load general packages and functions
from typing import Tuple

import torch
from GraphGenerator import GraphGenerator

# load GraphINVENT-specific functions
from parameters.config import constants
from tqdm import tqdm


class GraphGeneratorRL(GraphGenerator):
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
        super().__init__(model, batch_size, condition_vector)

        # The agent and prior arrive at `sample()` rather than here; `Workflow`
        # constructs this generator with `model=None`.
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

        self._report_generation_rate(n_generated_graphs)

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
        # keep track of a few things...
        n_generated_so_far = 0
        t_bar = tqdm(total=self.batch_size)

        self._reset_batch_state()

        # generate graphs in a batch, saving graphs when either the terminate
        # action or an invalid action is sampled, until `self.batch_size` number
        # of graphs have been generated
        while n_generated_so_far < self.batch_size:
            # Predict log-probabilities directly with log_softmax rather than
            # taking log(softmax(logits).clamp(min=1e-6)): clamping truncates
            # low-probability actions at -13.8 and zeros out their gradients.
            if self.condition_vector is not None:
                cond = self.condition_vector.expand(self.nodes.shape[0], -1)
                agent_log_probs = torch.nn.functional.log_softmax(
                    self.agent_model(self.nodes, self.edges, condition_vector=cond),
                    dim=1,
                )
                prior_log_probs = torch.nn.functional.log_softmax(
                    self.prior_model(self.nodes, self.edges, condition_vector=cond),
                    dim=1,
                )
            else:
                agent_log_probs = torch.nn.functional.log_softmax(
                    self.agent_model(self.nodes, self.edges), dim=1
                )
                prior_log_probs = torch.nn.functional.log_softmax(
                    self.prior_model(self.nodes, self.edges), dim=1
                )

            # sample the actions from the predicted action probabilities
            add, conn, term, invalid, agent_log_likelihoods, prior_log_likelihoods = (
                self.get_actions(
                    agent_log_probs=agent_log_probs,
                    prior_log_probs=prior_log_probs,
                )
            )

            termination_idc = self._mark_terminations(term, invalid, n_generated_so_far)

            # copy the graphs indicated by `termination_idc` to the tensors for
            # finished graphs (i.e. `generated_{nodes/edges}`)
            n_generated_so_far = self.copy_terminated_graphs(
                termination_idc,
                n_generated_so_far,
                agent_log_likelihoods,
                prior_log_likelihoods,
            )

            # apply actions to all graphs (note: applies dummy actions to
            # terminated graphs, since output will be reset anyways)
            self.apply_actions(
                add,
                conn,
                agent_likelihoods_sampled=agent_log_likelihoods,
                prior_likelihoods_sampled=prior_log_likelihoods,
            )

            # after actions are applied, reset graphs which were set to
            # terminate this round (including the dummy at index 0 if needed)
            self.reset_graphs(termination_idc)

            # update variables for tracking the progress
            t_bar.update(len(termination_idc))

        t_bar.close()  # done sampling

        return n_generated_so_far

    def _allocate_likelihood_tensors(
        self, likelihoods_shape: tuple, n_allocate: int
    ) -> None:
        """
        Allocates an agent and a prior buffer where the supervised generator
        allocates one.  The generated buffers hold LOG-likelihoods here, which
        is why they are not simply named after their running counterparts:
        `copy_terminated_graphs` takes the log when it copies.
        """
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

    def _running_likelihood_buffers(self) -> list:
        """The agent and prior buffers for the graphs still being built."""
        return [self.agent_likelihoods, self.prior_likelihoods]

    def _likelihood_buffers(self) -> list:
        """Every likelihood buffer, running and generated, to zero per batch."""
        return [
            *self._running_likelihood_buffers(),
            self.generated_agent_loglikelihoods,
            self.generated_prior_loglikelihoods,
        ]

    def apply_actions(
        self,
        add: Tuple[torch.Tensor, ...],
        conn: Tuple[torch.Tensor, ...],
        agent_likelihoods_sampled: torch.Tensor,
        prior_likelihoods_sampled: torch.Tensor,
    ) -> None:
        """
        Applies the batch of sampled actions (specified by `add` and `conn`) to
        the batch of graphs under construction, exactly as the supervised
        generator does, and then records BOTH likelihoods per action rather than
        one.  The node and edge writes themselves are inherited.

        Args:
        ----
            add (tuple)            : Indices for "add" actions sampled for batch
                                     of graphs.
            conn (tuple)           : Indices for "connect" actions sampled for batch
                                     of graphs.
            agent_likelihoods_sampled (torch.Tensor) : Likelihood per action sampled
                                                       for the most recent set of
                                                       actions (agent).
            prior_likelihoods_sampled (torch.Tensor) : Likelihood per action sampled
                                                       for the most recent set of
                                                       actions (prior).
        """
        batch_add = self._add_nodes(add)
        self._record_likelihoods(
            batch_add, agent_likelihoods_sampled, prior_likelihoods_sampled
        )

        batch_conn = self._conn_nodes(conn)
        self._record_likelihoods(
            batch_conn, agent_likelihoods_sampled, prior_likelihoods_sampled
        )

    def _record_likelihoods(
        self,
        batch: torch.Tensor,
        agent_likelihoods_sampled: torch.Tensor,
        prior_likelihoods_sampled: torch.Tensor,
    ) -> None:
        """
        Records both models' likelihoods at each graph's own action index, then
        advances that index.  See `initialize_graph_batch` for why the counter
        is per graph rather than the global generation round.
        """
        self.agent_likelihoods[batch, self.action_counter[batch]] = (
            agent_likelihoods_sampled[batch]
        )
        self.prior_likelihoods[batch, self.action_counter[batch]] = (
            prior_likelihoods_sampled[batch]
        )
        self.action_counter[batch] += 1

    def copy_terminated_graphs(
        self,
        terminate_idc: torch.Tensor,
        n_graphs_generated: int,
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
        # record the terminating action's own likelihoods before the copy
        self.agent_likelihoods[terminate_idc, self.action_counter[terminate_idc]] = (
            agent_likelihoods[terminate_idc]
        )
        self.prior_likelihoods[terminate_idc, self.action_counter[terminate_idc]] = (
            prior_likelihoods[terminate_idc]
        )

        begin_idx, end_idx = self._copy_graph_tensors(
            terminate_idc, n_graphs_generated
        )

        # `self.agent_likelihoods` and `self.prior_likelihoods` already store
        # exact per-action log-probabilities from `log_softmax`, with zero in
        # unused padding columns (log(1) = 0), so they copy straight through
        # without clamping or gradient truncation.
        self.generated_agent_loglikelihoods[begin_idx:end_idx] = (
            self.agent_likelihoods[terminate_idc]
        )
        self.generated_prior_loglikelihoods[begin_idx:end_idx] = (
            self.prior_likelihoods[terminate_idc]
        )

        return end_idx

    def get_actions(
        self, agent_log_probs: torch.Tensor, prior_log_probs: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        """
        Samples the input batch of action log-probabilities for a batch of
        actions to apply to the graphs, and separates the action indices.
        The action is sampled from the AGENT's distribution; both the agent's
        and the prior's exact log-probabilities for that action are read off
        directly from ``log_softmax``.

        Args:
        ----
            agent_log_probs (torch.Tensor) : log-probabilities for a batch of graphs (agent).
            prior_log_probs (torch.Tensor) : log-probabilities for a batch of graphs (prior).

        Returns:
        -------
            f_add_idc (torch.Tensor)   : Indices corresponding to "add" action.
            f_conn_idc (torch.Tensor)  : Indices corresponding to "connect" action.
            f_term_idc (torch.Tensor)  : Indices corresponding to "terminate" action.
            invalid_idc (torch.Tensor) : Indices corresponding graphs which sampled
                                         an invalid action.
            agent_log_likelihoods (torch.Tensor) : Log-likelihoods per action (agent).
            prior_log_likelihoods (torch.Tensor) : Log-likelihoods per action (prior).
        """
        action_dist = torch.distributions.Multinomial(1, probs=agent_log_probs.exp())
        action_probs_one_hot = action_dist.sample()

        agent_log_likelihoods = agent_log_probs[action_probs_one_hot == 1]
        prior_log_likelihoods = prior_log_probs[action_probs_one_hot == 1]

        f_add_idc, f_conn_idc, f_term_idc, invalid_idc = self._action_indices(
            action_probs_one_hot
        )

        return (
            f_add_idc,
            f_conn_idc,
            f_term_idc,
            invalid_idc,
            agent_log_likelihoods,
            prior_log_likelihoods,
        )
