"""
Reusable neural network modules used by the GGNN model.

  MLP              -- multi-layer perceptron with SELU activations
  AttentionReadout -- attention-weighted graph-level pooling
  ActionProbReadout       -- predicts the full Action Probability Distribution (action probabilities)
"""

import torch


class AttentionReadout(torch.nn.Module):
    """
    Attention-weighted graph-level pooling, also known as "graph gather".

    Produces a single fixed-size embedding for the entire graph by computing
    a soft attention weight for each node and returning the weighted sum of
    node embeddings.  The attention scores are computed from a concatenation of
    each node's current hidden state and its original input features; this lets
    the network attend differently depending on both what has been learned and
    what the node originally looked like.

    Args:
        node_features:         Dimension of the original (input) node feature vectors.
        hidden_node_features:  Dimension of the hidden node state vectors.
        out_features:          Dimension of the output graph embedding.
        att_depth:             Number of layers in the attention MLP.
        att_hidden_dim:        Width of the attention MLP.
        att_dropout_p:         Dropout probability in the attention MLP.
        emb_depth:             Number of layers in the embedding MLP.
        emb_hidden_dim:        Width of the embedding MLP.
        emb_dropout_p:         Dropout probability in the embedding MLP.
        big_positive:          Large positive constant used to mask padding nodes
                               before the softmax (prevents padded positions from
                               receiving attention weight).
    """

    def __init__(
        self,
        node_features: int,
        hidden_node_features: int,
        out_features: int,
        att_depth: int,
        att_hidden_dim: int,
        att_dropout_p: float,
        emb_depth: int,
        emb_hidden_dim: int,
        emb_dropout_p: float,
        big_positive: float,
    ) -> None:
        super().__init__()

        self.big_positive = big_positive

        self.att_nn = MLP(
            in_features=node_features + hidden_node_features,
            hidden_layer_sizes=[att_hidden_dim] * att_depth,
            out_features=out_features,
            dropout_p=att_dropout_p,
        )
        self.emb_nn = MLP(
            in_features=hidden_node_features,
            hidden_layer_sizes=[emb_hidden_dim] * emb_depth,
            out_features=out_features,
            dropout_p=emb_dropout_p,
        )

    def forward(
        self,
        hidden_nodes: torch.Tensor,
        input_nodes: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            hidden_nodes: Final hidden states from message passing.
                          Shape: (batch, max_n_nodes, hidden_node_features)
            input_nodes:  Original node feature vectors.
                          Shape: (batch, max_n_nodes, n_node_features)
            node_mask:    True for real nodes, False for padding.
                          Shape: (batch, max_n_nodes)

        Returns:
            Graph-level embedding. Shape: (batch, out_features)
        """
        cat = torch.cat((hidden_nodes, input_nodes), dim=2)
        energy_mask = (node_mask == 0).float() * self.big_positive
        energies = self.att_nn(cat) - energy_mask.unsqueeze(-1)
        attention = torch.nn.functional.softmax(energies, dim=1)
        embedding = self.emb_nn(hidden_nodes)
        return torch.sum(attention * embedding, dim=1)


class MLP(torch.nn.Module):
    """
    Multi-layer perceptron with SELU activations and optional AlphaDropout.

    Each hidden layer is a `Linear → SELU → AlphaDropout` block.  Xavier
    uniform initialization is applied to all weight matrices.  Bias terms are
    always included so that the network can learn from graphs that start as
    all-zeros (e.g. an empty molecule at the first generation step).

    Args:
        in_features:         Number of input features.
        hidden_layer_sizes:  List of widths for each hidden layer.
                             Pass an empty list for a single linear layer.
        out_features:        Number of output features.
        dropout_p:           AlphaDropout probability (0.0 = no dropout).
    """

    def __init__(
        self,
        in_features: int,
        hidden_layer_sizes: list,
        out_features: int,
        dropout_p: float,
    ) -> None:
        super().__init__()

        sizes = [in_features, *hidden_layer_sizes, out_features]
        layers: list = []
        n_linear = len(sizes) - 1
        for i, (in_f, out_f) in enumerate(zip(sizes, sizes[1:])):
            linear = torch.nn.Linear(in_f, out_f, bias=True)
            torch.nn.init.xavier_uniform_(linear.weight)
            layers.append(linear)
            # No activation or dropout after the output layer: SELU would floor
            # the outputs at -1.7581, which for the action-probability head means
            # an invalid action's logit can never be pushed far negative, and
            # AlphaDropout would randomly perturb the final logits during
            # training.  (Layer indices are unchanged, so existing checkpoints
            # still load.)
            if i < n_linear - 1:
                layers.append(torch.nn.SELU())
                layers.append(torch.nn.AlphaDropout(dropout_p))
        self.seq = torch.nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.seq(x)


class ActionProbReadout(torch.nn.Module):
    """
    Predicts the Action Probability Distribution (action probabilities) for a batch of molecular graphs.

    The action probabilities encodes, for each graph, the probability of every possible next
    construction step:

      f_add[v, atom_type, charge, n_imp_H, (chirality,) bond_type]
          Probability of adding a new atom of a given type and bonding it to
          existing node v.

      f_conn[v, bond_type]
          Probability of adding a bond between two already-existing nodes,
          connecting to node v.

      f_term  (scalar)
          Probability of terminating the graph (declaring it complete).

    The readout is **node-equivariant** across atom slots:
      Tier 1 (per-node):  ``fAddNet1`` and ``fConnNet1`` transform each node's
                          hidden state into a per-node representation.
      Tier 2 (per-node, graph-conditioned): ``fAddNet2`` and ``fConnNet2`` score
                          each node independently from ``[tier1_v, graph_emb]``
                          with weights shared across all node positions, and
                          ``fTermNet2`` predicts the termination logit from
                          ``graph_emb`` alone.

    Sharing weights across node slots removes the ``O(max_n_nodes * |A|)``
    parameter blow-up of the original flattened readout, avoids suppressing
    unused high-index slots during pretraining on smaller molecules, and allows
    the same checkpoint weights to transfer directly across datasets with
    different ``max_n_nodes``.  Masking padding slots to ``big_negative`` makes
    the softmax distribution over valid actions invariant to ``max_n_nodes``.

    No activation is applied to the final output; callers are responsible for
    applying softmax (during training/loss) or sampling (during generation).

    Args:
        f_add_elems:      Number of elements in f_add per node
                          (= atom_types × charges × imp_H [× chirality] × bond_types).
        f_conn_elems:     Number of elements in f_conn per node (= bond_types).
        f_term_elems:     Always 1.
        mlp1_depth:       Depth of tier-1 MLPs.
        mlp1_dropout_p:   Dropout for tier-1 MLPs.
        mlp1_hidden_dim:  Width of tier-1 MLPs.
        mlp2_depth:       Depth of tier-2 MLPs.
        mlp2_dropout_p:   Dropout for tier-2 MLPs.
        mlp2_hidden_dim:  Width of tier-2 MLPs.
        graph_emb_size:   Dimension of the graph-level embedding.
        node_emb_size:    Dimension of each node's hidden state.
        big_negative:     Large negative constant used to mask padding slots
                          before softmax.
    """

    def __init__(
        self,
        f_add_elems: int,
        f_conn_elems: int,
        f_term_elems: int,
        mlp1_depth: int,
        mlp1_dropout_p: float,
        mlp1_hidden_dim: int,
        mlp2_depth: int,
        mlp2_dropout_p: float,
        mlp2_hidden_dim: int,
        graph_emb_size: int,
        node_emb_size: int,
        big_negative: float = -1e6,
    ) -> None:
        super().__init__()

        self.big_negative = big_negative

        # Tier 1 — per-node representation
        self.fAddNet1 = MLP(
            in_features=node_emb_size,
            hidden_layer_sizes=[mlp1_hidden_dim] * mlp1_depth,
            out_features=mlp1_hidden_dim,
            dropout_p=mlp1_dropout_p,
        )
        self.fConnNet1 = MLP(
            in_features=node_emb_size,
            hidden_layer_sizes=[mlp1_hidden_dim] * mlp1_depth,
            out_features=mlp1_hidden_dim,
            dropout_p=mlp1_dropout_p,
        )

        # Tier 2 — node-equivariant, graph-conditioned action logits.
        # `graph_embedding_batch` is concatenated LAST so that in a conditional
        # warm start the trailing `condition_embedding_dim` columns of
        # `seq.0.weight` remain the condition pathway.
        self.fAddNet2 = MLP(
            in_features=mlp1_hidden_dim + graph_emb_size,
            hidden_layer_sizes=[mlp2_hidden_dim] * mlp2_depth,
            out_features=f_add_elems,
            dropout_p=mlp2_dropout_p,
        )
        self.fConnNet2 = MLP(
            in_features=mlp1_hidden_dim + graph_emb_size,
            hidden_layer_sizes=[mlp2_hidden_dim] * mlp2_depth,
            out_features=f_conn_elems,
            dropout_p=mlp2_dropout_p,
        )
        self.fTermNet2 = MLP(
            in_features=graph_emb_size,
            hidden_layer_sizes=[mlp2_hidden_dim] * mlp2_depth,
            out_features=f_term_elems,
            dropout_p=mlp2_dropout_p,
        )

    def forward(
        self,
        node_level_output: torch.Tensor,
        graph_embedding_batch: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            node_level_output:     Hidden states for all nodes in the batch.
                                   Shape: (batch, max_n_nodes, hidden_node_features)
            graph_embedding_batch: Graph-level embeddings from AttentionReadout.
                                   Shape: (batch, graph_emb_size)
            node_mask:             Boolean mask; True for real nodes, False for padding.
                                   Shape: (batch, max_n_nodes)

        Returns:
            Flat, unnormalised action probabilities logits.
            Shape: (batch, max_n_nodes * f_add_elems + max_n_nodes * f_conn_elems + 1)
        """
        batch_sz, max_n_nodes, _ = node_level_output.shape

        # Tier-1: per-node representations (SELU separates the bare output
        # linear layer of tier 1 from the input linear layer of tier 2).
        f_add_1 = torch.nn.functional.selu(self.fAddNet1(node_level_output))
        f_conn_1 = torch.nn.functional.selu(self.fConnNet1(node_level_output))

        # Broadcast graph embedding to every node slot and score per node.
        graph_emb_expanded = graph_embedding_batch.unsqueeze(1).expand(
            batch_sz, max_n_nodes, -1
        )
        f_add_2 = self.fAddNet2(torch.cat((f_add_1, graph_emb_expanded), dim=-1))
        f_conn_2 = self.fConnNet2(torch.cat((f_conn_1, graph_emb_expanded), dim=-1))
        f_term_2 = self.fTermNet2(graph_embedding_batch)

        # Mask padding slots so the softmax distribution over valid actions is
        # invariant to `max_n_nodes`. On an empty graph (n_nodes == 0), slot 0
        # is the unique add target by construction (first atom placement).
        valid_add = node_mask.clone()
        empty = ~node_mask.any(dim=1)
        if empty.any():
            valid_add[empty, 0] = True
        f_add_2 = f_add_2.masked_fill(~valid_add.unsqueeze(-1), self.big_negative)
        f_conn_2 = f_conn_2.masked_fill(~node_mask.unsqueeze(-1), self.big_negative)

        # Flatten (batch, max_n_nodes, elems) → (batch, max_n_nodes * elems)
        f_add_flat = f_add_2.reshape(batch_sz, -1)
        f_conn_flat = f_conn_2.reshape(batch_sz, -1)

        # Concatenate: [f_add | f_conn | f_term]
        return torch.cat((f_add_flat, f_conn_flat, f_term_2), dim=1)
