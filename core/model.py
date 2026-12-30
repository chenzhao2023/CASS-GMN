"""Coronary segment matching with partial class coverage."""

import torch
import torch.nn.functional as F
from torch import nn

from .backbones import (
    EdgeAttention,
    GraphEmbedding,
    GraphNetwork,
    _init_matching_linear,
)
from .feature_encoder import VesselFeatureEncoder
from .probabilities import MatchingProbabilities


class CASSGMN(nn.Module):
    """Encode each case once and run message passing separately for each graph pair."""

    def __init__(self, cfg, data_info):
        super().__init__()
        classes = data_info["num_classes"]
        hidden, layers = cfg.eagmn_hidden_dim, cfg.eagmn_mlp_layers
        if classes < 2 or hidden < 1 or layers < 1:
            raise ValueError(
                "Expected at least two classes, a positive hidden size and at least one MLP layer."
            )
        for name in ("eagmn_message_steps", "eagmn_attention_steps"):
            value = getattr(cfg, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        self.message_steps = cfg.eagmn_message_steps
        self.coordination_tolerance = cfg.ssl_coordination_tolerance
        self.coordination_max_iterations = cfg.ssl_coordination_max_iterations
        self.feature_encoder = VesselFeatureEncoder(cfg, data_info)
        feature_dim = self.feature_encoder.output_dim
        self.encoder = GraphEmbedding(2 * feature_dim, 4 * feature_dim, 1, hidden, layers)
        self.core = GraphNetwork(hidden, layers, concat_factor=2)
        self.decoder = GraphEmbedding(hidden, hidden, hidden, hidden, layers)
        self.node_output = nn.Linear(hidden, 1)
        self.edge_output = nn.Linear(
            hidden, 1
        )  # Retain the edge head for checkpoint compatibility.
        for module in (self.encoder, self.core, self.decoder, self.node_output, self.edge_output):
            module.apply(_init_matching_linear)
        self.edge_attention = EdgeAttention(hidden, layers, cfg.eagmn_attention_steps)
        self.probabilities = MatchingProbabilities(feature_dim, classes, hidden)
        self.probabilities.apply(_init_matching_linear)

    def forward(self, graphs, pairs, reference_semantics):
        features = self.feature_encoder(graphs)
        query_rows, reference_rows = (
            pairs["candidate_query_node"],
            pairs["candidate_reference_node"],
        )
        query_features, reference_features = features[query_rows], features[reference_rows]
        nodes = torch.cat((query_features, reference_features), dim=1)
        senders, receivers = pairs["association_edge_index"]
        edges = torch.cat(
            (
                query_features[senders],
                query_features[receivers],
                reference_features[senders],
                reference_features[receivers],
            ),
            dim=1,
        )
        node_pairs = pairs["candidate_pair_index"]
        edge_pairs = node_pairs[senders]
        globals_ = nodes.new_zeros((pairs["candidate_ptr"].numel() - 1, 1))
        nodes, edges, globals_ = self.encoder(nodes, edges, globals_)
        initial_nodes, initial_edges, initial_globals = nodes, edges, globals_
        edge_weights = self.edge_attention(
            nodes, edges, globals_, senders, receivers, node_pairs, edge_pairs
        )
        for _ in range(self.message_steps):
            core_nodes = torch.cat((initial_nodes, nodes), dim=1)
            core_edges = torch.cat((initial_edges, edges), dim=1) * edge_weights
            core_globals = torch.cat((initial_globals, globals_), dim=1)
            nodes, edges, globals_ = self.core(
                core_nodes, core_edges, core_globals, senders, receivers, node_pairs, edge_pairs
            )
        decoded_nodes, _, _ = self.decoder(nodes, edges, globals_)
        scores = F.softplus(self.node_output(decoded_nodes)).squeeze(-1)
        return {
            "final": self.probabilities(
                scores, features[pairs["row_query_node"]], pairs, reference_semantics
            ),
            "edge_attention": edge_weights.squeeze(-1),
        }
