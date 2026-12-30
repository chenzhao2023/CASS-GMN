"""Edge attention and message passing on association graphs."""

import torch
import torch.nn.functional as F
from torch import nn


def _init_matching_linear(module):
    """Initialize the matching layers with a truncated normal distribution."""
    if isinstance(module, nn.Linear):
        std = 1.0 / module.in_features**0.5
        nn.init.trunc_normal_(module.weight, std=std, a=-2 * std, b=2 * std)
        nn.init.zeros_(module.bias)


def segment_sum(values, indices, count):
    """Sum rows by node or graph index."""
    result = values.new_zeros((count, values.shape[-1]))
    result.index_add_(0, indices, values)
    return result


class MLPWithLayerNorm(nn.Module):
    """A feedforward block with output normalization."""

    def __init__(self, input_dim, hidden_dim, layers):
        super().__init__()
        modules = []
        for _ in range(layers):
            modules.extend([nn.Linear(input_dim, hidden_dim), nn.ReLU()])
            input_dim = hidden_dim
        self.net = nn.Sequential(*modules)
        self.norm = nn.LayerNorm(hidden_dim, eps=1e-5)

    def forward(self, values):
        return self.norm(self.net(values))


class GraphEmbedding(nn.Module):
    """Embed node, edge and graph features independently."""

    def __init__(self, node_dim, edge_dim, global_dim, hidden_dim, layers):
        super().__init__()
        self.node_model = MLPWithLayerNorm(node_dim, hidden_dim, layers)
        self.edge_model = MLPWithLayerNorm(edge_dim, hidden_dim, layers)
        self.global_model = MLPWithLayerNorm(global_dim, hidden_dim, layers)

    def forward(self, nodes, edges, globals_):
        return self.node_model(nodes), self.edge_model(edges), self.global_model(globals_)


class GraphNetwork(nn.Module):
    """Update edges, aggregate incoming messages and pool by graph pair."""

    def __init__(self, hidden_dim, layers, concat_factor):
        super().__init__()
        dim = hidden_dim * concat_factor
        self.edge_metric1 = nn.Parameter(torch.randn(dim, dim))
        self.edge_metric2 = nn.Parameter(torch.randn(dim, dim))
        self.edge_model = MLPWithLayerNorm(dim * 3, hidden_dim, layers)
        self.node_model = MLPWithLayerNorm(hidden_dim + dim * 2, hidden_dim, layers)
        self.global_model = MLPWithLayerNorm(hidden_dim * 2 + dim, hidden_dim, layers)

    def forward(self, nodes, edges, globals_, senders, receivers, node_pairs, edge_pairs):
        sender_features = nodes[senders]
        receiver_features = nodes[receivers]
        correlation = (sender_features @ self.edge_metric1) * (
            receiver_features @ self.edge_metric2
        )
        edge_inputs = torch.cat([edges, correlation, globals_[edge_pairs]], dim=1)
        updated_edges = F.relu(self.edge_model(edge_inputs))

        received_edges = segment_sum(updated_edges, receivers, nodes.shape[0])
        node_inputs = torch.cat([received_edges, nodes, globals_[node_pairs]], dim=1)
        updated_nodes = F.relu(self.node_model(node_inputs))

        edge_sum = segment_sum(updated_edges, edge_pairs, globals_.shape[0])
        node_sum = segment_sum(updated_nodes, node_pairs, globals_.shape[0])
        global_inputs = torch.cat([edge_sum, node_sum, globals_], dim=1)
        updated_globals = F.relu(self.global_model(global_inputs))
        return updated_nodes, updated_edges, updated_globals


class EdgeAttention(nn.Module):
    """Predict a weight for each association edge."""

    def __init__(self, hidden_dim, layers, message_steps):
        super().__init__()
        self.message_steps = message_steps
        self.encoder = GraphEmbedding(hidden_dim, hidden_dim, hidden_dim, hidden_dim, layers)
        self.core = GraphNetwork(hidden_dim, layers, concat_factor=1)
        self.decoder = GraphEmbedding(hidden_dim, hidden_dim, hidden_dim, hidden_dim, layers)
        self.edge_output = nn.Linear(hidden_dim, 1)
        self.node_output = nn.Linear(hidden_dim, 1)
        self.apply(_init_matching_linear)

    def forward(self, nodes, edges, globals_, senders, receivers, node_pairs, edge_pairs):
        nodes, edges, globals_ = self.encoder(nodes, edges, globals_)
        for _ in range(self.message_steps):
            nodes, edges, globals_ = self.core(
                nodes,
                edges,
                globals_,
                senders,
                receivers,
                node_pairs,
                edge_pairs,
            )
        nodes, edges, globals_ = self.decoder(nodes, edges, globals_)
        edge_scores = F.relu(self.edge_output(edges))
        return torch.exp(-edge_scores)
