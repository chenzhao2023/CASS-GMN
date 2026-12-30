"""Build candidate matches from vessel connectivity alone."""

from collections import OrderedDict

import numpy as np


def case_topology(graph):
    """Map node IDs to a stable row order and store each undirected edge once."""
    node_ids = np.asarray(sorted(graph.nodes), dtype=np.int64)
    rows = {int(node): index for index, node in enumerate(node_ids)}
    edges = sorted({(min(rows[a], rows[b]), max(rows[a], rows[b])) for a, b in graph.edges})
    return {
        "node_ids": node_ids,
        "vessel_edges": np.asarray(edges, dtype=np.int64).reshape(-1, 2).T,
    }


def build_association_graph(topology_a, topology_b):
    """Pair all segments and connect candidates whose endpoints are adjacent in both graphs."""
    n_a = len(topology_a["node_ids"])
    n_b = len(topology_b["node_ids"])
    candidate_a_node = np.repeat(np.arange(n_a, dtype=np.int64), n_b)
    candidate_b_node = np.tile(np.arange(n_b, dtype=np.int64), n_a)
    edges = []
    for a0, a1 in topology_a["vessel_edges"].T:
        for b0, b1 in topology_b["vessel_edges"].T:
            edges.append((int(a0) * n_b + int(b0), int(a1) * n_b + int(b1)))
            edges.append((int(a0) * n_b + int(b1), int(a1) * n_b + int(b0)))
    return {
        "candidate_a_node": candidate_a_node,
        "candidate_b_node": candidate_b_node,
        "association_edges": np.asarray(edges, dtype=np.int64).reshape(-1, 2).T,
    }


class AssociationStore:
    """Cache case topology and recently used graph pairs."""

    def __init__(self, cases, capacity=2048):
        if (
            isinstance(capacity, bool)
            or not isinstance(capacity, (int, np.integer))
            or capacity < 1
        ):
            raise ValueError("Pair cache capacity must be a positive integer.")
        self.capacity = int(capacity)
        self.case_topologies = {case_id: case_topology(cases[case_id]) for case_id in sorted(cases)}
        self._pairs = OrderedDict()

    def __len__(self):
        return len(self._pairs)

    def get_pair(self, query_id, reference_id):
        """Restore query and reference order and return edges in both directions."""
        if query_id == reference_id:
            raise ValueError("Query and reference must be different cases.")
        case_a, case_b = sorted((query_id, reference_id))
        key = (case_a, case_b)
        if key in self._pairs:
            self._pairs.move_to_end(key)
        else:
            self._pairs[key] = build_association_graph(
                self.case_topologies[case_a], self.case_topologies[case_b]
            )
            if len(self._pairs) > self.capacity:
                self._pairs.popitem(last=False)
        cached = self._pairs[key]
        forward = query_id == case_a
        edges = cached["association_edges"]
        return {
            "candidate_query_node": cached["candidate_a_node" if forward else "candidate_b_node"],
            "candidate_reference_node": cached[
                "candidate_b_node" if forward else "candidate_a_node"
            ],
            "association_edge_index": np.concatenate((edges, edges[::-1]), axis=1),
        }
