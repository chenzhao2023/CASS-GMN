"""Aggregate candidate scores and reconcile predictions across reference graphs."""

import torch
from torch import nn


def segment_logsumexp(values, indices, count):
    """Compute log-sum-exp per group, returning negative infinity for empty groups."""
    maximum = values.new_full((count,), -torch.inf)
    maximum.scatter_reduce_(0, indices, values, reduce="amax", include_self=True)
    total = values.new_zeros(count)
    total.index_add_(0, indices, torch.exp(values - maximum[indices]))
    # Avoid log(0) gradients for empty groups while keeping their output at -inf.
    return maximum + total.clamp_min(torch.finfo(values.dtype).tiny).log()


class MatchingProbabilities(nn.Module):
    """Pool matches by class and reserve one bin for classes absent from a reference."""

    def __init__(self, feature_dim, num_classes, hidden_dim):
        super().__init__()
        self.num_classes = num_classes
        self.outside_head = nn.Sequential(
            nn.Linear(feature_dim + 2 * num_classes, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, pair_scores, query_features, pairs, reference_semantics):
        dtype = torch.float64 if pair_scores.dtype == torch.float64 else torch.float32
        scores = pair_scores.to(dtype=dtype)
        shares = reference_semantics["candidate_node_share"].detach().to(dtype=dtype)
        if not bool((torch.isfinite(shares) & (shares > 0)).all()):
            raise ValueError("Reference length fractions must be finite and positive.")
        classes = reference_semantics["candidate_class"]
        rows = pairs["candidate_row"]
        row_count = pairs["row_query_node"].numel()
        class_count = self.num_classes
        row_pair_index = torch.repeat_interleave(
            torch.arange(pairs["query_graph_index"].numel(), device=rows.device),
            pairs["row_ptr"][1:] - pairs["row_ptr"][:-1],
        )
        coverage = reference_semantics["coverage_mask"][row_pair_index]

        group_index = rows * class_count + classes
        log_support = scores + shares.log()
        grouped_support = segment_logsumexp(log_support, group_index, row_count * class_count)
        grouped_support = grouped_support.reshape(row_count, class_count)
        class_scores = grouped_support.masked_fill(~coverage, 0.0)

        # A missing class contributes to the outside bin, not to negative evidence.
        outside_input = torch.cat(
            (query_features.to(dtype), class_scores, coverage.to(dtype)), dim=1
        )
        outside_scores = self.outside_head(outside_input).squeeze(-1).to(dtype)
        valid_mask = torch.cat((coverage, ~coverage.all(dim=1, keepdim=True)), dim=1)
        logits = torch.cat((class_scores, outside_scores[:, None]), dim=1)
        partial_log_prob = torch.log_softmax(logits.masked_fill(~valid_mask, -torch.inf), dim=1)
        partial_prob = partial_log_prob.exp()

        conditional_match = torch.exp(log_support - grouped_support.reshape(-1)[group_index])
        node_match = partial_prob[rows, classes] * conditional_match
        return {
            "pair_scores": scores,
            "class_scores": class_scores,
            "outside_scores": outside_scores,
            "partial_prob": partial_prob,
            "partial_log_prob": partial_log_prob,
            "node_match": node_match,
            "class_conditional_match": conditional_match,
            "valid_mask": valid_mask,
            "row_pair_index": row_pair_index,
        }


def coverage_projection(class_prob, coverage_mask):
    """Sum the mass of uncovered classes into each reference's outside bin."""
    coverage = coverage_mask[:, None, :]
    probability = class_prob[None, :, :]
    covered = probability * coverage
    outside = (probability * ~coverage).sum(dim=-1, keepdim=True)
    return torch.cat((covered, outside), dim=-1)


@torch.no_grad()
def coordinate_probabilities(partial_prob, coverage_mask, *, tolerance=1e-10, max_iterations=1000):
    """Recover one distribution per segment from K partial distributions.

    The inner solver redistributes outside mass in float64 without gradients.
    Training recomputes the KL divergence from the differentiable predictions.
    """
    if partial_prob.ndim != 3 or coverage_mask.ndim != 2:
        raise ValueError(
            "Expected partial_prob of shape [K, N, C+1] and coverage_mask of shape [K, C]."
        )
    references, nodes, columns = partial_prob.shape
    classes = columns - 1
    if references < 1 or nodes < 1 or classes < 1 or coverage_mask.shape != (references, classes):
        raise ValueError(
            "Expected nonempty reference, node and class dimensions and matching coverage."
        )
    if (
        not isinstance(max_iterations, int)
        or isinstance(max_iterations, bool)
        or max_iterations < 1
        or not 0 < tolerance < 1
    ):
        raise ValueError(
            "max_iterations must be a positive integer and tolerance must be in (0, 1)."
        )
    if coverage_mask.dtype != torch.bool:
        raise ValueError("coverage_mask must be a boolean tensor.")
    output_device = partial_prob.device
    # Use CPU float64 for the inner solver on MPS.
    work_device = torch.device("cpu") if output_device.type == "mps" else output_device
    z = partial_prob.detach().to(device=work_device, dtype=torch.float64)
    coverage = coverage_mask.to(device=work_device)
    valid = torch.cat((coverage, ~coverage.all(dim=1, keepdim=True)), dim=1)
    if not bool((torch.isfinite(z) & (z >= 0)).all()):
        raise ValueError("Partial probabilities must be finite and nonnegative.")
    if bool(z.masked_select(~valid[:, None, :]).ne(0).any()):
        raise ValueError("Uncovered classes and disabled outside bins must carry zero probability.")
    totals = z.sum(dim=-1, keepdim=True)
    if not torch.allclose(totals, torch.ones_like(totals), atol=1e-6, rtol=1e-6):
        raise ValueError("Each partial distribution must sum to one.")
    z = z / totals
    covered = coverage[:, None, :]
    uncovered = ~covered
    known_mass = (z[:, :, :classes] * covered).sum(dim=0)
    outside_mass = z[:, :, -1:]
    tiny = torch.finfo(torch.float64).tiny

    def update(q):
        remaining = (q[None] * uncovered).sum(dim=-1, keepdim=True)
        allocated = outside_mass * (q[None] / remaining.clamp_min(tiny)) * uncovered
        next_q = (known_mass + allocated.sum(dim=0)) / references
        return next_q / next_q.sum(dim=-1, keepdim=True)

    def optimality_gap(q):
        remaining = (q[None] * uncovered).sum(dim=-1, keepdim=True)
        gradient = (
            known_mass / q.clamp_min(tiny)
            + ((outside_mass / remaining.clamp_min(tiny)) * uncovered).sum(dim=0)
        ) / references
        # The simplex optimality gap bounds the remaining objective error.
        return (gradient.amax(dim=-1) - 1.0).clamp_min(0.0)

    q = z.new_full((nodes, classes), 1.0 / classes)
    converged = torch.zeros(nodes, dtype=torch.bool, device=work_device)
    for _ in range(max_iterations):
        q = torch.where(converged[:, None], q, update(q))
        gap = optimality_gap(q)
        converged |= gap <= tolerance
        if bool(converged.all()):
            break

    # Multiple classes absent from all references are indistinguishable.
    seen = coverage.any(dim=0)
    result = {
        "class_prob": q,
        "converged": converged,
        "class_identifiable": seen | ((~seen).sum() <= 1),
    }
    if output_device.type == "mps":
        result = {
            name: value.to(
                device=output_device,
                dtype=torch.float32 if value.is_floating_point() else value.dtype,
            )
            for name, value in result.items()
        }
    return result


@torch.no_grad()
def coordinate_pair_probabilities(
    partial_prob, pairs, reference_semantics, pair_indices, *, tolerance=1e-10, max_iterations=1000
):
    """Select distinct references for a single query before estimating class probabilities."""
    indices = [int(index) for index in pair_indices]
    if not indices:
        raise ValueError("Provide at least one reference.")
    query = int(pairs["query_graph_index"][indices[0]])
    selected, seen_references, target_nodes = [], set(), None
    node_predictions = []
    for index in indices:
        if int(pairs["query_graph_index"][index]) != query:
            raise ValueError("All references must share one query graph.")
        start, stop = pairs["row_ptr"][index : index + 2].tolist()
        row_nodes = pairs["row_query_node"][start:stop]
        if target_nodes is not None and not torch.equal(target_nodes, row_nodes):
            raise ValueError("Query nodes must have the same order across references.")
        target_nodes = row_nodes
        reference = int(pairs["reference_graph_index"][index])
        if reference not in seen_references:
            seen_references.add(reference)
            selected.append(index)
            node_predictions.append(partial_prob[start:stop])
    selected_tensor = torch.tensor(selected, dtype=torch.long, device=partial_prob.device)
    result = coordinate_probabilities(
        torch.stack(node_predictions),
        reference_semantics["coverage_mask"][selected_tensor],
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
    result.update(reference_pair_index=selected_tensor, coordination_enabled=len(selected) >= 2)
    return result
