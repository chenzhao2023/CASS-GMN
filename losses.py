"""Supervised set likelihood and cross-reference consistency."""

import math

import torch

from core.probabilities import coordinate_pair_probabilities, coverage_projection


def _weight(name, value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return value


def supervised_loss(output, batch):
    """Average node losses within each labeled pair, then average over pairs."""
    pairs = batch["pairs"]
    targets = batch["supervision"]["node_labels"]
    coverage = batch["reference_semantics"]["coverage_mask"]
    class_count = coverage.shape[1]
    losses = []
    for pair in batch["supervision"]["ll_pair_index"].tolist():
        start, stop = pairs["row_ptr"][pair : pair + 2].tolist()
        labels = targets[pairs["row_query_node"][start:stop]]
        if not bool(((labels >= 0) & (labels < class_count)).all()):
            raise ValueError("Each labeled query node needs a valid class index.")
        columns = torch.where(coverage[pair, labels], labels, class_count)
        losses.append(
            -output["final"]["partial_log_prob"][start:stop].gather(1, columns[:, None]).mean()
        )
    return torch.stack(losses).mean() if losses else output["final"]["partial_prob"].sum() * 0.0


def coordination_loss(
    partial_prob, pairs, reference_semantics, *, tolerance=1e-10, max_iterations=1000
):
    """Compute KL divergence for queries with at least two distinct references.

    The coordinated distribution is held fixed. Gradients flow through
    the original predictions of each reference.
    """
    indices = torch.nonzero(pairs["coordination_valid_mask"]).flatten().tolist()
    losses = []
    for unit in indices:
        result = coordinate_pair_probabilities(
            partial_prob,
            pairs,
            reference_semantics,
            pairs["coordination_pair_index"][unit],
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
        if not result["coordination_enabled"]:
            raise ValueError(
                "The coordination mask disagrees with the number of distinct references."
            )
        selected = result["reference_pair_index"]
        rows = []
        for pair in selected.tolist():
            start, stop = pairs["row_ptr"][pair : pair + 2].tolist()
            rows.append(partial_prob[start:stop])
        z = torch.stack(rows)
        # Use float64 where available to reduce cancellation near zero KL.
        z = z.to(torch.float32 if z.device.type == "mps" else torch.float64)
        z = z / z.sum(dim=-1, keepdim=True)
        projected = coverage_projection(
            result["class_prob"], reference_semantics["coverage_mask"][selected]
        )
        tiny = torch.finfo(z.dtype).tiny
        kl = (z * (z.clamp_min(tiny).log() - projected.clamp_min(tiny).log())).sum(dim=-1)
        losses.append(kl.mean(dim=0).mean())
    return torch.stack(losses).mean() if losses else partial_prob.sum() * 0.0


def compute_loss(
    output, batch, *, lambda_u, coordination_tolerance=1e-10, coordination_max_iterations=1000
):
    loss = supervised_loss(output, batch)
    if _weight("lambda_u", lambda_u) > 0:
        loss = loss + lambda_u * coordination_loss(
            output["final"]["partial_prob"],
            batch["pairs"],
            batch["reference_semantics"],
            tolerance=coordination_tolerance,
            max_iterations=coordination_max_iterations,
        )
    return loss
