"""Evaluate each query segment once after combining all available references."""

import torch

from core.probabilities import coordinate_probabilities
from datasets.pairs import move_batch_to_device
from losses import supervised_loss
from metrics import compute_metrics


def _collect_pairs(model, loader):
    """Group predictions by case ID across batches."""
    parameter = next(model.parameters())
    cases, seen = {}, set()
    loss_sum = 0.0
    for batch in loader:
        device_batch = move_batch_to_device(batch, parameter.device, parameter.dtype)
        output = model(
            device_batch["graphs"], device_batch["pairs"], device_batch["reference_semantics"]
        )
        partial = output["final"]["partial_prob"].cpu()
        graphs, pairs = batch["graphs"], batch["pairs"]
        coverage = batch["reference_semantics"]["coverage_mask"].cpu()
        new_pairs = []
        for pair, query in enumerate(pairs["query_graph_index"].tolist()):
            reference = int(pairs["reference_graph_index"][pair])
            case_id = graphs["case_ids"][query]
            reference_id = graphs["case_ids"][reference]
            key = (case_id, reference_id)
            if key in seen:
                continue  # Count repeated references only once.
            start, stop = pairs["row_ptr"][pair : pair + 2].tolist()
            row_nodes = pairs["row_query_node"][start:stop]
            node_ids = graphs["node_ids"][row_nodes].cpu()
            order = node_ids.argsort()
            node_ids = node_ids[order]
            labels = batch["supervision"]["node_labels"][row_nodes].cpu()[order]
            graph_start, graph_stop = graphs["case_node_ptr"][query : query + 2].tolist()
            expected_nodes = graphs["node_ids"][graph_start:graph_stop].cpu().sort().values
            if (
                not torch.equal(node_ids, expected_nodes)
                or node_ids.unique().numel() != node_ids.numel()
            ):
                raise ValueError(
                    "Each reference must supply exactly one prediction per query node."
                )
            z = partial[start:stop][order]
            if case_id not in cases:
                cases[case_id] = {"node_ids": node_ids, "labels": labels, "references": {}}
            case = cases[case_id]
            if not torch.equal(case["node_ids"], node_ids) or not torch.equal(
                case["labels"], labels
            ):
                raise ValueError(f"Query nodes or labels differ between references for {case_id}.")
            # Clone slices to release the rest of the batch.
            case["references"][reference_id] = (z.clone(), coverage[pair].clone())
            seen.add(key)
            new_pairs.append(pair)
        if new_pairs:
            supervision = dict(device_batch["supervision"])
            supervision["ll_pair_index"] = torch.tensor(new_pairs, device=parameter.device)
            evaluation_batch = dict(device_batch, supervision=supervision)
            loss_sum += float(supervised_loss(output, evaluation_batch)) * len(new_pairs)

    expected = {(query, reference) for query, reference, _ in loader.dataset.pairs}
    if not seen or seen != expected:
        raise ValueError(
            "Evaluation requires every query-reference pair. Check the sampler and drop_last."
        )
    return cases, loss_sum / len(seen)


@torch.no_grad()
def evaluate(model, loader, data_info):
    """Compute segment metrics and convergence statistics over the full split."""
    was_training = model.training
    model.eval()
    try:
        names = list(data_info["class_names"])
        cases, loss = _collect_pairs(model, loader)
        truth, predicted = [], []
        ambiguous = nonconverged = 0
        for case_id in sorted(cases):
            case = cases[case_id]
            reference_ids = sorted(case["references"])
            references = [case["references"][reference] for reference in reference_ids]
            partial = torch.stack([value[0] for value in references])
            coverage = torch.stack([value[1] for value in references])
            result = coordinate_probabilities(
                partial,
                coverage,
                tolerance=model.coordination_tolerance,
                max_iterations=model.coordination_max_iterations,
            )
            labels = result["class_prob"].argmax(dim=1)
            truth.extend(case["labels"].tolist())
            predicted.extend(labels.tolist())
            ambiguous += int((~result["class_identifiable"][labels]).sum())
            nonconverged += int((~result["converged"]).sum())
        metrics = compute_metrics(truth, predicted, names)
        metrics.update(
            loss=loss,
            num_cases=len(cases),
            unidentifiable_prediction_count=ambiguous,
            solver_nonconverged_count=nonconverged,
        )
        return metrics
    finally:
        model.train(was_training)
