"""Construct labeled and unlabeled graph pairs for training and evaluation."""

from itertools import combinations

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler

from datasets.association_graph import AssociationStore
from datasets.protocol import patient_id, prepare_inputs


class CoronaryPairDataset(Dataset):
    """Keep labels separate from the features passed to the matcher."""

    def __init__(
        self,
        cases,
        case_labels,
        pairs,
        data_info,
        geo_mean,
        geo_std,
        *,
        dtype=torch.float32,
        cache_size=2048,
    ):
        self.cases = cases
        self.case_labels = case_labels
        self.pairs = tuple(pairs)  # (query_case_id, reference_case_id, LL/LU/EVAL)
        self.feature_names = data_info["feature_names"]
        self.num_classes = data_info["num_classes"]
        self.geo_mean = geo_mean
        self.geo_std = geo_std
        self.dtype = dtype
        self.association_cache = AssociationStore(cases, cache_size)
        self.ll_indices = [i for i, pair in enumerate(pairs) if pair[2] == "LL"]
        self.lu_indices = [i for i, pair in enumerate(pairs) if pair[2] == "LU"]
        self.lu_indices_by_query = {}
        for index in self.lu_indices:
            self.lu_indices_by_query.setdefault(pairs[index][0], []).append(index)
        self._case_cache = {}
        self._reference_cache = {}

    def __len__(self):
        return len(self.pairs)

    def read_case(self, case_id):
        """Cache input features by case ID."""
        if case_id in self._case_cache:
            return self._case_cache[case_id]
        graph = self.cases[case_id]
        topology = self.association_cache.case_topologies[case_id]
        node_ids = topology["node_ids"]
        result = {
            "case_id": case_id,
            "node_ids": torch.as_tensor(node_ids, dtype=torch.long),
            "segment_length": torch.tensor(
                [graph.nodes[node]["segment_length"] for node in node_ids], dtype=self.dtype
            ),
        }
        for name in ("cl", "cnn"):
            result[name] = (
                [torch.as_tensor(graph.nodes[node][name], dtype=self.dtype) for node in node_ids]
                if name in self.feature_names
                else None
            )
        result["geo"] = None
        if "geo" in self.feature_names:
            values = np.asarray([graph.nodes[node]["geo"] for node in node_ids], dtype=np.float64)
            valid = np.asarray([graph.nodes[node]["geo_valid"] for node in node_ids], dtype=bool)
            valid = valid & np.isfinite(values)
            normalized = (np.where(valid, values, self.geo_mean) - self.geo_mean) / self.geo_std
            result["geo"] = torch.as_tensor(normalized, dtype=self.dtype)
        self._case_cache[case_id] = result
        return result

    def reference_semantics(self, case_id):
        """Compute each segment's share of its class's total centerline length."""
        if case_id not in self._reference_cache:
            labels = torch.as_tensor(self.case_labels[case_id], dtype=torch.long)
            lengths = self.read_case(case_id)["segment_length"]
            class_length = lengths.new_zeros(self.num_classes).scatter_add_(0, labels, lengths)
            self._reference_cache[case_id] = {
                "labels": labels,
                "node_share": lengths / class_length[labels],
                "coverage_mask": class_length > 0,
            }
        return self._reference_cache[case_id]

    def __getitem__(self, index):
        reverse = False
        coordination_unit = -1
        if isinstance(index, tuple):
            if len(index) == 3:
                index, reverse, coordination_unit = index
            else:
                index, reverse = index
        query_id, reference_id, pair_type = self.pairs[index]
        if reverse:
            if pair_type != "LL":
                raise ValueError("Only pairs of labeled cases can swap roles.")
            query_id, reference_id = reference_id, query_id
        reference = self.reference_semantics(reference_id)
        return {
            "query": self.read_case(query_id),
            "reference": self.read_case(reference_id),
            "query_labels": self.case_labels.get(query_id),
            "reference_labels": reference["labels"],
            "pair_type": pair_type,
            "coordination_unit": coordination_unit,
            "coverage_mask": reference["coverage_mask"],
            "reference_node_share": reference["node_share"],
            **self.association_cache.get_pair(query_id, reference_id),
        }


class PairBatchSampler(Sampler):
    """Balance labeled pairs (LL) with unlabeled queries paired to labeled references (LU).

    Each unlabeled query occupies K slots. Repeated references fill spare
    slots but count only once when computing the consistency loss.
    """

    def __init__(
        self,
        dataset,
        batch_size,
        steps,
        *,
        seed=42,
        ssl_seed=43,
        num_references=2,
        use_unlabeled=True,
    ):
        if batch_size < 1 or steps < 1:
            raise ValueError("batch_size and steps must be positive.")
        if not dataset.ll_indices:
            raise ValueError("Training needs two labeled patients with a common view.")
        self.ll_indices = np.asarray(dataset.ll_indices)
        self.references_by_query = dataset.lu_indices_by_query
        self.use_unlabeled = bool(use_unlabeled and self.references_by_query)
        if (
            isinstance(num_references, bool)
            or not isinstance(num_references, int)
            or num_references < 1
        ):
            raise ValueError("num_references must be a positive integer.")
        if self.use_unlabeled:
            if batch_size % (2 * num_references):
                raise ValueError(
                    "For balanced batches, batch_size must be a multiple of 2 * num_references."
                )
            missing = [query for query, refs in self.references_by_query.items() if not refs]
            if missing:
                raise ValueError(
                    f"No same-view labeled reference from another patient for queries {missing}"
                )
        self.batch_size = int(batch_size)
        self.steps = int(steps)
        self.seed = int(seed)
        self.ssl_seed = int(ssl_seed)
        self.num_references = num_references
        self.epoch = 0

    def __len__(self):
        return self.steps

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        ll_seed, order_seed = np.random.SeedSequence([self.seed, self.epoch]).spawn(2)
        ll_rng, order_rng = np.random.default_rng(ll_seed), np.random.default_rng(order_seed)
        u_seed, reference_seed = np.random.SeedSequence([self.ssl_seed, self.epoch]).spawn(2)
        u_rng, reference_rng = np.random.default_rng(u_seed), np.random.default_rng(reference_seed)
        ll_count = self.batch_size // 2 if self.use_unlabeled else self.batch_size
        ll_draw = 0
        query_order, query_cursor = [], 0
        reference_orders, reference_cursors = {}, {}
        for _ in range(self.steps):
            batch = []
            for index in ll_rng.choice(self.ll_indices, size=ll_count, replace=True):
                batch.append((int(index), bool(ll_draw % 2), -1))
                ll_draw += 1
            if self.use_unlabeled:
                units = (self.batch_size - ll_count) // self.num_references
                for unit in range(units):
                    if query_cursor == len(query_order):
                        query_order = u_rng.permutation(sorted(self.references_by_query)).tolist()
                        query_cursor = 0
                    query = query_order[query_cursor]
                    query_cursor += 1
                    selected = []
                    available = min(self.num_references, len(self.references_by_query[query]))
                    while len(selected) < available:
                        cursor = reference_cursors.get(query, 0)
                        order = reference_orders.get(query, [])
                        if cursor == len(order):
                            order = reference_rng.permutation(
                                self.references_by_query[query]
                            ).tolist()
                            cursor = 0
                            reference_orders[query] = order
                        index = int(order[cursor])
                        reference_cursors[query] = cursor + 1
                        if index not in selected:
                            selected.append(index)
                    # Fill slots without increasing the number of distinct references.
                    slots = [selected[i % available] for i in range(self.num_references)]
                    batch.extend((index, False, unit) for index in slots)
            order_rng.shuffle(batch)
            yield batch


def _collate_graphs(graphs):
    node_ptr = [0]
    for graph in graphs:
        node_ptr.append(node_ptr[-1] + len(graph["node_ids"]))
    result = {
        "case_ids": tuple(graph["case_id"] for graph in graphs),
        "node_ids": torch.cat([graph["node_ids"] for graph in graphs]),
        "case_node_ptr": torch.tensor(node_ptr, dtype=torch.long),
    }
    for name in ("cl", "cnn"):
        sequences = [sequence for graph in graphs for sequence in (graph[name] or [])]
        result[name] = pad_sequence(sequences, batch_first=True) if sequences else None
        result[name + "_lengths"] = (
            torch.tensor([len(seq) for seq in sequences], dtype=torch.long) if sequences else None
        )
    result["geo"] = (
        torch.cat([graph["geo"] for graph in graphs]) if graphs[0]["geo"] is not None else None
    )
    return result


def collate_pairs(samples):
    """Encode shared cases once per batch and index them from each pair."""
    graph_rows = {}
    graphs, labels = [], []
    for sample in samples:
        for side in ("query", "reference"):
            graph = sample[side]
            case_id = graph["case_id"]
            if case_id not in graph_rows:
                graph_rows[case_id] = len(graphs)
                graphs.append(graph)
                truth = sample[side + "_labels"]
                labels.append(
                    torch.full((len(graph["node_ids"]),), -1, dtype=torch.long)
                    if truth is None
                    else torch.as_tensor(truth, dtype=torch.long)
                )
    graph_batch = _collate_graphs(graphs)
    case_node_ptr = graph_batch["case_node_ptr"].tolist()
    query_graphs, reference_graphs = [], []
    candidate_query, candidate_reference, candidate_rows = [], [], []
    candidate_pairs, association_edges, row_query_nodes = [], [], []
    candidate_classes, candidate_shares = [], []
    candidate_ptr, row_ptr = [0], [0]
    for pair_index, sample in enumerate(samples):
        query = graph_rows[sample["query"]["case_id"]]
        reference = graph_rows[sample["reference"]["case_id"]]
        query_graphs.append(query)
        reference_graphs.append(reference)
        local_query = torch.as_tensor(sample["candidate_query_node"], dtype=torch.long)
        local_reference = torch.as_tensor(sample["candidate_reference_node"], dtype=torch.long)
        n_query = len(sample["query"]["node_ids"])
        n_candidates = len(local_query)
        candidate_query.append(local_query + case_node_ptr[query])
        candidate_reference.append(local_reference + case_node_ptr[reference])
        candidate_classes.append(
            torch.as_tensor(sample["reference_labels"], dtype=torch.long)[local_reference]
        )
        candidate_shares.append(sample["reference_node_share"][local_reference])
        candidate_rows.append(local_query + row_ptr[-1])
        row_query_nodes.append(torch.arange(n_query, dtype=torch.long) + case_node_ptr[query])
        candidate_pairs.append(torch.full((n_candidates,), pair_index, dtype=torch.long))
        association_edges.append(
            torch.as_tensor(sample["association_edge_index"], dtype=torch.long) + candidate_ptr[-1]
        )
        candidate_ptr.append(candidate_ptr[-1] + n_candidates)
        row_ptr.append(row_ptr[-1] + n_query)
    pair_types = tuple(sample["pair_type"] for sample in samples)
    unit_ids = sorted(
        {sample["coordination_unit"] for sample in samples if sample["coordination_unit"] >= 0}
    )
    unit_pairs, valid_units = [], []
    for unit_id in unit_ids:
        indices = [i for i, sample in enumerate(samples) if sample["coordination_unit"] == unit_id]
        group = [samples[i] for i in indices]
        queries = {sample["query"]["case_id"] for sample in group}
        if len(queries) != 1 or any(sample["pair_type"] != "LU" for sample in group):
            raise ValueError("Each group needs one unlabeled query and labeled references.")
        unit_pairs.append(indices)
        valid_units.append(len({sample["reference"]["case_id"] for sample in group}) >= 2)
    if len({len(indices) for indices in unit_pairs}) > 1:
        raise ValueError("Reference counts must match across groups in a batch.")
    coverage = torch.stack([sample["coverage_mask"] for sample in samples])
    return {
        "graphs": graph_batch,
        "pairs": {
            "query_graph_index": torch.tensor(query_graphs, dtype=torch.long),
            "reference_graph_index": torch.tensor(reference_graphs, dtype=torch.long),
            "candidate_query_node": torch.cat(candidate_query),
            "candidate_reference_node": torch.cat(candidate_reference),
            "candidate_pair_index": torch.cat(candidate_pairs),
            "candidate_ptr": torch.tensor(candidate_ptr, dtype=torch.long),
            "association_edge_index": torch.cat(association_edges, dim=1),
            "candidate_row": torch.cat(candidate_rows),
            "row_query_node": torch.cat(row_query_nodes),
            "row_ptr": torch.tensor(row_ptr, dtype=torch.long),
            "coordination_pair_index": (
                torch.tensor(unit_pairs, dtype=torch.long)
                if unit_pairs
                else torch.empty((0, 0), dtype=torch.long)
            ),
            "coordination_valid_mask": torch.tensor(valid_units, dtype=torch.bool),
        },
        "reference_semantics": {
            "coverage_mask": coverage,
            "candidate_class": torch.cat(candidate_classes),
            "candidate_node_share": torch.cat(candidate_shares),
        },
        "supervision": {
            "node_labels": torch.cat(labels),
            "ll_pair_index": torch.tensor(
                [i for i, kind in enumerate(pair_types) if kind == "LL"], dtype=torch.long
            ),
        },
    }


def prepare_datasets(cfg):
    """Pair different patients with the same imaging view."""
    prepared = prepare_inputs(cfg)
    cases, labels = prepared["cases"], prepared["labels"]
    train_ids, unlabeled_ids = prepared["train_ids"], prepared["unlabeled_ids"]
    templates = prepared["template_ids"]

    def compatible(query, reference):
        return cases[query].graph["view_category"] == cases[reference].graph[
            "view_category"
        ] and patient_id(query, cases[query]) != patient_id(reference, cases[reference])

    ll_pairs = [(a, b, "LL") for a, b in combinations(train_ids, 2) if compatible(a, b)]
    lu_pairs = [(u, l, "LU") for u in unlabeled_ids for l in train_ids if compatible(u, l)]
    uncovered_u = set(unlabeled_ids) - {u for u, _, _ in lu_pairs}
    if uncovered_u:
        raise ValueError(
            f"No same-view labeled reference from another patient for queries {sorted(uncovered_u)}"
        )

    def build(ids, pairs):
        return CoronaryPairDataset(
            {case: cases[case] for case in ids},
            {case: labels[case] for case in ids if case in labels},
            pairs,
            prepared["info"],
            prepared["geo_mean"],
            prepared["geo_std"],
            dtype=getattr(torch, cfg.dtype),
            cache_size=cfg.data_pair_cache_size,
        )

    datasets = {"train": build(train_ids + unlabeled_ids, ll_pairs + lu_pairs)}
    for subset in ("val", "test"):
        query_ids = prepared[subset + "_ids"]
        pairs = [
            (query, template, "EVAL")
            for query in query_ids
            for template in templates
            if compatible(query, template)
        ]
        uncovered = set(query_ids) - {query for query, _, _ in pairs}
        if uncovered:
            raise ValueError(
                f"No eligible labeled templates for {subset} cases {sorted(uncovered)}"
            )
        datasets[subset] = build(sorted(set(query_ids) | set(templates)), pairs)
    datasets["info"] = prepared["info"]
    return datasets


def move_batch_to_device(value, device, dtype):
    """Keep sequence lengths on the CPU for packed LSTM inputs."""
    if torch.is_tensor(value):
        return value.to(
            device=device,
            dtype=dtype if value.is_floating_point() else value.dtype,
            non_blocking=True,
        )
    if isinstance(value, dict):
        return {
            key: item
            if key in ("cl_lengths", "cnn_lengths")
            else move_batch_to_device(item, device, dtype)
            for key, item in value.items()
        }
    if isinstance(value, (tuple, list)):
        return type(value)(move_batch_to_device(item, device, dtype) for item in value)
    return value


def prepare_dataloaders(cfg):
    """Use one training stream across warmup and joint training."""
    datasets = prepare_datasets(cfg)
    common = {
        "num_workers": cfg.num_workers,
        "pin_memory": cfg.pin_memory,
        "collate_fn": collate_pairs,
    }
    sampler = PairBatchSampler(
        datasets["train"],
        cfg.train_batch_size,
        cfg.train_steps,
        seed=cfg.data_pair_seed,
        ssl_seed=cfg.ssl_data_seed,
        num_references=cfg.ssl_num_references,
        use_unlabeled=True,
    )
    loaders = {"train": DataLoader(datasets["train"], batch_sampler=sampler, **common)}
    for name in ("val", "test"):
        loaders[name] = DataLoader(
            datasets[name], batch_size=cfg.train_val_batch_size, shuffle=False, **common
        )
    loaders["info"] = datasets["info"]
    return loaders
