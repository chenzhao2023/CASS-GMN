import pickle

import networkx as nx
import numpy as np


def patient_id(case_id, graph):
    """Fall back to the case ID when the patient ID is missing."""
    return str(graph.graph.get("patient_id", case_id))


def make_split(cases, cfg):
    """Assign patients to folds before selecting the labeled training subset."""
    groups = {}
    for case_id in sorted(cases):
        groups.setdefault(patient_id(case_id, cases[case_id]), []).append(case_id)
    group_ids = sorted(groups)
    rng = np.random.default_rng(cfg.data_split_seed)
    folds = np.array_split(rng.permutation(group_ids), cfg.data_num_folds)
    test_groups = sorted(folds[cfg.exp_fold_number].tolist())
    remaining = [
        group
        for index, fold in enumerate(folds)
        if index != cfg.exp_fold_number
        for group in fold.tolist()
    ]
    remaining = rng.permutation(remaining).tolist()
    n_val = max(1, round(len(remaining) * cfg.data_val_fraction))
    val_groups = sorted(remaining[:n_val])
    full_train_groups = sorted(remaining[n_val:])
    ratio = float(cfg.data_labeled_ratio)
    if not 0 < ratio <= 1:
        raise ValueError("data_labeled_ratio must be in (0, 1].")
    budget = max(1, round(len(full_train_groups) * ratio))
    order = (
        np.random.default_rng(np.random.SeedSequence([cfg.data_label_seed, cfg.exp_fold_number]))
        .permutation(full_train_groups)
        .tolist()
    )

    # Cover training views before drawing the remaining labeled patients.
    views = {
        group: {cases[case].graph.get("view_category", "ALL") for case in groups[group]}
        for group in full_train_groups
    }
    missing_views = set().union(*views.values())
    coverage_prefix = []
    remaining_order = list(order)
    while missing_views:
        selected = max(remaining_order, key=lambda group: len(views[group] & missing_views))
        coverage_prefix.append(selected)
        remaining_order.remove(selected)
        missing_views.difference_update(views[selected])
    order = coverage_prefix + remaining_order
    if budget < len(coverage_prefix):
        raise ValueError(
            f"Covering all views requires at least {len(coverage_prefix)} labeled patients, got {budget}."
        )
    labeled_groups = sorted(order[:budget])
    unlabeled_groups = sorted(set(full_train_groups) - set(labeled_groups))

    def expand(selected_groups):
        return sorted(case for group in selected_groups for case in groups[group])

    return expand(labeled_groups), expand(unlabeled_groups), expand(val_groups), expand(test_groups)


def fit_geo(cases, train_ids):
    """Estimate geometric feature statistics from labeled training patients only."""
    values = np.asarray(
        [cases[case].nodes[node]["geo"] for case in train_ids for node in sorted(cases[case])],
        dtype=np.float64,
    )
    valid = np.asarray(
        [
            cases[case].nodes[node]["geo_valid"]
            for case in train_ids
            for node in sorted(cases[case])
        ],
        dtype=bool,
    ) & np.isfinite(values)
    count = valid.sum(0)
    observed = np.maximum(count, 1)
    mean = np.where(valid, values, 0.0).sum(0) / observed
    centered = np.where(valid, values - mean, 0.0)
    std = np.sqrt((centered**2).sum(0) / observed)
    std[std == 0] = 1.0
    return mean, std


def _main_class(raw_label):
    if raw_label in ("R1", "RI"):
        return "RI"
    return raw_label.split("_")[0].rstrip("0123456789")


def _input_graph(case_id, source, feature_names, segment_length_column):
    """Preserve raw centerline lengths for weighting before feature normalization."""
    graph = nx.Graph()
    graph.graph.update(
        patient_id=patient_id(case_id, source),
        view_category=source.graph.get("view_category", "ALL"),
        feature_names={name: list(columns) for name, columns in feature_names.items()},
    )
    for node_id in sorted(source.nodes):
        source_node = source.nodes[node_id]
        attributes = {name: np.array(source_node[name], copy=True) for name in feature_names}
        if "geo" in feature_names:
            attributes["geo_valid"] = np.array(source_node["geo_valid"], dtype=bool, copy=True)
        length = float(source_node["geo"][segment_length_column])
        if (
            not source_node["geo_valid"][segment_length_column]
            or not np.isfinite(length)
            or length <= 0
        ):
            raise ValueError(
                f"Invalid centerline length {length} in case {case_id}, node {node_id}."
            )
        attributes["segment_length"] = length
        graph.add_node(node_id, **attributes)
    graph.add_edges_from((a, b) for a, b in source.edges)
    return graph


def _select_templates(cases, train_ids, labels, cfg):
    """Cover observed view and class combinations before sampling additional templates."""

    def view(case):
        return cases[case].graph.get("view_category", "ALL")

    requested = max(1, round(len(train_ids) * cfg.data_template_fraction))
    candidates = np.random.default_rng(cfg.data_template_seed).permutation(train_ids).tolist()
    required = {(view(case), int(label)) for case in train_ids for label in labels[case]}
    missing = set(required)
    templates = []
    for case in candidates:
        covered = {(view(case), int(label)) for label in labels[case]}
        if covered & missing:
            templates.append(case)
            missing.difference_update(covered)
        if not missing:
            break
    for case in candidates:
        if len(templates) >= requested:
            break
        if case not in templates:
            templates.append(case)
    return sorted(templates)


def prepare_inputs(cfg):
    """Load a trusted feature file and hide labels for the unlabeled subset."""
    with cfg.features.open("rb") as file:
        source_cases = pickle.load(file)["cases"]
    if len({patient_id(k, g) for k, g in source_cases.items()}) < cfg.data_num_folds:
        raise ValueError("Five-fold evaluation needs at least five distinct patients.")
    empty_cases = [case_id for case_id, graph in source_cases.items() if len(graph) == 0]
    if empty_cases:
        raise ValueError(f"Cases without vessel segments: {empty_cases}")
    train_ids, unlabeled_ids, val_ids, test_ids = make_split(source_cases, cfg)
    class_names = cfg.data_class_names
    class_to_index = {name: index for index, name in enumerate(class_names)}
    source_names = source_cases[min(source_cases)].graph["feature_names"]
    try:
        length_column = list(source_names.get("geo", [])).index(cfg.data_segment_length_feature)
    except ValueError as error:
        raise ValueError(
            f"Missing centerline length feature {cfg.data_segment_length_feature}"
        ) from error
    feature_names = {
        name: list(source_names[name]) for name in ("cl", "cnn", "geo") if name in source_names
    }

    # Never read class labels for unlabeled training graphs.
    labels = {}
    for case_id in train_ids + val_ids + test_ids:
        graph = source_cases[case_id]
        labels[case_id] = np.asarray(
            [
                class_to_index[_main_class(graph.nodes[node]["vessel_class"])]
                for node in sorted(graph.nodes)
            ],
            dtype=np.int64,
        )
    mean, std = fit_geo(source_cases, train_ids)
    templates = _select_templates(source_cases, train_ids, labels, cfg)
    cases = {
        case_id: _input_graph(case_id, source_cases[case_id], feature_names, length_column)
        for case_id in sorted(source_cases)
    }
    info = {
        "class_names": class_names,
        "num_classes": len(class_names),
        "feature_names": feature_names,
        "feature_dims": {name: len(columns) for name, columns in feature_names.items()},
    }
    return {
        "cases": cases,
        "labels": labels,
        "train_ids": train_ids,
        "unlabeled_ids": unlabeled_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "template_ids": templates,
        "geo_mean": mean,
        "geo_std": std,
        "info": info,
    }
