"""Segment classification metrics and reporting of ambiguous predictions."""

import numpy as np
import torch


def _numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def compute_metrics(y_true, y_pred, class_names):
    """Compute per-class and aggregate scores, including classes with no samples."""
    truth, prediction = _numpy(y_true), _numpy(y_pred)
    names = list(class_names)
    classes = len(names)
    if (
        truth.ndim != 1
        or prediction.shape != truth.shape
        or not len(truth)
        or truth.dtype.kind not in "iu"
        or prediction.dtype.kind not in "iu"
        or not classes
    ):
        raise ValueError(
            "Expected two nonempty integer label vectors of equal length and a class list."
        )
    if np.any((truth < 0) | (truth >= classes)) or np.any(
        (prediction < -1) | (prediction >= classes)
    ):
        raise ValueError("Expected known target classes and predictions in the class list or -1.")
    matrix = np.zeros((classes, classes + 1), dtype=np.int64)
    np.add.at(matrix, (truth, np.where(prediction == -1, classes, prediction)), 1)
    per_class, precisions, recalls, f1_values, supports = {}, [], [], [], []
    for index, name in enumerate(names):
        correct = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted_count = int(matrix[:, index].sum())
        precision = correct / predicted_count if predicted_count else 0.0
        recall = correct / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "accuracy": recall,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "predicted_count": predicted_count,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1_values.append(f1)
        supports.append(support)
    count = int(matrix.sum())
    return {
        "accuracy": int(matrix.trace()) / count,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1_values)),
        "weighted_precision": float(np.dot(precisions, supports) / count),
        "weighted_recall": float(np.dot(recalls, supports) / count),
        "weighted_f1": float(np.dot(f1_values, supports) / count),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_row_labels": names,
        "confusion_matrix_column_labels": names + ["UNRESOLVED"],
        "unresolved_count": int(matrix[:, -1].sum()),
        "class_names": names,
        "num_classes": classes,
        "num_samples": count,
        "zero_division": 0,
    }
