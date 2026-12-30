"""Per-class metrics for imbalanced classification (pure Python)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .calibration import predicted_labels


@dataclass
class ClassMetrics:
    label: int
    support: int
    precision: float
    recall: float
    f1: float


def confusion_matrix(y_true: list[int], y_pred: list[int],
                     labels: list[int] | None = None) -> list[list[int]]:
    labels = labels or sorted(set(y_true) | set(y_pred))
    pos = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for y, p in zip(y_true, y_pred):
        matrix[pos[y]][pos[p]] += 1
    return matrix


def per_class_metrics(y_true: list[int], y_prob: list[list[float]],
                      labels: list[int] | None = None) -> list[ClassMetrics]:
    y_pred = predicted_labels(y_prob)
    labels = labels or sorted(set(y_true) | set(y_pred))
    matrix = confusion_matrix(y_true, y_pred, labels)
    out = []
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(len(labels))) - tp
        fn = sum(matrix[i]) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        out.append(ClassMetrics(label, sum(matrix[i]), precision, recall, f1))
    return out


def macro_f1(metrics: list[ClassMetrics]) -> float:
    return sum(m.f1 for m in metrics) / len(metrics) if metrics else 0.0


def weighted_f1(metrics: list[ClassMetrics]) -> float:
    total = sum(m.support for m in metrics)
    return (sum(m.f1 * m.support for m in metrics) / total) if total else 0.0


def class_balance(y_true: list[int]) -> dict[int, float]:
    counts = Counter(y_true)
    return {label: counts[label] / len(y_true) for label in sorted(counts)}


def most_confused_pairs(y_true: list[int], y_prob: list[list[float]],
                        top: int = 5) -> list[tuple[int, int, int]]:
    """(true_label, predicted_label, count) for the biggest error modes."""
    y_pred = predicted_labels(y_prob)
    errors = Counter((y, p) for y, p in zip(y_true, y_pred) if y != p)
    return [(y, p, c) for (y, p), c in errors.most_common(top)]
