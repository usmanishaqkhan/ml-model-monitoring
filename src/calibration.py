"""Calibration metrics, implemented from scratch (pure Python).

A classifier is calibrated if, among predictions made with confidence p,
roughly a fraction p are correct.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def _validate(y_true: list[int], y_prob: list[list[float]]) -> None:
    if len(y_true) != len(y_prob) or not y_true:
        raise ValueError("y_true and y_prob must be non-empty and equal length")
    for row in y_prob:
        if any(p < 0 or p > 1 for p in row):
            raise ValueError("probabilities must be in [0, 1]")
        if abs(sum(row) - 1.0) > 1e-6:
            raise ValueError("probability rows must sum to 1")


def predicted_labels(y_prob: list[list[float]]) -> list[int]:
    return [max(range(len(row)), key=row.__getitem__) for row in y_prob]


def confidences(y_prob: list[list[float]]) -> list[float]:
    return [max(row) for row in y_prob]


@dataclass
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float

    @property
    def gap(self) -> float:
        return abs(self.accuracy - self.mean_confidence)


def reliability_bins(y_true, y_prob, n_bins: int = 10) -> list[ReliabilityBin]:
    """Equal-width confidence bins for a reliability diagram."""
    _validate(y_true, y_prob)
    preds, confs = predicted_labels(y_prob), confidences(y_prob)
    bins = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confs)
               if lo <= c < hi or (b == n_bins - 1 and c == 1.0)]
        if not idx:
            bins.append(ReliabilityBin(lo, hi, 0, 0.0, 0.0))
            continue
        bins.append(ReliabilityBin(
            lo, hi, len(idx),
            sum(confs[i] for i in idx) / len(idx),
            sum(preds[i] == y_true[i] for i in idx) / len(idx),
        ))
    return bins


def expected_calibration_error(bins: list[ReliabilityBin]) -> float:
    total = sum(b.count for b in bins)
    if total == 0:
        return 0.0
    return sum(b.count / total * b.gap for b in bins)


def maximum_calibration_error(bins: list[ReliabilityBin]) -> float:
    return max((b.gap for b in bins if b.count), default=0.0)


def brier_score(y_true, y_prob) -> float:
    """Mean squared error between predicted probabilities and one-hot truth."""
    _validate(y_true, y_prob)
    total = 0.0
    for y, row in zip(y_true, y_prob):
        total += sum((p - (1.0 if k == y else 0.0)) ** 2
                     for k, p in enumerate(row))
    return total / len(y_true)


def log_loss(y_true, y_prob, eps: float = 1e-15) -> float:
    _validate(y_true, y_prob)
    return -sum(
        math.log(min(max(row[y], eps), 1 - eps))
        for y, row in zip(y_true, y_prob)
    ) / len(y_true)


def accuracy(y_true, y_prob) -> float:
    _validate(y_true, y_prob)
    preds = predicted_labels(y_prob)
    return sum(p == y for p, y in zip(preds, y_true)) / len(y_true)
