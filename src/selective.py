"""Selective prediction: answer only when confident, defer the rest.

Coverage = fraction of inputs the model answers.
Risk     = error rate on the answered fraction.
"""
from __future__ import annotations

from dataclasses import dataclass

from .calibration import confidences, predicted_labels


@dataclass
class CoverageRiskPoint:
    threshold: float
    coverage: float
    risk: float
    answered: int
    deferred: int


def coverage_risk_curve(y_true, y_prob,
                        thresholds: list[float] | None = None
                        ) -> list[CoverageRiskPoint]:
    preds, confs = predicted_labels(y_prob), confidences(y_prob)
    thresholds = thresholds or [i / 20 for i in range(0, 20)]  # 0.00..0.95
    points = []
    for t in thresholds:
        answered = [i for i, c in enumerate(confs) if c >= t]
        errors = sum(preds[i] != y_true[i] for i in answered)
        points.append(CoverageRiskPoint(
            threshold=t,
            coverage=len(answered) / len(y_true),
            risk=errors / len(answered) if answered else 0.0,
            answered=len(answered),
            deferred=len(y_true) - len(answered),
        ))
    return points


def threshold_for_risk(curve: list[CoverageRiskPoint],
                       max_risk: float) -> CoverageRiskPoint | None:
    """Lowest threshold (max coverage) whose risk is within budget."""
    ok = [p for p in curve if p.risk <= max_risk and p.answered > 0]
    return min(ok, key=lambda p: p.threshold) if ok else None


def threshold_for_review_budget(curve: list[CoverageRiskPoint],
                                max_deferred_fraction: float
                                ) -> CoverageRiskPoint | None:
    """Highest threshold that defers at most the given fraction to humans."""
    ok = [p for p in curve if 1 - p.coverage <= max_deferred_fraction]
    return max(ok, key=lambda p: p.threshold) if ok else None


def deferral_report(y_true, y_prob, threshold: float) -> dict:
    preds, confs = predicted_labels(y_prob), confidences(y_prob)
    answered = [i for i, c in enumerate(confs) if c >= threshold]
    deferred = [i for i, c in enumerate(confs) if c < threshold]
    errors = sum(preds[i] != y_true[i] for i in answered)
    return {
        "threshold": threshold,
        "total": len(y_true),
        "auto_answered": len(answered),
        "deferred_to_human": len(deferred),
        "coverage": len(answered) / len(y_true),
        "risk_on_answered": errors / len(answered) if answered else 0.0,
        "errors_avoided_by_deferral":
            sum(preds[i] != y_true[i] for i in deferred),
    }
