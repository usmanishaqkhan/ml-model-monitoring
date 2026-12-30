"""Synthetic demo — FAKE data, generated with a fixed seed.

Simulates an over-confident 4-class classifier on imbalanced data
(class priors 70/15/10/5, like normal/abusive/swear/threat) so the
calibration gap and the value of deferral are visible. No real model,
dataset, or result is represented.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration import (accuracy, brier_score,
                             expected_calibration_error, log_loss,
                             maximum_calibration_error, reliability_bins)
from src.imbalance import (macro_f1, most_confused_pairs,
                           per_class_metrics, weighted_f1)
from src.selective import (coverage_risk_curve, deferral_report,
                           threshold_for_review_budget, threshold_for_risk)

LABELS = ["normal", "abusive", "swear", "threat"]


def synthetic_predictions(n: int = 4000, seed: int = 7):
    rng = random.Random(seed)
    priors = [0.70, 0.15, 0.10, 0.05]
    y_true, y_prob = [], []
    for _ in range(n):
        y = rng.choices(range(4), weights=priors)[0]
        # Model is right ~85% of the time but claims ~95% confidence.
        pred = y if rng.random() < 0.85 else rng.choice(
            [c for c in range(4) if c != y])
        conf = rng.uniform(0.88, 0.99)
        rest = (1 - conf) / 3
        row = [rest] * 4
        row[pred] = conf
        y_true.append(y)
        y_prob.append(row)
    return y_true, y_prob


def main() -> None:
    y_true, y_prob = synthetic_predictions()
    bins = reliability_bins(y_true, y_prob)
    metrics = per_class_metrics(y_true, y_prob)
    curve = coverage_risk_curve(y_true, y_prob)

    summary = {
        "data": "SYNTHETIC demo data - not a real model or dataset",
        "n": len(y_true),
        "accuracy": round(accuracy(y_true, y_prob), 4),
        "ece": round(expected_calibration_error(bins), 4),
        "mce": round(maximum_calibration_error(bins), 4),
        "brier": round(brier_score(y_true, y_prob), 4),
        "log_loss": round(log_loss(y_true, y_prob), 4),
        "macro_f1": round(macro_f1(metrics), 4),
        "weighted_f1": round(weighted_f1(metrics), 4),
        "per_class": [
            {"label": LABELS[m.label], "support": m.support,
             "precision": round(m.precision, 4),
             "recall": round(m.recall, 4), "f1": round(m.f1, 4)}
            for m in metrics
        ],
        "most_confused": [
            {"true": LABELS[y], "predicted": LABELS[p], "count": c}
            for y, p, c in most_confused_pairs(y_true, y_prob)
        ],
        "defer_least_confident_10pct": deferral_report(y_true, y_prob, 0.90),
    }
    point = threshold_for_risk(curve, max_risk=0.05)
    summary["threshold_for_5pct_risk"] = (
        None if point is None else
        {"threshold": point.threshold, "coverage": round(point.coverage, 4),
         "risk": round(point.risk, 4)})
    budget = threshold_for_review_budget(curve, max_deferred_fraction=0.10)
    summary["threshold_for_10pct_review_budget"] = (
        None if budget is None else
        {"threshold": budget.threshold,
         "coverage": round(budget.coverage, 4),
         "risk": round(budget.risk, 4)})

    out = Path(__file__).parent / "output"
    out.mkdir(exist_ok=True)
    with open(out / "reliability.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bin_lower", "bin_upper", "count",
                    "mean_confidence", "accuracy"])
        for b in bins:
            w.writerow([b.lower, b.upper, b.count,
                        round(b.mean_confidence, 4), round(b.accuracy, 4)])
    with open(out / "coverage_risk.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["threshold", "coverage", "risk", "answered", "deferred"])
        for p in curve:
            w.writerow([p.threshold, round(p.coverage, 4),
                        round(p.risk, 4), p.answered, p.deferred])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nWrote reliability.csv, coverage_risk.csv, summary.json to {out}")


if __name__ == "__main__":
    main()
