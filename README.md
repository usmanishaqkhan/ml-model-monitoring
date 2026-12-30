# ML Model Monitoring: Calibration, Imbalance & Selective Prediction

A dependency-light Python toolkit for asking the question accuracy hides:
**when my model says it is 90% sure, is it right 90% of the time — and when
should it refuse to answer and defer to a human?**

> **Portfolio note (honest labelling):** Original portfolio / research-
> practice project by Usman Ishaq. It grew out of error analysis on my
> final-year project MODCHAT (DistilBERT toxicity classifier: 94.86%
> accuracy, 0.88 macro F1, 0.95 threat recall, but abusive precision 0.70
> and systematic swear↔abusive confusion). The demo data here is
> **synthetic** and clearly labelled; no results on real data are claimed.
> Core metrics are implemented from scratch in pure Python so every formula
> is inspectable; scikit-learn is *not* required.

## What it computes

### 1. Calibration (`src/calibration.py`)
- Reliability-diagram data (confidence bins vs. observed accuracy)
- Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)
- Brier score and log loss
- Export bins to CSV/JSON for plotting anywhere

### 2. Class imbalance (`src/imbalance.py`)
- Per-class precision / recall / F1 and support
- Macro vs. weighted F1 (why macro matters when a rare class is the
  important one, e.g. "threat")
- Confusion matrix and the most-confused class pairs

### 3. Selective prediction / human deferral (`src/selective.py`)
- Coverage–risk curve: accuracy on the fraction of inputs the model
  answers, as the confidence threshold rises
- Choose a threshold for a target risk, or for a human-review budget
  (e.g. "defer the least-confident 10% to a moderator")
- Deferral report: how many cases go to humans, expected error on the rest

## Quick start

```bash
# Synthetic demo: an intentionally over-confident, imbalanced classifier
python -m examples.demo

# Writes examples/output/reliability.csv, coverage_risk.csv, summary.json
```

Use it on your own model outputs:

```python
from src.calibration import reliability_bins, expected_calibration_error
from src.selective import coverage_risk_curve, threshold_for_risk

# y_true: list[int], y_prob: list[list[float]] (rows sum to 1)
bins = reliability_bins(y_true, y_prob, n_bins=10)
print("ECE:", expected_calibration_error(bins))
curve = coverage_risk_curve(y_true, y_prob)
print("Threshold for <=2% risk:", threshold_for_risk(curve, max_risk=0.02))
```

## Project structure

```
src/
  calibration.py   # ECE/MCE, Brier, log loss, reliability bins
  imbalance.py     # per-class metrics, macro F1, confusion pairs
  selective.py     # coverage-risk curve, deferral thresholds
examples/
  demo.py          # seeded synthetic demo (fake data, labelled)
tests/
  test_metrics.py  # hand-checked unit tests for every metric
```

## Tests

```bash
python -m unittest discover tests
```

## Why this matters (the MODCHAT lesson)

A toxicity classifier that is 94.86% accurate can still be badly calibrated
on the rare, high-stakes class. Accuracy alone would have hidden that
"threat" predictions were wrong ~27% of the time (precision 0.73). The
responsible deployment is selective: auto-act only when confident, route
the rest to a human moderator, and monitor calibration as data drifts.
This repo is the monitoring half of that idea.

## Limitations / next steps

- Binary/multiclass classification only; no regression or ranking metrics.
- No drift detection yet (PSI / KS on feature and score distributions
  would be the natural next module).
- Plotting is left to the reader via CSV export (matplotlib optional).

## Author

Usman Ishaq — BS Computer Science, COMSATS Abbottabad (CGPA 3.93/4.00),
Silver Campus & Bronze Institute Medalist. Research interest: trustworthy
AI, calibration under class imbalance, Urdu/Roman Urdu language technology.
LinkedIn: https://www.linkedin.com/in/usman-ishaq-43179b255/
