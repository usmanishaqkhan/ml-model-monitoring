"""Hand-checked unit tests: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration import (accuracy, brier_score,
                             expected_calibration_error, reliability_bins)
from src.imbalance import macro_f1, per_class_metrics
from src.selective import coverage_risk_curve, deferral_report


class TestCalibration(unittest.TestCase):
    def test_perfect_model_zero_ece(self):
        y = [0, 1, 1, 0]
        p = [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]]
        self.assertEqual(accuracy(y, p), 1.0)
        self.assertAlmostEqual(
            expected_calibration_error(reliability_bins(y, p)), 0.0)
        self.assertAlmostEqual(brier_score(y, p), 0.0)

    def test_overconfident_model_positive_ece(self):
        # Always 90% confident, right half the time -> ECE ~= 0.4
        y = [0, 1] * 50
        p = [[0.9, 0.1]] * 100
        ece = expected_calibration_error(reliability_bins(y, p))
        self.assertAlmostEqual(ece, 0.4, places=6)

    def test_invalid_probabilities_rejected(self):
        with self.assertRaises(ValueError):
            reliability_bins([0], [[0.5, 0.6]])


class TestImbalance(unittest.TestCase):
    def test_macro_f1_punishes_rare_class_failure(self):
        # 90 majority correct, 10 minority all missed.
        y = [0] * 90 + [1] * 10
        p = [[0.9, 0.1]] * 100
        metrics = per_class_metrics(y, p)
        self.assertEqual(accuracy(y, p), 0.9)          # looks fine...
        self.assertLess(macro_f1(metrics), 0.55)       # ...but is not
        minority = [m for m in metrics if m.label == 1][0]
        self.assertEqual(minority.recall, 0.0)


class TestSelective(unittest.TestCase):
    def setUp(self):
        # Confident predictions are correct, unconfident ones are wrong.
        self.y = [0] * 50 + [1] * 50
        self.p = [[0.99, 0.01]] * 50 + [[0.55, 0.45]] * 50

    def test_deferral_removes_errors(self):
        report = deferral_report(self.y, self.p, threshold=0.9)
        self.assertEqual(report["deferred_to_human"], 50)
        self.assertEqual(report["risk_on_answered"], 0.0)
        self.assertEqual(report["errors_avoided_by_deferral"], 50)

    def test_curve_coverage_decreases_with_threshold(self):
        curve = coverage_risk_curve(self.y, self.p)
        coverages = [pt.coverage for pt in curve]
        self.assertEqual(coverages, sorted(coverages, reverse=True))
        self.assertEqual(curve[0].coverage, 1.0)


if __name__ == "__main__":
    unittest.main()
