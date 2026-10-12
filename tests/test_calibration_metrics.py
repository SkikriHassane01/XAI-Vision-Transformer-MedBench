"""Unit tests for calibration, temperature scaling, and evaluation metrics."""

from __future__ import annotations

import unittest

import numpy as np

from src.calibration.temperature import (
    TemperatureScaler,
    build_reliability_diagram,
    compute_ece,
    negative_log_likelihood,
    softmax,
)
from src.evaluation.metrics import (
    compute_binary_auroc,
    compute_brier_score,
    compute_macro_auroc,
    compute_macro_f1,
    compute_max_confidence,
    compute_ood_entropy,
    evaluate_predictions,
)


class TestCalibrationAndMetrics(unittest.TestCase):
    def test_softmax_rows_sum_to_one(self) -> None:
        logits = np.array([[1000.0, 1001.0, 999.0], [-5.0, 0.0, 5.0]])
        probs = softmax(logits)
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-12))
        self.assertTrue(np.all(np.isfinite(probs)))

    def test_ece_zero_for_perfect_calibration(self) -> None:
        probs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
        labels = np.array([0, 1, 0, 1])
        self.assertAlmostEqual(compute_ece(probs, labels, n_bins=10), 0.0, places=12)

    def test_ece_nonzero_for_overconfident_errors(self) -> None:
        probs = np.array([[0.95, 0.05], [0.95, 0.05], [0.05, 0.95], [0.05, 0.95]])
        labels = np.array([1, 0, 0, 1])  # 50% accuracy at 95% confidence
        ece = compute_ece(probs, labels, n_bins=10)
        self.assertAlmostEqual(ece, 0.45, places=6)

    def test_reliability_diagram_structure_and_counts(self) -> None:
        probs = np.array([[0.8, 0.2], [0.6, 0.4], [0.55, 0.45], [0.95, 0.05]])
        labels = np.array([0, 0, 1, 0])
        diagram = build_reliability_diagram(probs, labels, n_bins=5)
        self.assertEqual(diagram["n_bins"], 5)
        self.assertEqual(len(diagram["bins"]), 5)
        total_count = sum(b["count"] for b in diagram["bins"])
        self.assertEqual(total_count, len(labels))
        self.assertGreaterEqual(diagram["mce"], diagram["ece"])

    def test_brier_score_bounds_and_exact_value(self) -> None:
        probs = np.array([[1.0, 0.0], [0.0, 1.0]])
        labels = np.array([0, 1])
        self.assertAlmostEqual(compute_brier_score(probs, labels), 0.0, places=12)

        uniform = np.array([[0.5, 0.5], [0.5, 0.5]])
        # Each sample: (0.5 - 1)^2 + (0.5 - 0)^2 = 0.5
        self.assertAlmostEqual(compute_brier_score(uniform, labels), 0.5, places=12)

    def test_temperature_scaling_direction_overconfident(self) -> None:
        rng = np.random.default_rng(7)
        n_samples, n_classes = 300, 3
        labels = rng.integers(0, n_classes, size=n_samples)
        logits = rng.normal(0.0, 1.0, size=(n_samples, n_classes))
        logits[np.arange(n_samples), labels] += 1.6
        # Multiply logits to make model sharply overconfident
        overconfident_logits = logits * 4.0

        raw_nll = negative_log_likelihood(overconfident_logits, labels)
        raw_ece = compute_ece(softmax(overconfident_logits), labels, n_bins=15)

        scaler = TemperatureScaler().fit(overconfident_logits, labels)
        self.assertGreater(scaler.temperature, 1.5)

        cal_probs = scaler.predict_proba(overconfident_logits)
        cal_nll = negative_log_likelihood(scaler.scale(overconfident_logits), labels)
        cal_ece = compute_ece(cal_probs, labels, n_bins=15)

        self.assertLess(cal_nll, raw_nll)
        self.assertLess(cal_ece, raw_ece)

        # Temperature scaling must preserve top-1 argmax predictions
        raw_preds = np.argmax(overconfident_logits, axis=1)
        cal_preds = np.argmax(cal_probs, axis=1)
        self.assertTrue(np.array_equal(raw_preds, cal_preds))

    def test_auroc_and_macro_f1(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        scores_perfect = np.array([0.1, 0.2, 0.8, 0.9])
        scores_inverted = np.array([0.9, 0.8, 0.2, 0.1])
        self.assertAlmostEqual(compute_binary_auroc(y_true, scores_perfect), 1.0, places=12)
        self.assertAlmostEqual(compute_binary_auroc(y_true, scores_inverted), 0.0, places=12)

        probs = np.array([[0.9, 0.1], [0.7, 0.3], [0.2, 0.8], [0.1, 0.9]])
        self.assertAlmostEqual(compute_macro_auroc(y_true, probs), 1.0, places=12)
        self.assertAlmostEqual(compute_macro_f1(y_true, np.argmax(probs, axis=1)), 1.0, places=12)

    def test_ood_entropy_and_confidence(self) -> None:
        certain = np.array([[1.0, 0.0, 0.0]])
        uniform = np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]])
        ent_certain = float(compute_ood_entropy(certain)[0])
        ent_uniform = float(compute_ood_entropy(uniform)[0])

        self.assertAlmostEqual(ent_certain, 0.0, places=5)
        self.assertAlmostEqual(ent_uniform, np.log(3.0), places=5)
        self.assertGreater(ent_uniform, ent_certain)
        self.assertAlmostEqual(float(compute_max_confidence(uniform)[0]), 1.0 / 3.0, places=6)

    def test_evaluate_predictions_bundle(self) -> None:
        logits = np.array([[2.0, -1.0], [-1.5, 2.5], [1.2, 0.3], [-0.4, 1.8]])
        labels = np.array([0, 1, 0, 1])
        summary = evaluate_predictions(logits, labels, n_bins=5)
        self.assertEqual(summary["accuracy"], 1.0)
        self.assertIn("brier_score", summary)
        self.assertIn("mean_entropy", summary)
        self.assertEqual(len(summary["reliability_bins"]), 5)


if __name__ == "__main__":
    unittest.main()
