"""Uncertainty calibration: ECE, reliability diagrams, and temperature scaling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize_scalar


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute numerically stable softmax probabilities from raw logits."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=axis, keepdims=True)


def negative_log_likelihood(logits: np.ndarray, labels: np.ndarray) -> float:
    """Compute mean cross-entropy negative log-likelihood."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    if logits_arr.ndim != 2:
        raise ValueError(f"Expected 2D logits (N, C), got shape {logits_arr.shape}.")
    if labels_arr.shape != (logits_arr.shape[0],):
        raise ValueError(
            f"Expected labels shape ({logits_arr.shape[0]},), got {labels_arr.shape}."
        )

    shifted = logits_arr - np.max(logits_arr, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1))
    target_logits = shifted[np.arange(logits_arr.shape[0]), labels_arr]
    return float(np.mean(log_sum_exp - target_logits))


def build_reliability_diagram(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, object]:
    """Compute reliability diagram bin statistics plus ECE and MCE.

    Args:
        probs: Predicted class probabilities of shape `(N, C)`.
        labels: Integer ground-truth class indices of shape `(N,)`.
        n_bins: Number of equally spaced confidence bins in `[0, 1]`.

    Returns:
        Dictionary containing `ece`, `mce`, `n_bins`, and `bins` list.
    """
    probs_arr = np.asarray(probs, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    if probs_arr.ndim != 2:
        raise ValueError(f"Expected 2D probabilities (N, C), got shape {probs_arr.shape}.")
    if labels_arr.shape != (probs_arr.shape[0],):
        raise ValueError(
            f"Expected labels shape ({probs_arr.shape[0]},), got {labels_arr.shape}."
        )
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")

    confidences = np.max(probs_arr, axis=1)
    predictions = np.argmax(probs_arr, axis=1)
    accuracies = (predictions == labels_arr).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[Dict[str, float | int]] = []
    ece = 0.0
    mce = 0.0
    n_samples = len(labels_arr)

    for idx in range(n_bins):
        low = float(bin_edges[idx])
        high = float(bin_edges[idx + 1])
        if idx == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)

        count = int(np.sum(in_bin))
        if count > 0:
            avg_conf = float(np.mean(confidences[in_bin]))
            avg_acc = float(np.mean(accuracies[in_bin]))
            gap = abs(avg_acc - avg_conf)
            ece += (count / n_samples) * gap
            mce = max(mce, gap)
        else:
            avg_conf = 0.0
            avg_acc = 0.0
            gap = 0.0

        bins.append(
            {
                "bin_lower": low,
                "bin_upper": high,
                "count": count,
                "avg_confidence": avg_conf,
                "avg_accuracy": avg_acc,
                "gap": gap,
            }
        )

    return {
        "ece": float(ece),
        "mce": float(mce),
        "n_bins": int(n_bins),
        "bins": bins,
    }


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) over uniform confidence bins."""
    diagram = build_reliability_diagram(probs, labels, n_bins=n_bins)
    return float(diagram["ece"])


@dataclass
class TemperatureScaler:
    """Post-hoc temperature scaling calibrator minimizing validation NLL.

    Divides logits by a learned scalar temperature `T > 0` before softmax,
    preserving top-1 accuracy while improving probability calibration.
    """

    temperature: float = 1.0
    bounds: Tuple[float, float] = (0.05, 10.0)

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "TemperatureScaler":
        """Optimize scalar temperature `T` by minimizing NLL on validation logits."""
        logits_arr = np.asarray(logits, dtype=np.float64)
        labels_arr = np.asarray(labels, dtype=np.int64)

        def objective(temp: float) -> float:
            return negative_log_likelihood(logits_arr / temp, labels_arr)

        result = minimize_scalar(
            objective,
            bounds=self.bounds,
            method="bounded",
            options={"xatol": 1e-5},
        )
        if not result.success:
            raise RuntimeError(f"Temperature scaling failed to converge: {result.message}")

        self.temperature = float(result.x)
        return self

    def scale(self, logits: np.ndarray) -> np.ndarray:
        """Apply learned temperature scaling to raw logits."""
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}.")
        return np.asarray(logits, dtype=np.float64) / self.temperature

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Return calibrated class probabilities."""
        return softmax(self.scale(logits), axis=-1)
