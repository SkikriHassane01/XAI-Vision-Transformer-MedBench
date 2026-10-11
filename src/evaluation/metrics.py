"""Classification, calibration, and OOD uncertainty metrics in pure NumPy."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.stats import rankdata

from src.calibration.temperature import (
    build_reliability_diagram,
    negative_log_likelihood,
    softmax,
)


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute multiclass (or binary) Brier score.

    For multiclass probabilities `(N, C)` and integer labels `(N,)`:
        `mean_i sum_c (p_{ic} - y_{ic})^2`
    Lower is better (0.0 is perfect).
    """
    probs_arr = np.asarray(probs, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)

    if probs_arr.ndim == 1:
        if labels_arr.shape != probs_arr.shape:
            raise ValueError(
                f"Shape mismatch: probs {probs_arr.shape} vs labels {labels_arr.shape}."
            )
        return float(np.mean((probs_arr - labels_arr.astype(np.float64)) ** 2))

    if probs_arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D probs, got shape {probs_arr.shape}.")

    n_samples, n_classes = probs_arr.shape
    if labels_arr.shape != (n_samples,):
        raise ValueError(f"Expected labels shape ({n_samples},), got {labels_arr.shape}.")

    one_hot = np.zeros((n_samples, n_classes), dtype=np.float64)
    one_hot[np.arange(n_samples), labels_arr] = 1.0
    return float(np.mean(np.sum((probs_arr - one_hot) ** 2, axis=1)))


def compute_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: Optional[int] = None,
) -> float:
    """Compute macro-averaged F1 score with zero-division protection."""
    true_arr = np.asarray(y_true, dtype=np.int64)
    pred_arr = np.asarray(y_pred, dtype=np.int64)
    if true_arr.shape != pred_arr.shape:
        raise ValueError(f"Shape mismatch: y_true {true_arr.shape} vs y_pred {pred_arr.shape}.")

    if num_classes is None:
        classes = np.unique(np.concatenate([true_arr, pred_arr]))
    else:
        classes = np.arange(num_classes, dtype=np.int64)

    if classes.size == 0:
        return 0.0

    f1_scores = []
    for cls in classes:
        tp = float(np.sum((true_arr == cls) & (pred_arr == cls)))
        fp = float(np.sum((true_arr != cls) & (pred_arr == cls)))
        fn = float(np.sum((true_arr == cls) & (pred_arr != cls)))
        denom = 2.0 * tp + fp + fn
        f1_scores.append(0.0 if denom == 0.0 else (2.0 * tp) / denom)

    return float(np.mean(f1_scores))


def compute_binary_auroc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Compute exact tie-aware binary AUROC via the Mann-Whitney U statistic."""
    true_arr = np.asarray(y_true, dtype=np.int64)
    scores_arr = np.asarray(y_scores, dtype=np.float64)
    if true_arr.shape != scores_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true {true_arr.shape} vs y_scores {scores_arr.shape}."
        )

    pos_mask = true_arr == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(true_arr.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Binary AUROC requires at least one positive and one negative sample.")

    ranks = rankdata(scores_arr, method="average")
    pos_rank_sum = float(np.sum(ranks[pos_mask]))
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def compute_macro_auroc(
    y_true: np.ndarray,
    probs: np.ndarray,
    num_classes: Optional[int] = None,
) -> Optional[float]:
    """Compute one-vs-rest macro AUROC across classes with both labels present."""
    true_arr = np.asarray(y_true, dtype=np.int64)
    probs_arr = np.asarray(probs, dtype=np.float64)
    if probs_arr.ndim != 2:
        raise ValueError(f"Expected 2D probs (N, C), got shape {probs_arr.shape}.")

    n_classes = num_classes if num_classes is not None else probs_arr.shape[1]
    aurocs = []
    for cls in range(n_classes):
        binary_true = (true_arr == cls).astype(np.int64)
        n_pos = int(np.sum(binary_true))
        if 0 < n_pos < len(binary_true):
            aurocs.append(compute_binary_auroc(binary_true, probs_arr[:, cls]))

    if not aurocs:
        return None
    return float(np.mean(aurocs))


def compute_ood_entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute per-sample Shannon predictive entropy for OOD detection."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    clipped = np.clip(probs_arr, eps, 1.0)
    return -np.sum(clipped * np.log(clipped), axis=-1)


def compute_max_confidence(probs: np.ndarray) -> np.ndarray:
    """Compute per-sample Maximum Softmax Probability (MSP) confidence."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    return np.max(probs_arr, axis=-1)


def evaluate_predictions(
    logits: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
    temperature: Optional[float] = None,
) -> Dict[str, object]:
    """Compute the full classification, calibration, and uncertainty metric suite."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    scaled_logits = logits_arr if temperature is None else logits_arr / float(temperature)
    probs = softmax(scaled_logits, axis=-1)
    preds = np.argmax(probs, axis=1)

    diagram = build_reliability_diagram(probs, labels_arr, n_bins=n_bins)
    entropies = compute_ood_entropy(probs)
    confidences = compute_max_confidence(probs)

    return {
        "temperature": 1.0 if temperature is None else float(temperature),
        "accuracy": float(np.mean(preds == labels_arr)),
        "macro_f1": compute_macro_f1(labels_arr, preds, num_classes=probs.shape[1]),
        "macro_auroc": compute_macro_auroc(labels_arr, probs, num_classes=probs.shape[1]),
        "brier_score": compute_brier_score(probs, labels_arr),
        "ece": float(diagram["ece"]),
        "mce": float(diagram["mce"]),
        "nll": negative_log_likelihood(scaled_logits, labels_arr),
        "mean_entropy": float(np.mean(entropies)),
        "mean_confidence": float(np.mean(confidences)),
        "reliability_bins": diagram["bins"],
    }
