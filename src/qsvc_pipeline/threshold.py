from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qsvc_pipeline.metrics import classification_metrics_at_threshold


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    target_recall: float
    achieved_recall: float
    specificity: float
    precision: float
    false_negatives: int
    false_positives: int
    feasible: bool


def candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    unique = np.unique(scores)
    # Include values below the minimum and above the maximum to represent all-positive
    # and all-negative operating points.
    return np.concatenate(([unique[0] - 1.0], unique, [unique[-1] + 1.0]))


def find_threshold_for_target_recall(
    y_true: np.ndarray,
    scores: np.ndarray,
    target_recall: float = 0.99,
) -> ThresholdResult:
    """Select the most specific threshold satisfying recall >= target_recall.

    Scores are assumed to be larger for the positive class. The search chooses the
    highest feasible threshold because increasing the threshold usually reduces false
    positives and increases specificity.
    """
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if y_true.shape[0] != scores.shape[0]:
        raise ValueError("y_true and scores must have the same length.")
    if not (0.0 <= target_recall <= 1.0):
        raise ValueError("target_recall must be between 0 and 1.")
    if np.sum(y_true == 1) == 0:
        raise ValueError("At least one positive validation sample is required to tune recall.")

    best: dict[str, float] | None = None
    best_threshold = float("-inf")
    for threshold in candidate_thresholds(scores):
        metrics = classification_metrics_at_threshold(y_true, scores, float(threshold))
        if metrics["recall"] >= target_recall:
            if best is None:
                best = metrics
                best_threshold = float(threshold)
            elif (
                metrics["specificity"] > best["specificity"]
                or (
                    metrics["specificity"] == best["specificity"]
                    and float(threshold) > best_threshold
                )
            ):
                best = metrics
                best_threshold = float(threshold)

    feasible = best is not None
    if best is None:
        # Fall back to all-positive prediction. This should be feasible whenever positives exist,
        # but keep an explicit guard for numerical edge cases.
        best_threshold = float(np.min(scores) - 1.0)
        best = classification_metrics_at_threshold(y_true, scores, best_threshold)

    return ThresholdResult(
        threshold=float(best_threshold),
        target_recall=float(target_recall),
        achieved_recall=float(best["recall"]),
        specificity=float(best["specificity"]),
        precision=float(best["precision"]),
        false_negatives=int(best["fn"]),
        false_positives=int(best["fp"]),
        feasible=bool(feasible),
    )
