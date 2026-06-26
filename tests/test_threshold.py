from __future__ import annotations

import numpy as np

from qsvc_pipeline.metrics import classification_metrics_at_threshold
from qsvc_pipeline.threshold import find_threshold_for_target_recall


def test_threshold_maximizes_specificity_under_recall_constraint() -> None:
    y = np.array([1, 1, 1, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.2, 0.7, 0.4, 0.1])
    result = find_threshold_for_target_recall(y, scores, target_recall=2 / 3)
    metrics = classification_metrics_at_threshold(y, scores, result.threshold)
    assert metrics["recall"] >= 2 / 3
    assert result.specificity == metrics["specificity"]
    assert result.threshold == 0.8


def test_threshold_all_positive_when_recall_requires_it() -> None:
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.1, 0.2, 0.9, 0.8])
    result = find_threshold_for_target_recall(y, scores, target_recall=1.0)
    metrics = classification_metrics_at_threshold(y, scores, result.threshold)
    assert metrics["recall"] == 1.0
