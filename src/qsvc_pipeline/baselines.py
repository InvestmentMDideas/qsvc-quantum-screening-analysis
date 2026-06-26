from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from qsvc_pipeline.metrics import classification_metrics_at_threshold
from qsvc_pipeline.threshold import find_threshold_for_target_recall


@dataclass(frozen=True)
class BaselineResult:
    name: str
    validation: dict[str, float]
    test: dict[str, float]
    threshold: float


def _scores(model, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x), dtype=float)
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x)[:, 1], dtype=float)
    raise TypeError(f"Model lacks decision_function and predict_proba: {model}")


def fit_baselines(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    model_names: list[str],
    target_recall: float,
) -> list[BaselineResult]:
    results: list[BaselineResult] = []
    for name in model_names:
        if name == "logistic_regression":
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=5000, class_weight="balanced"),
            )
        elif name == "linear_svm":
            model = make_pipeline(StandardScaler(), LinearSVC(class_weight="balanced", max_iter=10000))
        elif name == "rbf_svm":
            model = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
        elif name == "rbf_svm_precomputed":
            # Included as a reference for experiments that need equal precomputed-kernel mechanics.
            gamma = 1.0 / train_x.shape[1]
            k_train = rbf_kernel(train_x, train_x, gamma=gamma)
            k_val = rbf_kernel(validation_x, train_x, gamma=gamma)
            k_test = rbf_kernel(test_x, train_x, gamma=gamma)
            model = SVC(kernel="precomputed", class_weight="balanced")
            model.fit(k_train, train_y)
            validation_scores = model.decision_function(k_val)
            test_scores = model.decision_function(k_test)
            threshold = find_threshold_for_target_recall(validation_y, validation_scores, target_recall)
            results.append(
                BaselineResult(
                    name=name,
                    validation=classification_metrics_at_threshold(validation_y, validation_scores, threshold.threshold),
                    test=classification_metrics_at_threshold(test_y, test_scores, threshold.threshold),
                    threshold=threshold.threshold,
                )
            )
            continue
        else:
            raise ValueError(f"Unsupported baseline model: {name}")

        model.fit(train_x, train_y)
        validation_scores = _scores(model, validation_x)
        test_scores = _scores(model, test_x)
        threshold = find_threshold_for_target_recall(validation_y, validation_scores, target_recall)
        results.append(
            BaselineResult(
                name=name,
                validation=classification_metrics_at_threshold(validation_y, validation_scores, threshold.threshold),
                test=classification_metrics_at_threshold(test_y, test_scores, threshold.threshold),
                threshold=threshold.threshold,
            )
        )
    return results
