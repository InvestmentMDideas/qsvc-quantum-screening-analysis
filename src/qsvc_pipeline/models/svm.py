from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.svm import SVC

from qsvc_pipeline.config import SVMConfig


@dataclass
class FittedSVM:
    model: SVC
    support_indices: np.ndarray
    classes: np.ndarray

    def decision_function(self, kernel_against_train: np.ndarray) -> np.ndarray:
        scores = self.model.decision_function(kernel_against_train)
        return np.asarray(scores, dtype=float)

    def predict_at_threshold(self, kernel_against_train: np.ndarray, threshold: float) -> np.ndarray:
        return (self.decision_function(kernel_against_train) >= threshold).astype(int)


def fit_precomputed_svc(kernel_train: np.ndarray, labels: np.ndarray, config: SVMConfig) -> FittedSVM:
    model = SVC(
        C=config.C,
        kernel="precomputed",
        class_weight=config.class_weight,
        cache_size=config.cache_size_mb,
        probability=config.probability,
    )
    model.fit(kernel_train, labels)
    return FittedSVM(
        model=model,
        support_indices=np.asarray(model.support_, dtype=int),
        classes=np.asarray(model.classes_),
    )
