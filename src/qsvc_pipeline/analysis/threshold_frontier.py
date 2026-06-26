"""Operating-frontier analysis for screening models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score


@dataclass(frozen=True)
class FrontierConfig:
    sensitivity_targets: tuple[float, ...] = (0.90, 0.92, 0.95, 0.97, 0.99)
    prevalence_grid: tuple[float, ...] = (0.01, 0.03, 0.05, 0.10, 0.20)
    cost_ratios: tuple[float, ...] = (5, 10, 20, 50)


def confusion_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=np.float64)
    pred = (s >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    fpr = 1.0 - spec
    fnr = 1.0 - sens
    screen_positive_rate = (tp + fp) / len(y) if len(y) else np.nan
    return {
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(prec),
        "npv": float(npv),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "screen_positive_rate": float(screen_positive_rate),
        "workload_reduction_empirical": float(1.0 - screen_positive_rate),
        "balanced_accuracy": float((sens + spec) / 2.0),
        "youden_j": float(sens + spec - 1.0),
        "mcc": float(matthews_corrcoef(y, pred)),
    }


def enumerate_thresholds(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    vals = np.unique(s)
    # Include thresholds just below/above observed scores.
    eps = max(1e-12, np.finfo(float).eps * max(1.0, np.max(np.abs(vals))))
    thresholds = np.concatenate(([vals.min() - eps], vals, [vals.max() + eps]))
    return np.sort(thresholds)[::-1]


def frontier_table(y_true: np.ndarray, scores: np.ndarray) -> list[dict]:
    return [confusion_at_threshold(y_true, scores, t) for t in enumerate_thresholds(scores)]


def select_threshold_for_sensitivity(rows: list[dict], target: float) -> Optional[dict]:
    eligible = [r for r in rows if r["sensitivity"] >= target]
    if not eligible:
        return None
    return max(eligible, key=lambda r: (r["specificity"], r["sensitivity"], -r["screen_positive_rate"]))


def select_exploratory_optima(rows: list[dict]) -> dict[str, dict]:
    return {
        "youden_j": max(rows, key=lambda r: r["youden_j"]),
        "balanced_accuracy": max(rows, key=lambda r: r["balanced_accuracy"]),
        "mcc": max(rows, key=lambda r: r["mcc"]),
        "roc_distance": min(rows, key=lambda r: ((1 - r["sensitivity"]) ** 2 + (1 - r["specificity"]) ** 2) ** 0.5),
    }


def prevalence_adjusted(sensitivity: float, specificity: float, prevalence: float) -> dict:
    pi = prevalence
    ppv_den = sensitivity * pi + (1.0 - specificity) * (1.0 - pi)
    npv_den = (1.0 - sensitivity) * pi + specificity * (1.0 - pi)
    screen_positive = sensitivity * pi + (1.0 - specificity) * (1.0 - pi)
    return {
        "prevalence": float(pi),
        "ppv_adjusted": float((sensitivity * pi) / ppv_den) if ppv_den > 0 else np.nan,
        "npv_adjusted": float((specificity * (1.0 - pi)) / npv_den) if npv_den > 0 else np.nan,
        "screen_positive_rate_adjusted": float(screen_positive),
        "workload_reduction_adjusted": float(1.0 - screen_positive),
    }


def add_score_level_metrics(row: dict, y_true: np.ndarray, scores: np.ndarray) -> dict:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=np.float64)
    out = dict(row)
    try:
        out["auc"] = float(roc_auc_score(y, s))
    except Exception:
        out["auc"] = np.nan
    try:
        out["average_precision"] = float(average_precision_score(y, s))
    except Exception:
        out["average_precision"] = np.nan
    return out


def paired_bootstrap_metrics(y_true: np.ndarray, scores_a: np.ndarray, threshold_a: float, scores_b: np.ndarray, threshold_b: float, *, n_boot: int = 1000, random_state: int = 17) -> dict:
    rng = np.random.default_rng(random_state)
    y = np.asarray(y_true).astype(int)
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ma = confusion_at_threshold(y[idx], np.asarray(scores_a)[idx], threshold_a)
        mb = confusion_at_threshold(y[idx], np.asarray(scores_b)[idx], threshold_b)
        deltas.append({
            "delta_sensitivity": ma["sensitivity"] - mb["sensitivity"],
            "delta_specificity": ma["specificity"] - mb["specificity"],
            "delta_fp": ma["fp"] - mb["fp"],
            "delta_fn": ma["fn"] - mb["fn"],
            "delta_screen_positive_rate": ma["screen_positive_rate"] - mb["screen_positive_rate"],
        })
    out = {}
    for key in deltas[0].keys():
        arr = np.array([d[key] for d in deltas], dtype=np.float64)
        out[key] = {
            "mean": float(arr.mean()),
            "ci95_low": float(np.quantile(arr, 0.025)),
            "ci95_high": float(np.quantile(arr, 0.975)),
            "prob_gt_0": float(np.mean(arr > 0)),
            "prob_lt_0": float(np.mean(arr < 0)),
        }
    return out
