"""Stage Hybrid Kernel — convex combination of quantum and classical RBF.

Cheap insurance bet: K_hybrid = lambda * K_quantum_norm + (1 - lambda) * K_RBF_norm.

If lambda* (the validation-optimal weight) tunes to an interior value, the quantum
kernel carries signal classical RBF does not — even if the quantum kernel alone does
not beat classical alone.

Both kernel families are normalised with the diagonal trick so they have unit diagonal
and comparable scale. Quantum kernel is rebuilt via the transfer-matrix module at the
requested (n, alpha). RBF kernels are computed with sklearn.metrics.pairwise.rbf_kernel
on the same scaled PCA features.

Selection is validation-only.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

from qsvc_pipeline.diagnostics import kernel_summary
from qsvc_pipeline.metrics import classification_metrics_at_threshold
from qsvc_pipeline.quantum.hybrid_kernel import (
    build_hybrid_kernel,
    normalize_kernel_pair,
    verify_psd,
)
from qsvc_pipeline.quantum.transfer_kernel import (
    TransferKernelConfig,
    build_train_transfer_kernel,
    build_transfer_kernel,
)
from qsvc_pipeline.threshold import find_threshold_for_target_recall

STAGE_TAG = "hybrid_kernel"


RESULT_COLUMNS = [
    "stage",
    "quantum_n",
    "quantum_alpha",
    "rbf_gamma",
    "lambda_weight",
    "C",
    "class_weight",
    "threshold_target",
    "threshold",
    "val_recall",
    "val_specificity",
    "val_precision",
    "val_auc",
    "val_auprc",
    "test_recall",
    "test_specificity",
    "test_precision",
    "test_auc",
    "test_auprc",
    "test_false_negatives",
    "test_false_positives",
    "support_vector_fraction",
    "hybrid_min_eigenvalue",
    "hybrid_is_psd",
    "quantum_kernel_alignment",
    "rbf_kernel_alignment",
    "hybrid_kernel_alignment",
    "train_size",
    "val_size",
    "test_size",
    "runtime_seconds",
]


DIAGNOSTICS_COLUMNS = [
    "stage",
    "rbf_gamma",
    "lambda_weight",
    "hybrid_min_eigenvalue",
    "off_diag_mean",
    "off_diag_std",
    "diagonal_mean",
    "kernel_target_alignment",
    "class_separation",
    "same_class_mean",
    "opposite_class_mean",
    "min_eigenvalue",
    "effective_rank",
]


VALIDATION_SORT_KEYS = [
    ("threshold_target", True),
    ("val_specificity", False),
    ("val_recall", False),
    ("val_auc", False),
    ("support_vector_fraction", True),
]


@dataclass
class RunSpec:
    artifact_root: Path
    out_dir: Path
    quantum_n: int
    quantum_alpha: float
    quantum_interaction: str
    upstream_features_root: Path | None
    lambdas: list[float]
    rbf_gammas: list[float | str]
    C_list: list[float]
    threshold_targets: list[float]
    include_balanced: bool
    block_size: int
    seed: int
    sample_train: int | None
    sample_val: int | None
    sample_test: int | None
    raw_argv: list[str] = field(default_factory=list)


def _load_config_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _parse_rbf_gamma(value: str):
    if value.strip().lower() == "auto":
        return "auto"
    return float(value)


def parse_args(argv: list[str] | None = None) -> RunSpec:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True,
                        help="YAML config for scaling_range / seed (titan_6000.yaml)")
    parser.add_argument("--upstream-features-root", type=Path, default=None,
                        help="Source of cached PCA features at the quantum_n (e.g. artifacts/stage_tn_highn/features)")
    parser.add_argument("--quantum-n", type=int, default=24)
    parser.add_argument("--quantum-alpha", type=float, default=0.40)
    parser.add_argument("--quantum-interaction", choices=["centered_product", "bounded_centered_product"],
                        default="centered_product")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lambdas", type=float, nargs="+",
                        default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    parser.add_argument("--rbf-gammas", type=_parse_rbf_gamma, nargs="+",
                        default=["auto", 0.1, 0.5, 1.0, 2.0, 5.0])
    parser.add_argument("--C-list", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    parser.add_argument("--threshold-targets", type=float, nargs="+", default=[0.990, 0.995, 1.000])
    parser.add_argument("--include-balanced", action="store_true")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--sample-train", type=int, default=None)
    parser.add_argument("--sample-val", type=int, default=None)
    parser.add_argument("--sample-test", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = _load_config_yaml(args.config)
    seed = int(cfg.get("project", {}).get("seed", 42))

    return RunSpec(
        artifact_root=args.artifact_root.resolve(),
        out_dir=args.out.resolve(),
        quantum_n=int(args.quantum_n),
        quantum_alpha=float(args.quantum_alpha),
        quantum_interaction=args.quantum_interaction,
        upstream_features_root=args.upstream_features_root.resolve() if args.upstream_features_root else None,
        lambdas=list(args.lambdas),
        rbf_gammas=list(args.rbf_gammas),
        C_list=list(args.C_list),
        threshold_targets=list(args.threshold_targets),
        include_balanced=bool(args.include_balanced),
        block_size=int(args.block_size),
        seed=seed,
        sample_train=args.sample_train,
        sample_val=args.sample_val,
        sample_test=args.sample_test,
        raw_argv=list(argv) if argv is not None else sys.argv[1:],
    )


def _setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    logger = logging.getLogger("stage_hybrid_kernel")
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fh = logging.FileHandler(log_dir / "stage_hybrid_kernel.log", mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(sh)
    return logger


def _maybe_subsample(arr: np.ndarray, cap: int | None) -> np.ndarray:
    if cap is None or arr.shape[0] <= cap:
        return arr
    return arr[:cap]


def _load_features(spec: RunSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Load cached PCA features at quantum_n. Refuse to silently refit if missing."""
    if spec.upstream_features_root is not None:
        candidate = spec.upstream_features_root / f"n_{spec.quantum_n}"
        if all((candidate / f).exists() for f in ("X_train.npy", "X_val.npy", "X_test.npy")):
            X_train = np.load(candidate / "X_train.npy")
            X_val = np.load(candidate / "X_val.npy")
            X_test = np.load(candidate / "X_test.npy")
            return X_train, X_val, X_test, str(candidate)
    from qsvc_pipeline.experiments.feature_cache import load_or_build_pca_features
    cfg = _load_config_yaml(_load_features_config_path(spec))
    sr_raw = cfg.get("compression", {}).get("scaler_range", [-np.pi, np.pi])
    bundle = load_or_build_pca_features(
        artifact_root=spec.artifact_root,
        out_dir=spec.out_dir / "features" / f"n_{spec.quantum_n}",
        n_components=spec.quantum_n,
        scaling_range=(float(sr_raw[0]), float(sr_raw[1])),
        random_state=spec.seed,
    )
    return bundle.X_train, bundle.X_val, bundle.X_test, str(spec.out_dir / "features" / f"n_{spec.quantum_n}")


def _load_features_config_path(spec: RunSpec) -> Path:
    # spec doesn't store config_path here; just look in standard location
    for candidate in (
        Path("configs/titan_6000.yaml"),
        Path("configs/titan_4000.yaml"),
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No fallback config for feature scaling found.")


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {}
            for col in columns:
                v = row.get(col)
                if isinstance(v, (list, dict)):
                    v = json.dumps(v)
                out[col] = v
            writer.writerow(out)


def _rank_validation(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    sort_cols = [k for k, _ in VALIDATION_SORT_KEYS]
    ascending = [asc for _, asc in VALIDATION_SORT_KEYS]
    return df.sort_values(sort_cols, ascending=ascending, kind="mergesort").reset_index(drop=True)


def run(spec: RunSpec) -> dict[str, Any]:
    logger = _setup_logging(spec.out_dir)
    logger.info("Starting stage_hybrid_kernel | argv=%s", spec.raw_argv)
    logger.info(
        "quantum_n=%d alpha=%g interaction=%s upstream_features=%s",
        spec.quantum_n, spec.quantum_alpha, spec.quantum_interaction, spec.upstream_features_root,
    )
    logger.info("lambdas=%s rbf_gammas=%s C=%s targets=%s",
                spec.lambdas, spec.rbf_gammas, spec.C_list, spec.threshold_targets)

    from qsvc_pipeline.experiments.feature_cache import ensure_labels_and_splits
    y_train, y_val, y_test = ensure_labels_and_splits(spec.artifact_root)
    y_train = _maybe_subsample(y_train, spec.sample_train)
    y_val = _maybe_subsample(y_val, spec.sample_val)
    y_test = _maybe_subsample(y_test, spec.sample_test)
    logger.info(
        "labels: train=%d (pos %d) val=%d (pos %d) test=%d (pos %d)",
        len(y_train), int(y_train.sum()),
        len(y_val), int(y_val.sum()),
        len(y_test), int(y_test.sum()),
    )

    X_train, X_val, X_test, feats_source = _load_features(spec)
    X_train = _maybe_subsample(X_train, spec.sample_train)
    X_val = _maybe_subsample(X_val, spec.sample_val)
    X_test = _maybe_subsample(X_test, spec.sample_test)
    logger.info("features %s shapes: train=%s val=%s test=%s",
                feats_source, X_train.shape, X_val.shape, X_test.shape)

    # ---- Build quantum kernel via transfer kernel
    logger.info("Building quantum (transfer) kernel at n=%d, alpha=%g", spec.quantum_n, spec.quantum_alpha)
    qcfg = TransferKernelConfig(
        n_qubits=spec.quantum_n,
        alpha=spec.quantum_alpha,
        interaction=spec.quantum_interaction,
        topology="linear",
        reps=1,
    )
    t0 = time.time()
    K_q_train = build_train_transfer_kernel(X_train, qcfg, block_size=spec.block_size)
    K_q_val = build_transfer_kernel(X_val, X_train, qcfg, symmetric=False, block_size=spec.block_size)
    K_q_test = build_transfer_kernel(X_test, X_train, qcfg, symmetric=False, block_size=spec.block_size)
    quantum_kernel_seconds = time.time() - t0
    logger.info("Quantum kernels built in %.2fs", quantum_kernel_seconds)

    K_q_train_norm, K_q_val_norm = normalize_kernel_pair(K_q_train, K_q_val)
    _, K_q_test_norm = normalize_kernel_pair(K_q_train, K_q_test)
    quantum_align = kernel_summary(K_q_train_norm, y_train).kernel_target_alignment
    logger.info("Quantum kernel target alignment (normalised): %.4f", quantum_align)

    # ---- Pre-compute RBF kernels for each rbf_gamma
    results: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    lambda_curve: list[dict[str, Any]] = []

    class_weights = [None]
    if spec.include_balanced:
        class_weights.append("balanced")

    n_features = X_train.shape[1]
    sweep_t0 = time.time()

    for rbf_gamma in spec.rbf_gammas:
        gamma_value = (1.0 / n_features) if rbf_gamma == "auto" else float(rbf_gamma)
        rbf_label = "auto" if rbf_gamma == "auto" else f"{gamma_value:g}"
        logger.info("Building RBF kernel at gamma=%s (%g)", rbf_label, gamma_value)
        K_r_train = rbf_kernel(X_train, X_train, gamma=gamma_value)
        K_r_val = rbf_kernel(X_val, X_train, gamma=gamma_value)
        K_r_test = rbf_kernel(X_test, X_train, gamma=gamma_value)
        K_r_train_norm, K_r_val_norm = normalize_kernel_pair(K_r_train, K_r_val)
        _, K_r_test_norm = normalize_kernel_pair(K_r_train, K_r_test)
        rbf_align = kernel_summary(K_r_train_norm, y_train).kernel_target_alignment
        logger.info("RBF gamma=%s kernel alignment (normalised): %.4f", rbf_label, rbf_align)

        for lam in spec.lambdas:
            K_h_train = build_hybrid_kernel(K_q_train_norm, K_r_train_norm, lam)
            K_h_val = build_hybrid_kernel(K_q_val_norm, K_r_val_norm, lam)
            K_h_test = build_hybrid_kernel(K_q_test_norm, K_r_test_norm, lam)
            is_psd, min_eig = verify_psd(K_h_train, tolerance=1e-7)
            hybrid_summary = kernel_summary(K_h_train, y_train)
            if not is_psd:
                logger.warning(
                    "Hybrid not PSD at rbf_gamma=%s lambda=%g (min_eig=%.3e); SVC may struggle",
                    rbf_label, lam, min_eig,
                )

            diag_row = {
                "stage": STAGE_TAG,
                "rbf_gamma": rbf_label,
                "lambda_weight": lam,
                "hybrid_min_eigenvalue": min_eig,
                **hybrid_summary.to_dict(),
            }
            diagnostics.append(diag_row)

            for C, cw in product(spec.C_list, class_weights):
                cw_tag = "none" if cw is None else cw
                fit_t0 = time.time()
                svc = SVC(kernel="precomputed", C=C, class_weight=cw, cache_size=2048)
                svc.fit(K_h_train, y_train)
                fit_seconds = time.time() - fit_t0
                val_scores = svc.decision_function(K_h_val)
                test_scores = svc.decision_function(K_h_test)
                sv_fraction = float(len(svc.support_) / len(y_train))

                for target in spec.threshold_targets:
                    thr = find_threshold_for_target_recall(y_val, val_scores, target_recall=target)
                    vm = classification_metrics_at_threshold(y_val, val_scores, thr.threshold)
                    tm = classification_metrics_at_threshold(y_test, test_scores, thr.threshold)
                    row = {
                        "stage": STAGE_TAG,
                        "quantum_n": spec.quantum_n,
                        "quantum_alpha": spec.quantum_alpha,
                        "rbf_gamma": rbf_label,
                        "lambda_weight": lam,
                        "C": C,
                        "class_weight": cw_tag,
                        "threshold_target": target,
                        "threshold": thr.threshold,
                        "val_recall": vm["recall"],
                        "val_specificity": vm["specificity"],
                        "val_precision": vm["precision"],
                        "val_auc": vm["roc_auc"],
                        "val_auprc": vm["average_precision"],
                        "test_recall": tm["recall"],
                        "test_specificity": tm["specificity"],
                        "test_precision": tm["precision"],
                        "test_auc": tm["roc_auc"],
                        "test_auprc": tm["average_precision"],
                        "test_false_negatives": int(tm["fn"]),
                        "test_false_positives": int(tm["fp"]),
                        "support_vector_fraction": sv_fraction,
                        "hybrid_min_eigenvalue": min_eig,
                        "hybrid_is_psd": int(bool(is_psd)),
                        "quantum_kernel_alignment": quantum_align,
                        "rbf_kernel_alignment": rbf_align,
                        "hybrid_kernel_alignment": hybrid_summary.kernel_target_alignment,
                        "train_size": int(len(y_train)),
                        "val_size": int(len(y_val)),
                        "test_size": int(len(y_test)),
                        "runtime_seconds": fit_seconds,
                    }
                    results.append(row)
                    # Add to lambda curve (one row per (lambda, threshold_target, C, gamma))
                    lambda_curve.append({
                        "rbf_gamma": rbf_label,
                        "lambda_weight": lam,
                        "C": C,
                        "class_weight": cw_tag,
                        "threshold_target": target,
                        "val_specificity": vm["specificity"],
                        "val_recall": vm["recall"],
                        "val_auc": vm["roc_auc"],
                        "test_specificity": tm["specificity"],
                        "test_recall": tm["recall"],
                        "test_auc": tm["roc_auc"],
                    })
            logger.info(
                "[rbf_gamma=%s lambda=%g] kernels built, SVMs fit in batch",
                rbf_label, lam,
            )

    total_seconds = time.time() - sweep_t0
    results_path = spec.out_dir / "results.csv"
    diagnostics_path = spec.out_dir / "kernel_diagnostics.csv"
    ranked_path = spec.out_dir / "validation_ranked_results.csv"
    curve_path = spec.out_dir / "lambda_curve.csv"
    configs_path = spec.out_dir / "configs_expanded.json"

    _write_csv(results_path, RESULT_COLUMNS, results)
    _write_csv(diagnostics_path, DIAGNOSTICS_COLUMNS, diagnostics)
    df = pd.DataFrame(results)
    ranked = _rank_validation(df)
    ranked.to_csv(ranked_path, index=False)

    curve_df = pd.DataFrame(lambda_curve)
    curve_df.to_csv(curve_path, index=False)

    configs_summary = {
        "quantum_n": spec.quantum_n,
        "quantum_alpha": spec.quantum_alpha,
        "lambdas": spec.lambdas,
        "rbf_gammas": [str(g) for g in spec.rbf_gammas],
        "C_list": spec.C_list,
        "threshold_targets": spec.threshold_targets,
        "n_rows": len(results),
        "total_seconds": total_seconds,
    }
    configs_path.write_text(json.dumps(configs_summary, indent=2), encoding="utf-8")

    logger.info("wrote %d result rows in %.1fs", len(results), total_seconds)
    return {
        "results_path": str(results_path),
        "diagnostics_path": str(diagnostics_path),
        "ranked_path": str(ranked_path),
        "lambda_curve_path": str(curve_path),
        "configs_expanded_path": str(configs_path),
        "n_rows": len(results),
        "total_seconds": total_seconds,
    }


def main(argv: list[str] | None = None) -> int:
    spec = parse_args(argv)
    run(spec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
