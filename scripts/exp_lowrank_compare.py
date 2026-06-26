"""Low-rank approximation comparison (Prompt 6).

Compares low-rank kernel approximations (Nystrom, RPCholesky, Random Fourier
Features) for both the quantum transfer-matrix kernel and a classical RBF
baseline. Reports validation/test SVC performance at fixed sensitivity targets
plus Frobenius approximation error of the train kernel for each rank.

Selection rule: thresholds are tuned on validation only. Test metrics are
audit-only.

Outputs (under --save-dir):
  lowrank_results.csv            per (model, method, rank, target_sens) val+test
  performance_vs_rank.csv        compact (rank, val_spec, test_spec) per group
  approximation_error_vs_rank.csv  (model, method, rank, frobenius_error_rel)
  lowrank_summary.md             rank-at-which-method-reaches-95%-of-full per group
  configs_expanded.json          full run config
  logs/exp_lowrank_compare.log
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml
from sklearn.kernel_approximation import RBFSampler
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

from qsvc_pipeline.analysis.threshold_frontier import (
    confusion_at_threshold,
    frontier_table,
    select_threshold_for_sensitivity,
)
from qsvc_pipeline.experiments.feature_cache import (
    ensure_labels_and_splits,
    load_or_build_pca_features,
)
from qsvc_pipeline.lowrank.rpcholesky import (
    RPCholeskyConfig,
    nystrom_from_landmarks,
    rpcholesky_from_oracle,
)
from qsvc_pipeline.quantum.transfer_kernel import (
    TransferKernelConfig,
    build_train_transfer_kernel,
    build_transfer_kernel,
)

STAGE_TAG = "exp_lowrank_compare"

VALID_MODELS = ("quantum_transfer", "classical_rbf")
VALID_METHODS = ("nystrom", "rpcholesky", "rff")


RESULT_COLUMNS = [
    "stage",
    "model",
    "method",
    "rank",
    "target_sensitivity",
    "threshold",
    "val_sensitivity",
    "val_specificity",
    "val_precision",
    "val_npv",
    "val_screen_positive_rate",
    "val_auc",
    "val_ap",
    "test_sensitivity",
    "test_specificity",
    "test_precision",
    "test_npv",
    "test_screen_positive_rate",
    "test_auc",
    "test_ap",
    "test_fp",
    "test_fn",
    "approx_frobenius_error_rel",
    "support_vector_fraction",
    "train_size",
    "val_size",
    "test_size",
    "kernel_seconds",
    "approx_seconds",
    "svm_seconds",
]

PERF_COLUMNS = [
    "model",
    "method",
    "target_sensitivity",
    "rank",
    "val_specificity",
    "test_specificity",
]

ERROR_COLUMNS = [
    "model",
    "method",
    "rank",
    "frobenius_error_rel",
    "frobenius_error_abs",
    "trace_full",
]


@dataclass
class RunSpec:
    artifact_root: Path
    config_path: Path
    save_dir: Path
    models: list[str]
    methods: list[str]
    rank_grid: list[int]
    quantum_n: int
    quantum_alpha: float
    m: int
    target_sens: list[float]
    block_size: int
    seed: int
    scaling_range: tuple[float, float]
    upstream_features_root: Path | None
    C: float
    class_weight: str | None
    raw_argv: list[str] = field(default_factory=list)


def _load_config_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def parse_args(argv: list[str] | None = None) -> RunSpec:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/titan_run_6000"))
    parser.add_argument("--config", type=Path, default=Path("configs/titan_6000.yaml"))
    parser.add_argument("--models", nargs="+", choices=list(VALID_MODELS),
                        default=list(VALID_MODELS))
    parser.add_argument("--methods", nargs="+", choices=list(VALID_METHODS),
                        default=["nystrom", "rff"])
    parser.add_argument("--rank-grid", nargs="+", type=int,
                        default=[32, 64, 128, 256, 512, 1024])
    parser.add_argument("--quantum-n", type=int, default=24)
    parser.add_argument("--quantum-alpha", type=float, default=0.40)
    parser.add_argument("--m", type=int, default=3600,
                        help="Training subset size (cap). Use whole train set if >= len(train).")
    parser.add_argument("--target-sens", nargs="+", type=float,
                        default=[0.90, 0.92, 0.95, 0.97, 0.99])
    parser.add_argument("--save-dir", type=Path, default=Path("artifacts/exp_lowrank_compare"))
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--class-weight", type=str, default=None,
                        help="Pass 'balanced' for class balancing, omit/None for unweighted.")
    parser.add_argument("--upstream-features-root", type=Path,
                        default=Path("artifacts/stage_tn_highn/features"),
                        help="Where to look for cached features (per n).")
    args = parser.parse_args(argv)

    cfg = _load_config_yaml(args.config)
    sr_raw = cfg.get("compression", {}).get("scaler_range", [-np.pi, np.pi])
    scaling_range = (float(sr_raw[0]), float(sr_raw[1]))
    seed = int(cfg.get("project", {}).get("seed", 42))

    cw = args.class_weight
    if cw is not None and str(cw).strip().lower() in {"", "none", "null"}:
        cw = None

    return RunSpec(
        artifact_root=args.artifact_root.resolve(),
        config_path=args.config.resolve(),
        save_dir=args.save_dir.resolve(),
        models=list(args.models),
        methods=list(args.methods),
        rank_grid=list(args.rank_grid),
        quantum_n=int(args.quantum_n),
        quantum_alpha=float(args.quantum_alpha),
        m=int(args.m),
        target_sens=list(args.target_sens),
        block_size=int(args.block_size),
        seed=seed,
        scaling_range=scaling_range,
        upstream_features_root=args.upstream_features_root.resolve() if args.upstream_features_root else None,
        C=float(args.C),
        class_weight=cw,
        raw_argv=list(argv) if argv is not None else sys.argv[1:],
    )


def _setup_logging(save_dir: Path) -> logging.Logger:
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "logs").mkdir(exist_ok=True)
    logger = logging.getLogger("exp_lowrank_compare")
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fh = logging.FileHandler(save_dir / "logs" / "exp_lowrank_compare.log",
                             mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(sh)
    return logger


def _load_features_for_n(spec: RunSpec, n: int, logger: logging.Logger):
    """Try upstream cache first; fall back to load_or_build."""
    if spec.upstream_features_root is not None:
        candidate = spec.upstream_features_root / f"n_{n}"
        needed = ["X_train.npy", "X_val.npy", "X_test.npy"]
        if all((candidate / fn).exists() for fn in needed):
            logger.info("[features n=%d] upstream cache hit: %s", n, candidate)
            return (
                np.load(candidate / "X_train.npy"),
                np.load(candidate / "X_val.npy"),
                np.load(candidate / "X_test.npy"),
                "upstream",
            )
        logger.info("[features n=%d] upstream cache miss at %s — falling back", n, candidate)
    bundle = load_or_build_pca_features(
        artifact_root=spec.artifact_root,
        out_dir=spec.save_dir / "features" / f"n_{n}",
        n_components=n,
        scaling_range=spec.scaling_range,
        random_state=spec.seed,
    )
    return bundle.X_train, bundle.X_val, bundle.X_test, bundle.source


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


def _quantum_kernel_fn(spec: RunSpec):
    """Return a callable kernel_fn(X_left, X_right, symmetric=False) for the quantum kernel."""
    tcfg = TransferKernelConfig(
        n_qubits=spec.quantum_n,
        alpha=spec.quantum_alpha,
        interaction="centered_product",
        topology="linear",
        reps=1,
    )

    def kernel_fn(X_left, X_right, symmetric=False):
        if symmetric:
            return build_train_transfer_kernel(X_left, tcfg, block_size=spec.block_size)
        return build_transfer_kernel(X_left, X_right, tcfg,
                                      symmetric=False, block_size=spec.block_size)

    return kernel_fn, tcfg


def _classical_rbf_fn(X_train_full: np.ndarray) -> Callable:
    gamma = 1.0 / max(1, X_train_full.shape[1])

    def kernel_fn(X_left, X_right, symmetric=False):
        return rbf_kernel(X_left, X_right, gamma=gamma)

    return kernel_fn, gamma


def _build_nystrom_phi(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    kernel_fn: Callable,
    rank: int,
    rng: np.random.Generator,
    logger: logging.Logger,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Build Phi_train, Phi_val, Phi_test via Nystrom with random landmarks."""
    n_train = X_train.shape[0]
    m = min(rank, n_train)
    idx = rng.choice(n_train, size=m, replace=False)
    idx.sort()
    landmarks = X_train[idx]

    t0 = time.time()
    K_mm = kernel_fn(landmarks, landmarks, symmetric=True if m == landmarks.shape[0] else False)
    K_mm = (K_mm + K_mm.T) * 0.5
    K_train_m = kernel_fn(X_train, landmarks, symmetric=False)
    K_val_m = kernel_fn(X_val, landmarks, symmetric=False)
    K_test_m = kernel_fn(X_test, landmarks, symmetric=False)

    S = (K_mm + K_mm.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(S)
    keep = eigvals > 1e-8
    if not np.any(keep):
        raise ValueError(f"Nystrom landmarks degenerate at rank={rank}")
    inv_sqrt = eigvecs[:, keep] @ np.diag(1.0 / np.sqrt(eigvals[keep]))
    Phi_train = K_train_m @ inv_sqrt
    Phi_val = K_val_m @ inv_sqrt
    Phi_test = K_test_m @ inv_sqrt
    approx_seconds = time.time() - t0

    info = {
        "landmarks_kept": int(np.sum(keep)),
        "landmarks_requested": int(m),
        "approx_seconds": float(approx_seconds),
    }
    logger.info("  nystrom rank=%d landmarks=%d kept=%d in %.2fs",
                rank, m, int(np.sum(keep)), approx_seconds)
    return Phi_train, Phi_val, Phi_test, info


def _build_rpcholesky_phi(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    K_train_full: np.ndarray,
    kernel_fn: Callable,
    rank: int,
    seed: int,
    logger: logging.Logger,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Build Phi via RPCholesky using K_train_full as the entry oracle.

    The pivots define landmarks; out-of-sample mapping uses
    Phi_out = K(X_out, X_pivots) @ inv(K(X_pivots, X_pivots))^{1/2} computed via L[pivots].
    """
    n_train = K_train_full.shape[0]
    diag = np.diag(K_train_full).copy()
    entry_fn = lambda i, j: float(K_train_full[i, j])

    t0 = time.time()
    out = rpcholesky_from_oracle(
        n_train, diag, entry_fn,
        RPCholeskyConfig(rank=min(rank, n_train), random_state=seed, jitter=1e-12),
    )
    L = out["L"]                       # (n_train, k)
    pivots = out["pivots"]             # (k,)
    k = L.shape[1]
    # The RPCholesky factor L satisfies K_train ~ L L^T. For out-of-sample mapping
    # use the standard Nystrom-from-pivots formula on the same pivot set:
    #   Phi_train = L  (by construction K_train ~ L L^T on training indices)
    #   Phi_out   = K(X_out, X_pivots) @ inv_sqrt(K(X_pivots, X_pivots))
    landmarks = X_train[pivots]
    K_mm = kernel_fn(landmarks, landmarks, symmetric=False)
    K_mm = (K_mm + K_mm.T) * 0.5
    eigvals, eigvecs = np.linalg.eigh(K_mm)
    keep = eigvals > 1e-8
    if not np.any(keep):
        raise ValueError(f"RPCholesky pivots degenerate at rank={rank}")
    inv_sqrt = eigvecs[:, keep] @ np.diag(1.0 / np.sqrt(eigvals[keep]))

    K_val_m = kernel_fn(X_val, landmarks, symmetric=False)
    K_test_m = kernel_fn(X_test, landmarks, symmetric=False)
    Phi_val = K_val_m @ inv_sqrt
    Phi_test = K_test_m @ inv_sqrt
    Phi_train = L  # for the training Gram, L @ L.T is the approximation by construction
    approx_seconds = time.time() - t0
    info = {
        "rank_obtained": int(k),
        "rank_requested": int(rank),
        "approx_seconds": float(approx_seconds),
        "residual_trace": float(out["residual_trace"]),
        "pivots_kept": int(np.sum(keep)),
    }
    logger.info("  rpcholesky rank=%d obtained=%d residual_trace=%.4g in %.2fs",
                rank, k, out["residual_trace"], approx_seconds)
    return Phi_train, Phi_val, Phi_test, info


def _build_rff_phi(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    gamma: float,
    rank: int,
    seed: int,
    logger: logging.Logger,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    t0 = time.time()
    sampler = RBFSampler(gamma=gamma, n_components=rank, random_state=seed)
    Phi_train = sampler.fit_transform(X_train)
    Phi_val = sampler.transform(X_val)
    Phi_test = sampler.transform(X_test)
    approx_seconds = time.time() - t0
    info = {
        "gamma": float(gamma),
        "n_components": int(rank),
        "approx_seconds": float(approx_seconds),
    }
    logger.info("  rff rank=%d gamma=%.4g in %.2fs", rank, gamma, approx_seconds)
    return Phi_train, Phi_val, Phi_test, info


def _fit_svc_from_phi(
    Phi_train: np.ndarray,
    Phi_val: np.ndarray,
    Phi_test: np.ndarray,
    y_train: np.ndarray,
    C: float,
    class_weight: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Compute precomputed Grams from Phi's and fit SVC. Returns scores + timing + sv fraction."""
    t0 = time.time()
    K_tr = Phi_train @ Phi_train.T
    K_tr = (K_tr + K_tr.T) * 0.5
    K_val = Phi_val @ Phi_train.T
    K_test = Phi_test @ Phi_train.T
    svc = SVC(kernel="precomputed", C=C, class_weight=class_weight, cache_size=2048)
    svc.fit(K_tr, y_train)
    val_scores = svc.decision_function(K_val)
    test_scores = svc.decision_function(K_test)
    svm_seconds = time.time() - t0
    sv_fraction = float(len(svc.support_) / max(1, len(y_train)))
    return val_scores, test_scores, K_tr, svm_seconds, sv_fraction


def _relative_frobenius_error(K_full: np.ndarray, K_approx: np.ndarray) -> tuple[float, float, float]:
    diff = K_full - K_approx
    err_abs = float(np.linalg.norm(diff, ord="fro"))
    denom = float(np.linalg.norm(K_full, ord="fro"))
    rel = err_abs / denom if denom > 0 else float("nan")
    return rel, err_abs, denom


def _subset_train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    m: int,
    seed: int,
    logger: logging.Logger,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = X_train.shape[0]
    if m >= n:
        return X_train, y_train, np.arange(n)
    rng = np.random.default_rng(seed)
    # stratified random subsample to preserve class balance
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    frac = m / n
    n_pos = max(1, int(round(len(pos_idx) * frac)))
    n_neg = max(1, m - n_pos)
    if n_neg > len(neg_idx):
        n_neg = len(neg_idx)
        n_pos = m - n_neg
    pos_pick = rng.choice(pos_idx, size=n_pos, replace=False)
    neg_pick = rng.choice(neg_idx, size=n_neg, replace=False)
    idx = np.sort(np.concatenate([pos_pick, neg_pick]))
    logger.info("subsampling train: %d -> %d (pos %d, neg %d)", n, len(idx), n_pos, n_neg)
    return X_train[idx], y_train[idx], idx


def _gather_metrics(
    sel: dict,
    y_val: np.ndarray, val_scores: np.ndarray,
    y_test: np.ndarray, test_scores: np.ndarray,
) -> tuple[dict, dict, float, float, float, float]:
    test_metrics = confusion_at_threshold(y_test, test_scores, sel["threshold"])
    try:
        val_auc = float(roc_auc_score(y_val, val_scores))
        val_ap = float(average_precision_score(y_val, val_scores))
        test_auc = float(roc_auc_score(y_test, test_scores))
        test_ap = float(average_precision_score(y_test, test_scores))
    except Exception:
        val_auc = val_ap = test_auc = test_ap = float("nan")
    return sel, test_metrics, val_auc, val_ap, test_auc, test_ap


def run(spec: RunSpec) -> dict:
    logger = _setup_logging(spec.save_dir)
    logger.info("Starting %s | argv=%s", STAGE_TAG, spec.raw_argv)
    logger.info("models=%s methods=%s rank_grid=%s n=%d alpha=%g m=%d",
                spec.models, spec.methods, spec.rank_grid,
                spec.quantum_n, spec.quantum_alpha, spec.m)

    y_train_all, y_val_all, y_test_all = ensure_labels_and_splits(spec.artifact_root)
    logger.info("labels: train=%d (pos %d) val=%d (pos %d) test=%d (pos %d)",
                len(y_train_all), int(y_train_all.sum()),
                len(y_val_all), int(y_val_all.sum()),
                len(y_test_all), int(y_test_all.sum()))

    # rff only applies to RBF
    if "rff" in spec.methods and "classical_rbf" not in spec.models:
        logger.info("rff requested but no classical_rbf model; rff will be skipped")

    X_train_full, X_val, X_test, src = _load_features_for_n(spec, spec.quantum_n, logger)
    logger.info("[features n=%d] source=%s shapes train=%s val=%s test=%s",
                spec.quantum_n, src, X_train_full.shape, X_val.shape, X_test.shape)

    if len(y_train_all) != X_train_full.shape[0]:
        raise ValueError(
            f"label/feature length mismatch: y_train={len(y_train_all)} X_train={X_train_full.shape[0]}"
        )

    # Subsample training (stratified) to spec.m if smaller than full train
    X_train, y_train, train_idx = _subset_train(
        X_train_full, y_train_all, spec.m, spec.seed, logger,
    )
    n_train = X_train.shape[0]

    results: list[dict[str, Any]] = []
    perf_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    configs_expanded: list[dict[str, Any]] = []
    full_perf_cache: dict[tuple[str, float], dict[str, float]] = {}

    for model in spec.models:
        logger.info("=== model=%s ===", model)
        if model == "quantum_transfer":
            kernel_fn, _tcfg = _quantum_kernel_fn(spec)
            kernel_meta = {"interaction": "centered_product",
                           "n_qubits": spec.quantum_n,
                           "alpha": spec.quantum_alpha}
        elif model == "classical_rbf":
            kernel_fn, gamma = _classical_rbf_fn(X_train)
            kernel_meta = {"kernel": "rbf", "gamma": gamma}
        else:
            raise ValueError(f"unknown model: {model}")

        # Compute the full reference kernel (also serves as the rpcholesky oracle source).
        t0 = time.time()
        K_train_full = kernel_fn(X_train, X_train, symmetric=True)
        K_train_full = (K_train_full + K_train_full.T) * 0.5
        K_val_full = kernel_fn(X_val, X_train, symmetric=False)
        K_test_full = kernel_fn(X_test, X_train, symmetric=False)
        kernel_seconds = time.time() - t0
        logger.info("[%s] full kernels built in %.2fs (m=%d)", model, kernel_seconds, n_train)

        # Reference: train SVC on the full K, compute validation-only-selected metrics
        t_full = time.time()
        svc_full = SVC(kernel="precomputed", C=spec.C, class_weight=spec.class_weight, cache_size=2048)
        svc_full.fit(K_train_full, y_train)
        val_scores_full = svc_full.decision_function(K_val_full)
        test_scores_full = svc_full.decision_function(K_test_full)
        svm_seconds_full = time.time() - t_full
        sv_fraction_full = float(len(svc_full.support_) / max(1, n_train))
        vf_full = frontier_table(y_val_all, val_scores_full)
        for target in spec.target_sens:
            sel_full = select_threshold_for_sensitivity(vf_full, target)
            if sel_full is None:
                full_perf_cache[(model, target)] = {"val_specificity": float("nan"),
                                                    "test_specificity": float("nan")}
                logger.info("[%s full] target=%.3f: infeasible on validation", model, target)
                continue
            tm_full = confusion_at_threshold(y_test_all, test_scores_full, sel_full["threshold"])
            full_perf_cache[(model, target)] = {
                "val_specificity": float(sel_full["specificity"]),
                "test_specificity": float(tm_full["specificity"]),
            }
            logger.info("[%s full] target=%.3f val_spec=%.4f test_spec=%.4f svf=%.3f",
                        model, target, sel_full["specificity"], tm_full["specificity"],
                        sv_fraction_full)
            # write a "full" reference row (rank = full)
            try:
                val_auc = float(roc_auc_score(y_val_all, val_scores_full))
                val_ap = float(average_precision_score(y_val_all, val_scores_full))
                test_auc = float(roc_auc_score(y_test_all, test_scores_full))
                test_ap = float(average_precision_score(y_test_all, test_scores_full))
            except Exception:
                val_auc = val_ap = test_auc = test_ap = float("nan")
            results.append({
                "stage": STAGE_TAG,
                "model": model,
                "method": "full",
                "rank": int(n_train),
                "target_sensitivity": float(target),
                "threshold": float(sel_full["threshold"]),
                "val_sensitivity": sel_full["sensitivity"],
                "val_specificity": sel_full["specificity"],
                "val_precision": sel_full["precision"],
                "val_npv": sel_full["npv"],
                "val_screen_positive_rate": sel_full["screen_positive_rate"],
                "val_auc": val_auc,
                "val_ap": val_ap,
                "test_sensitivity": tm_full["sensitivity"],
                "test_specificity": tm_full["specificity"],
                "test_precision": tm_full["precision"],
                "test_npv": tm_full["npv"],
                "test_screen_positive_rate": tm_full["screen_positive_rate"],
                "test_auc": test_auc,
                "test_ap": test_ap,
                "test_fp": tm_full["fp"],
                "test_fn": tm_full["fn"],
                "approx_frobenius_error_rel": 0.0,
                "support_vector_fraction": sv_fraction_full,
                "train_size": n_train,
                "val_size": int(len(y_val_all)),
                "test_size": int(len(y_test_all)),
                "kernel_seconds": kernel_seconds,
                "approx_seconds": 0.0,
                "svm_seconds": svm_seconds_full,
            })
            perf_rows.append({
                "model": model,
                "method": "full",
                "target_sensitivity": float(target),
                "rank": int(n_train),
                "val_specificity": float(sel_full["specificity"]),
                "test_specificity": float(tm_full["specificity"]),
            })

        configs_expanded.append({
            "model": model,
            "kernel_meta": kernel_meta,
            "train_size": n_train,
            "val_size": int(len(y_val_all)),
            "test_size": int(len(y_test_all)),
            "kernel_seconds_full": kernel_seconds,
            "svm_seconds_full": svm_seconds_full,
            "sv_fraction_full": sv_fraction_full,
        })

        # Track frobenius error of full kernel norm for normalization
        full_fro = float(np.linalg.norm(K_train_full, ord="fro"))

        # Iterate methods x ranks
        for method in spec.methods:
            if method == "rff" and model != "classical_rbf":
                continue
            rng = np.random.default_rng(spec.seed + hash((model, method)) % (2**31 - 1))
            for rank in spec.rank_grid:
                if rank > n_train:
                    logger.info("[%s %s] rank=%d > n_train=%d; skip",
                                model, method, rank, n_train)
                    continue
                logger.info("[%s %s rank=%d] building approximation", model, method, rank)
                try:
                    if method == "nystrom":
                        Phi_tr, Phi_val, Phi_test, info = _build_nystrom_phi(
                            X_train, X_val, X_test, kernel_fn, rank, rng, logger,
                        )
                    elif method == "rpcholesky":
                        Phi_tr, Phi_val, Phi_test, info = _build_rpcholesky_phi(
                            X_train, X_val, X_test, K_train_full, kernel_fn,
                            rank, spec.seed + rank, logger,
                        )
                    elif method == "rff":
                        Phi_tr, Phi_val, Phi_test, info = _build_rff_phi(
                            X_train, X_val, X_test,
                            gamma=1.0 / max(1, X_train.shape[1]),
                            rank=rank, seed=spec.seed + rank, logger=logger,
                        )
                    else:
                        raise ValueError(f"unknown method {method!r}")
                except Exception as exc:
                    logger.warning("[%s %s rank=%d] approximation failed: %s",
                                   model, method, rank, exc)
                    continue

                K_train_approx = Phi_tr @ Phi_tr.T
                rel_err, abs_err, _ = _relative_frobenius_error(K_train_full, K_train_approx)
                error_rows.append({
                    "model": model,
                    "method": method,
                    "rank": int(rank),
                    "frobenius_error_rel": float(rel_err),
                    "frobenius_error_abs": float(abs_err),
                    "trace_full": full_fro,
                })

                # Fit SVC on Phi-derived precomputed Gram
                try:
                    val_scores, test_scores, _Kapprox, svm_seconds, sv_fraction = (
                        _fit_svc_from_phi(
                            Phi_tr, Phi_val, Phi_test, y_train,
                            spec.C, spec.class_weight,
                        )
                    )
                except Exception as exc:
                    logger.warning("[%s %s rank=%d] SVC fit failed: %s",
                                   model, method, rank, exc)
                    continue

                vf = frontier_table(y_val_all, val_scores)
                for target in spec.target_sens:
                    cfg_row = {
                        "stage": STAGE_TAG,
                        "model": model,
                        "method": method,
                        "rank": int(rank),
                        "target_sensitivity": float(target),
                    }
                    configs_expanded.append({**cfg_row, "approx_info": info})

                    sel = select_threshold_for_sensitivity(vf, target)
                    if sel is None:
                        logger.info("  target=%.3f infeasible on validation", target)
                        continue
                    sel_out, tm, val_auc, val_ap, test_auc, test_ap = _gather_metrics(
                        sel, y_val_all, val_scores, y_test_all, test_scores,
                    )
                    row = {
                        **cfg_row,
                        "threshold": float(sel_out["threshold"]),
                        "val_sensitivity": sel_out["sensitivity"],
                        "val_specificity": sel_out["specificity"],
                        "val_precision": sel_out["precision"],
                        "val_npv": sel_out["npv"],
                        "val_screen_positive_rate": sel_out["screen_positive_rate"],
                        "val_auc": val_auc,
                        "val_ap": val_ap,
                        "test_sensitivity": tm["sensitivity"],
                        "test_specificity": tm["specificity"],
                        "test_precision": tm["precision"],
                        "test_npv": tm["npv"],
                        "test_screen_positive_rate": tm["screen_positive_rate"],
                        "test_auc": test_auc,
                        "test_ap": test_ap,
                        "test_fp": tm["fp"],
                        "test_fn": tm["fn"],
                        "approx_frobenius_error_rel": float(rel_err),
                        "support_vector_fraction": sv_fraction,
                        "train_size": n_train,
                        "val_size": int(len(y_val_all)),
                        "test_size": int(len(y_test_all)),
                        "kernel_seconds": kernel_seconds,
                        "approx_seconds": float(info.get("approx_seconds", 0.0)),
                        "svm_seconds": svm_seconds,
                    }
                    results.append(row)
                    perf_rows.append({
                        "model": model,
                        "method": method,
                        "target_sensitivity": float(target),
                        "rank": int(rank),
                        "val_specificity": float(sel_out["specificity"]),
                        "test_specificity": float(tm["specificity"]),
                    })

                # free memory
                del Phi_tr, Phi_val, Phi_test, K_train_approx

        del K_train_full, K_val_full, K_test_full

    # write outputs
    save_dir = spec.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    results_path = save_dir / "lowrank_results.csv"
    perf_path = save_dir / "performance_vs_rank.csv"
    err_path = save_dir / "approximation_error_vs_rank.csv"
    summary_md = save_dir / "lowrank_summary.md"
    configs_path = save_dir / "configs_expanded.json"

    _write_csv(results_path, RESULT_COLUMNS, results)
    _write_csv(perf_path, PERF_COLUMNS, perf_rows)
    _write_csv(err_path, ERROR_COLUMNS, error_rows)

    # Markdown summary: smallest rank at which each (model, method, target) reaches
    # >= 95% of the full-kernel val_specificity for that (model, target).
    lines = ["# Low-rank approximation summary", ""]
    lines.append(f"- argv: `{' '.join(spec.raw_argv)}`")
    lines.append(f"- models: {spec.models}")
    lines.append(f"- methods: {spec.methods}")
    lines.append(f"- rank grid: {spec.rank_grid}")
    lines.append(f"- train m: {n_train}")
    lines.append("")
    lines.append("## Full-kernel reference (val_specificity at each target)")
    lines.append("")
    lines.append("| model | target | val_spec_full | test_spec_full |")
    lines.append("| --- | --- | --- | --- |")
    for (model, target), full in sorted(full_perf_cache.items()):
        lines.append(f"| {model} | {target:.3f} | {full['val_specificity']:.4f} | {full['test_specificity']:.4f} |")
    lines.append("")
    lines.append("## Smallest rank at which each method reaches >=95% of full val_specificity")
    lines.append("")
    lines.append("| model | method | target | rank* | val_spec | val_spec_full | ratio |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    perf_df = pd.DataFrame(perf_rows)
    if not perf_df.empty:
        for model in spec.models:
            for method in spec.methods:
                if method == "rff" and model != "classical_rbf":
                    continue
                for target in spec.target_sens:
                    full = full_perf_cache.get((model, target))
                    if full is None or not np.isfinite(full["val_specificity"]) or full["val_specificity"] <= 0:
                        continue
                    sub = perf_df[
                        (perf_df["model"] == model)
                        & (perf_df["method"] == method)
                        & (perf_df["target_sensitivity"] == target)
                    ].sort_values("rank")
                    target_val = 0.95 * full["val_specificity"]
                    hits = sub[sub["val_specificity"] >= target_val]
                    if hits.empty:
                        lines.append(
                            f"| {model} | {method} | {target:.3f} | none | - | {full['val_specificity']:.4f} | - |"
                        )
                    else:
                        first = hits.iloc[0]
                        ratio = first["val_specificity"] / full["val_specificity"]
                        lines.append(
                            f"| {model} | {method} | {target:.3f} | {int(first['rank'])} | "
                            f"{first['val_specificity']:.4f} | {full['val_specificity']:.4f} | {ratio:.3f} |"
                        )
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    configs_path.write_text(
        json.dumps(
            {
                "argv": spec.raw_argv,
                "config_path": str(spec.config_path),
                "artifact_root": str(spec.artifact_root),
                "save_dir": str(spec.save_dir),
                "models": spec.models,
                "methods": spec.methods,
                "rank_grid": spec.rank_grid,
                "quantum_n": spec.quantum_n,
                "quantum_alpha": spec.quantum_alpha,
                "m": spec.m,
                "target_sens": spec.target_sens,
                "C": spec.C,
                "class_weight": spec.class_weight,
                "scaling_range": list(spec.scaling_range),
                "seed": spec.seed,
                "n_train_used": int(n_train),
                "rows": configs_expanded,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    logger.info("wrote %d result rows -> %s", len(results), results_path)
    logger.info("wrote %d perf rows -> %s", len(perf_rows), perf_path)
    logger.info("wrote %d error rows -> %s", len(error_rows), err_path)
    logger.info("wrote summary -> %s", summary_md)
    return {
        "n_results": len(results),
        "n_perf_rows": len(perf_rows),
        "n_error_rows": len(error_rows),
        "save_dir": str(save_dir),
    }


def main(argv: list[str] | None = None) -> int:
    spec = parse_args(argv)
    run(spec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
