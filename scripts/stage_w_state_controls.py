"""Stage W State Controls — sweep of W-subspace and CSS sector-probability kernels.

Control branch only. Not a replacement for the centered_product QSVC.

For each (n, feature_transform):
  fit PCA (and optional whitening) on training embeddings only;
  apply DCT-II (axis=1, ortho) for `dct_*` transforms;
  fit MinMaxScaler on training only -> scale all splits to [-pi, pi].

For each (kernel_type, beta, gamma, lambda_bound):
  build the W-state train / val / test kernels;
  fit SVC(precomputed) for each C in C-list;
  tune threshold on validation only.

Outputs (see module docstring of stage_tn_highn for the analogue layout):
  results.csv, css_diagnostics.csv, kernel_diagnostics.csv,
  validation_ranked_results.csv, configs_expanded.json,
  synthetic_css_validation.json, logs/stage_w_state_controls.log,
  scores/, features/n_{n}_{transform}/.

Selection uses validation specificity / val_recall / val_auc / sector_centroid_distance /
support_vector_fraction only.  Test metrics are reported but never used to rank.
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

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.fft import dct
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from qsvc_pipeline.experiments.feature_cache import (
    ensure_labels_and_splits,
)
from qsvc_pipeline.metrics import classification_metrics_at_threshold
from qsvc_pipeline.quantum.w_state_kernel import (
    WStateKernelConfig,
    build_w_state_kernel,
    compute_css_diagnostics,
    css_sector_probabilities,
)
from qsvc_pipeline.threshold import find_threshold_for_target_recall

STAGE_TAG = "w_state_controls"

RESULT_COLUMNS = [
    "stage",
    "n_components",
    "kernel_type",
    "feature_transform",
    "beta",
    "gamma",
    "lambda_bound",
    "C",
    "class_weight",
    "topology",
    "scaling_range",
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
    "sector_entropy_mean",
    "max_sector_probability_mean",
    "sector_centroid_distance",
    "kernel_alignment",
    "delta_K",
    "same_class_mean",
    "opposite_class_mean",
    "offdiag_mean",
    "offdiag_std",
    "min_eigenvalue",
    "effective_rank",
    "train_size",
    "val_size",
    "test_size",
    "runtime_seconds",
    "artifact_paths",
]

CSS_DIAGNOSTICS_COLUMNS = [
    "stage",
    "n_components",
    "kernel_type",
    "feature_transform",
    "beta",
    "gamma",
    "lambda_bound",
    "sector_entropy_mean",
    "sector_entropy_std",
    "max_sector_probability_mean",
    "max_sector_probability_std",
    "dominant_sector_label_agreement",
    "sector_centroid_distance",
    "centroid_positive",
    "centroid_negative",
]

KERNEL_DIAGNOSTICS_COLUMNS = [
    "stage",
    "n_components",
    "kernel_type",
    "feature_transform",
    "beta",
    "gamma",
    "lambda_bound",
    "topology",
    "kernel_seconds",
    "offdiag_mean",
    "offdiag_std",
    "diagonal_mean",
    "min_eigenvalue",
    "effective_rank",
    "spectral_decay",
    "same_class_mean",
    "opposite_class_mean",
    "delta_K",
    "kernel_alignment",
    "nn_label_agreement",
]

VALIDATION_SORT_KEYS = [
    ("threshold_target", True),
    ("val_specificity", False),
    ("val_recall", False),
    ("val_auc", False),
    ("sector_centroid_distance", False),
    ("support_vector_fraction", True),
]


@dataclass
class RunSpec:
    artifact_root: Path
    config_path: Path
    out_dir: Path
    n_list: list[int]
    kernel_types: list[str]
    feature_transforms: list[str]
    betas: list[float]
    gammas: list[float]
    lambda_bounds: list[float]
    C_list: list[float]
    threshold_targets: list[float]
    n_jobs: int
    include_balanced: bool
    sample_train: int | None
    sample_val: int | None
    sample_test: int | None
    scaling_range: tuple[float, float]
    seed: int
    skip_synthetic: bool
    raw_argv: list[str] = field(default_factory=list)


def _parse_lambda(value: str) -> float:
    s = value.strip().lower()
    if s in {"inf", "+inf", "infinity"}:
        return float("inf")
    if s in {"-inf", "-infinity"}:
        return float("-inf")
    return float(value)


def _load_config_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def parse_args(argv: list[str] | None = None) -> RunSpec:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-list", type=int, nargs="+", default=[16, 20, 24, 32])
    parser.add_argument(
        "--kernel-types", nargs="+", default=["phase", "css_probability"],
        choices=["phase", "css_probability"],
    )
    parser.add_argument(
        "--feature-transforms", nargs="+",
        default=["raw_pca", "dct_pca", "whitened_pca", "dct_whitened_pca"],
        choices=["raw_pca", "dct_pca", "whitened_pca", "dct_whitened_pca"],
    )
    parser.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.25, 0.5])
    parser.add_argument("--gammas", type=float, nargs="+", default=[0.20, 0.30, 0.40])
    parser.add_argument("--lambda-bounds", type=_parse_lambda, nargs="+", default=[float("inf")])
    parser.add_argument("--C-list", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    parser.add_argument("--threshold-targets", type=float, nargs="+", default=[0.990, 0.995, 1.000])
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--include-balanced", action="store_true")
    parser.add_argument("--sample-train", type=int, default=None)
    parser.add_argument("--sample-val", type=int, default=None)
    parser.add_argument("--sample-test", type=int, default=None)
    parser.add_argument("--skip-synthetic", action="store_true",
                        help="Skip the bundled synthetic CSS validation step at the start.")
    args = parser.parse_args(argv)

    cfg = _load_config_yaml(args.config)
    sr_raw = cfg.get("compression", {}).get("scaler_range", [-np.pi, np.pi])
    scaling_range = (float(sr_raw[0]), float(sr_raw[1]))
    seed = int(cfg.get("project", {}).get("seed", 42))

    return RunSpec(
        artifact_root=args.artifact_root.resolve(),
        config_path=args.config.resolve(),
        out_dir=args.out.resolve(),
        n_list=list(args.n_list),
        kernel_types=list(args.kernel_types),
        feature_transforms=list(args.feature_transforms),
        betas=list(args.betas),
        gammas=list(args.gammas),
        lambda_bounds=list(args.lambda_bounds),
        C_list=list(args.C_list),
        threshold_targets=list(args.threshold_targets),
        n_jobs=int(args.n_jobs),
        include_balanced=bool(args.include_balanced),
        sample_train=args.sample_train,
        sample_val=args.sample_val,
        sample_test=args.sample_test,
        scaling_range=scaling_range,
        seed=seed,
        skip_synthetic=bool(args.skip_synthetic),
        raw_argv=list(argv) if argv is not None else sys.argv[1:],
    )


def _setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    logger = logging.getLogger("stage_w_state_controls")
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fh = logging.FileHandler(log_dir / "stage_w_state_controls.log", mode="w", encoding="utf-8")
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


def _load_raw_embeddings(artifact_root: Path):
    emb = artifact_root / "embeddings"
    needed = ["train.npy", "validation.npy", "test.npy"]
    missing = [name for name in needed if not (emb / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing raw embeddings under {emb}: {missing}")
    return (
        np.load(emb / "train.npy"),
        np.load(emb / "validation.npy"),
        np.load(emb / "test.npy"),
    )


def _prepare_features(
    artifact_root: Path,
    cache_dir: Path,
    n_components: int,
    feature_transform: str,
    scaling_range: tuple[float, float],
    seed: int,
):
    """Apply the requested PCA / whitening / DCT pipeline and cache outputs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "X_train": cache_dir / "X_train.npy",
        "X_val": cache_dir / "X_val.npy",
        "X_test": cache_dir / "X_test.npy",
        "pca": cache_dir / "pca.joblib",
        "scaler": cache_dir / "scaler.joblib",
        "info": cache_dir / "feature_info.json",
    }

    if all(p.exists() for p in paths.values()):
        X_train = np.load(paths["X_train"])
        if X_train.shape[1] == n_components:
            return (
                X_train,
                np.load(paths["X_val"]),
                np.load(paths["X_test"]),
                "cached",
                {k: str(v) for k, v in paths.items()},
            )

    raw_train, raw_val, raw_test = _load_raw_embeddings(artifact_root)
    pca_kwargs = {"n_components": n_components, "random_state": seed}
    if feature_transform in {"whitened_pca", "dct_whitened_pca"}:
        pca_kwargs["whiten"] = True
    pca = PCA(**pca_kwargs)
    train_red = pca.fit_transform(raw_train)
    val_red = pca.transform(raw_val)
    test_red = pca.transform(raw_test)

    if feature_transform in {"dct_pca", "dct_whitened_pca"}:
        train_red = dct(train_red, type=2, axis=1, norm="ortho")
        val_red = dct(val_red, type=2, axis=1, norm="ortho")
        test_red = dct(test_red, type=2, axis=1, norm="ortho")

    scaler = MinMaxScaler(feature_range=tuple(scaling_range))
    scaler.fit(train_red)
    X_train = scaler.transform(train_red).astype(np.float64, copy=False)
    X_val = scaler.transform(val_red).astype(np.float64, copy=False)
    X_test = scaler.transform(test_red).astype(np.float64, copy=False)

    np.save(paths["X_train"], X_train)
    np.save(paths["X_val"], X_val)
    np.save(paths["X_test"], X_test)
    joblib.dump(pca, paths["pca"])
    joblib.dump(scaler, paths["scaler"])
    info = {
        "feature_transform": feature_transform,
        "n_components": int(n_components),
        "scaling_range": list(scaling_range),
        "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum())
        if pca.explained_variance_ratio_ is not None else None,
    }
    Path(paths["info"]).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return X_train, X_val, X_test, "fit", {k: str(v) for k, v in paths.items()}


def _format_paths(d: dict) -> str:
    return json.dumps({k: (str(v) if v is not None else None) for k, v in d.items()})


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


def _embedded_synthetic_validation(out_path: Path, seed: int) -> dict:
    """Quick built-in synthetic CSS validation snapshot (n=16, noise=[0, 0.05, 0.1])."""
    from qsvc_pipeline.quantum.w_state_kernel import css_sector_probabilities

    n = 16
    cfg = WStateKernelConfig(
        n_components=n, beta=1.0, gamma=0.0, lambda_bound=float("inf"),
        kernel_type="css_probability",
    )
    rng = np.random.default_rng(seed)
    i_idx = np.arange(n, dtype=np.float64)
    out_rows = []
    for noise in (0.0, 0.05, 0.10):
        X_rows = []
        K_true = []
        for K in range(n):
            for _ in range(20):
                phase = 2 * np.pi * K * i_idx / n
                x = phase + rng.standard_normal(n) * noise
                X_rows.append(x)
                K_true.append(K)
        X = np.asarray(X_rows)
        K_true = np.asarray(K_true)
        p = css_sector_probabilities(X, cfg)
        dominant = np.argmax(p, axis=-1)
        accuracy = float(np.mean(dominant == K_true))
        out_rows.append({"n": n, "noise": noise, "dominant_accuracy": accuracy})
    payload = {"snapshot": out_rows}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run(spec: RunSpec) -> dict[str, Any]:
    logger = _setup_logging(spec.out_dir)
    logger.info("Starting stage_w_state_controls | argv=%s", spec.raw_argv)
    logger.info("artifact_root=%s", spec.artifact_root)
    logger.info("config_path=%s", spec.config_path)
    logger.info("out=%s", spec.out_dir)
    logger.info(
        "grid: n=%s kernels=%s transforms=%s betas=%s gammas=%s lambdas=%s C=%s targets=%s",
        spec.n_list, spec.kernel_types, spec.feature_transforms, spec.betas,
        spec.gammas, spec.lambda_bounds, spec.C_list, spec.threshold_targets,
    )
    logger.info("scaling_range=%s seed=%d", spec.scaling_range, spec.seed)

    features_root = spec.out_dir / "features"
    scores_dir = spec.out_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)

    if not spec.skip_synthetic:
        synth_path = spec.out_dir / "synthetic_css_validation.json"
        snap = _embedded_synthetic_validation(synth_path, spec.seed)
        logger.info("Synthetic CSS snapshot @ n=16: %s", snap)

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

    class_weights = [None]
    if spec.include_balanced:
        class_weights.append("balanced")

    results: list[dict[str, Any]] = []
    css_diag_rows: list[dict[str, Any]] = []
    kernel_diag_rows: list[dict[str, Any]] = []
    configs_expanded: list[dict[str, Any]] = []
    sweep_t0 = time.time()

    for n in spec.n_list:
        for transform in spec.feature_transforms:
            feat_dir = features_root / f"n_{n}_{transform}"
            X_train, X_val, X_test, src, feat_paths = _prepare_features(
                artifact_root=spec.artifact_root,
                cache_dir=feat_dir,
                n_components=n,
                feature_transform=transform,
                scaling_range=spec.scaling_range,
                seed=spec.seed,
            )
            X_train = _maybe_subsample(X_train, spec.sample_train)
            X_val = _maybe_subsample(X_val, spec.sample_val)
            X_test = _maybe_subsample(X_test, spec.sample_test)
            logger.info(
                "[n=%d transform=%s] features %s: train=%s val=%s test=%s",
                n, transform, src, X_train.shape, X_val.shape, X_test.shape,
            )

            for kt, beta, gamma, lam in product(
                spec.kernel_types, spec.betas, spec.gammas, spec.lambda_bounds
            ):
                cfg = WStateKernelConfig(
                    n_components=n,
                    beta=beta,
                    gamma=gamma,
                    lambda_bound=lam,
                    kernel_type=kt,
                    feature_transform=transform,
                    topology="ring",
                )
                kbuild_t0 = time.time()
                K_train = build_w_state_kernel(X_train, X_train, cfg)
                K_val = build_w_state_kernel(X_val, X_train, cfg)
                K_test = build_w_state_kernel(X_test, X_train, cfg)
                kernel_seconds = time.time() - kbuild_t0

                css_diag = compute_css_diagnostics(X_train, y_train, cfg, K=K_train)
                lam_tag = "inf" if not np.isfinite(lam) else f"{lam:.4f}"
                logger.info(
                    "[n=%d %s %s b=%.2f g=%.2f L=%s] kernel %.2fs  align=%.3f sep=%.4f "
                    "max_p_mean=%.3f sector_dist=%.3f",
                    n, transform, kt, beta, gamma, lam_tag, kernel_seconds,
                    css_diag["kernel_alignment"], css_diag["delta_K"],
                    css_diag["max_sector_probability_mean"],
                    css_diag["sector_centroid_distance"],
                )

                css_diag_rows.append(
                    {
                        "stage": STAGE_TAG,
                        "n_components": n,
                        "kernel_type": kt,
                        "feature_transform": transform,
                        "beta": beta,
                        "gamma": gamma,
                        "lambda_bound": lam,
                        "sector_entropy_mean": css_diag["sector_entropy_mean"],
                        "sector_entropy_std": css_diag["sector_entropy_std"],
                        "max_sector_probability_mean": css_diag["max_sector_probability_mean"],
                        "max_sector_probability_std": css_diag["max_sector_probability_std"],
                        "dominant_sector_label_agreement": css_diag["dominant_sector_label_agreement"],
                        "sector_centroid_distance": css_diag["sector_centroid_distance"],
                        "centroid_positive": css_diag["class_conditional_sector_centroids"]["positive"],
                        "centroid_negative": css_diag["class_conditional_sector_centroids"]["negative"],
                    }
                )

                # Full kernel summary for the kernel_diagnostics CSV
                from qsvc_pipeline.diagnostics import kernel_summary
                summary = kernel_summary(K_train, y_train)
                kernel_diag_rows.append(
                    {
                        "stage": STAGE_TAG,
                        "n_components": n,
                        "kernel_type": kt,
                        "feature_transform": transform,
                        "beta": beta,
                        "gamma": gamma,
                        "lambda_bound": lam,
                        "topology": "ring",
                        "kernel_seconds": kernel_seconds,
                        "offdiag_mean": summary.off_diag_mean,
                        "offdiag_std": summary.off_diag_std,
                        "diagonal_mean": summary.diagonal_mean,
                        "min_eigenvalue": summary.min_eigenvalue,
                        "effective_rank": summary.effective_rank,
                        "spectral_decay": summary.spectral_decay,
                        "same_class_mean": summary.same_class_mean,
                        "opposite_class_mean": summary.opposite_class_mean,
                        "delta_K": summary.class_separation,
                        "kernel_alignment": summary.kernel_target_alignment,
                        "nn_label_agreement": summary.nn_label_agreement,
                    }
                )

                for C, cw in product(spec.C_list, class_weights):
                    cw_tag = "none" if cw is None else cw
                    fit_t0 = time.time()
                    svc = SVC(kernel="precomputed", C=C, class_weight=cw, cache_size=2048)
                    svc.fit(K_train, y_train)
                    fit_seconds = time.time() - fit_t0
                    val_scores = svc.decision_function(K_val)
                    test_scores = svc.decision_function(K_test)
                    sv_fraction = float(len(svc.support_) / len(y_train))

                    score_stub = (
                        f"n{n}_{transform}_{kt}_b{beta:.2f}_g{gamma:.2f}_L{lam_tag}_C{C:g}_{cw_tag}"
                    )
                    val_score_path = scores_dir / f"{score_stub}_val.npy"
                    test_score_path = scores_dir / f"{score_stub}_test.npy"
                    np.save(val_score_path, val_scores)
                    np.save(test_score_path, test_scores)

                    for target in spec.threshold_targets:
                        row_cfg = {
                            "stage": STAGE_TAG,
                            "n_components": n,
                            "kernel_type": kt,
                            "feature_transform": transform,
                            "beta": beta,
                            "gamma": gamma,
                            "lambda_bound": lam,
                            "C": C,
                            "class_weight": cw_tag,
                            "topology": "ring",
                            "scaling_range": json.dumps(list(spec.scaling_range)),
                            "threshold_target": target,
                        }
                        configs_expanded.append(dict(row_cfg))

                        thr = find_threshold_for_target_recall(y_val, val_scores, target_recall=target)
                        vm = classification_metrics_at_threshold(y_val, val_scores, thr.threshold)
                        tm = classification_metrics_at_threshold(y_test, test_scores, thr.threshold)
                        row = dict(row_cfg)
                        row.update(
                            {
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
                                "sector_entropy_mean": css_diag["sector_entropy_mean"],
                                "max_sector_probability_mean": css_diag["max_sector_probability_mean"],
                                "sector_centroid_distance": css_diag["sector_centroid_distance"],
                                "kernel_alignment": css_diag["kernel_alignment"],
                                "delta_K": css_diag["delta_K"],
                                "same_class_mean": css_diag["same_class_mean"],
                                "opposite_class_mean": css_diag["opposite_class_mean"],
                                "offdiag_mean": css_diag["offdiag_mean"],
                                "offdiag_std": css_diag["offdiag_std"],
                                "min_eigenvalue": css_diag.get("min_eigenvalue"),
                                "effective_rank": css_diag.get("effective_rank"),
                                "train_size": int(len(y_train)),
                                "val_size": int(len(y_val)),
                                "test_size": int(len(y_test)),
                                "runtime_seconds": float(kernel_seconds + fit_seconds),
                                "artifact_paths": _format_paths(
                                    {
                                        "features_dir": str(feat_dir),
                                        "val_scores": str(val_score_path),
                                        "test_scores": str(test_score_path),
                                    }
                                ),
                            }
                        )
                        results.append(row)
                del K_train, K_val, K_test

    total_seconds = time.time() - sweep_t0

    results_path = spec.out_dir / "results.csv"
    css_path = spec.out_dir / "css_diagnostics.csv"
    ker_path = spec.out_dir / "kernel_diagnostics.csv"
    ranked_path = spec.out_dir / "validation_ranked_results.csv"
    configs_path = spec.out_dir / "configs_expanded.json"

    _write_csv(results_path, RESULT_COLUMNS, results)
    _write_csv(css_path, CSS_DIAGNOSTICS_COLUMNS, css_diag_rows)
    _write_csv(ker_path, KERNEL_DIAGNOSTICS_COLUMNS, kernel_diag_rows)
    df = pd.DataFrame(results)
    ranked = _rank_validation(df)
    ranked.to_csv(ranked_path, index=False)
    configs_path.write_text(json.dumps(configs_expanded, indent=2), encoding="utf-8")

    logger.info("wrote %d results, %d css_diag, %d kernel_diag rows in %.1fs",
                len(results), len(css_diag_rows), len(kernel_diag_rows), total_seconds)

    return {
        "results_path": str(results_path),
        "css_diagnostics_path": str(css_path),
        "kernel_diagnostics_path": str(ker_path),
        "ranked_path": str(ranked_path),
        "configs_expanded_path": str(configs_path),
        "n_rows": len(results),
        "total_seconds": total_seconds,
    }


def _rank_validation(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    sort_cols = [k for k, _ in VALIDATION_SORT_KEYS]
    ascending = [asc for _, asc in VALIDATION_SORT_KEYS]
    return df.sort_values(sort_cols, ascending=ascending, kind="mergesort").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    spec = parse_args(argv)
    run(spec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
