"""Stage TN HighN: centered_product QSVC sweep at high qubit counts via transfer kernel.

Uses the exact transfer-matrix kernel (no dense state vectors). Selection is
validation-only — test metrics are reported but never used to rank configs.

Inputs:
  --artifact-root: existing pipeline run dir containing embeddings/ and splits/
  --config: YAML config (used only for scaling_range and seed)
  --out: output directory for this stage
  --n-list: qubit counts to evaluate (each requires PCA at that dimension)
  --alphas: pairwise interaction strengths
  --C-list: SVM regularization values
  --threshold-targets: validation recall floors for threshold tuning
  --block-size, --dtype, --n-jobs, --mode: transfer-kernel knobs
  --save-kernels: also persist K_train/K_val/K_test .npy files
  --include-balanced: also evaluate class_weight="balanced"

Outputs (under --out):
  results.csv                       one row per (n, alpha, C, class_weight, threshold_target)
  kernel_diagnostics.csv            one row per (n, alpha) kernel
  validation_ranked_results.csv     results sorted by validation-only criteria
  best_by_validation_target.csv     top row per threshold_target
  configs_expanded.json             expanded config grid + provenance
  scores/                           saved val/test decision-function scores
  features/n_{n}/                   PCA + scaler + scaled features for that n
  logs/stage_tn_highn.log           rotating run log
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.svm import SVC

from qsvc_pipeline.diagnostics import kernel_summary
from qsvc_pipeline.experiments.feature_cache import (
    ensure_labels_and_splits,
    load_or_build_pca_features,
)
from qsvc_pipeline.metrics import classification_metrics_at_threshold
from qsvc_pipeline.quantum.transfer_kernel import (
    TransferKernelConfig,
    build_train_transfer_kernel,
    build_transfer_kernel,
)
from qsvc_pipeline.threshold import find_threshold_for_target_recall


STAGE_TAG = "tn_highn_centered"


RESULT_COLUMNS = [
    "stage",
    "n_components",
    "n_qubits",
    "alpha",
    "C",
    "class_weight",
    "interaction",
    "lambda_bound",
    "single_phase_source",
    "pair_phase_source",
    "reps",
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
    "kernel_offdiag_mean",
    "kernel_offdiag_std",
    "kernel_alignment",
    "delta_K",
    "same_class_mean",
    "opposite_class_mean",
    "effective_rank",
    "min_eigenvalue_estimate",
    "train_size",
    "val_size",
    "test_size",
    "runtime_seconds",
    "artifact_paths",
    "features_source",
    "transfer_kernel_seconds",
    "svm_fit_seconds",
]


DIAGNOSTICS_COLUMNS = [
    "stage",
    "n_components",
    "alpha",
    "interaction",
    "lambda_bound",
    "single_phase_source",
    "pair_phase_source",
    "topology",
    "reps",
    "scaling_range",
    "n_rows",
    "n_cols",
    "is_square",
    "off_diag_mean",
    "off_diag_std",
    "off_diag_min",
    "off_diag_max",
    "diagonal_mean",
    "min_eigenvalue",
    "effective_rank",
    "spectral_decay",
    "same_class_mean",
    "opposite_class_mean",
    "class_separation",
    "kernel_target_alignment",
    "nn_label_agreement",
    "kernel_path",
    "transfer_kernel_seconds",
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
    """One full sweep configuration."""
    artifact_root: Path
    config_path: Path
    out_dir: Path
    n_list: list[int]
    alphas: list[float]
    C_list: list[float]
    threshold_targets: list[float]
    block_size: int
    dtype: str
    n_jobs: int
    mode: str
    save_kernels: bool
    include_balanced: bool
    scaling_range: tuple[float, float]
    seed: int
    sample_train: int | None = None
    sample_val: int | None = None
    sample_test: int | None = None
    raw_argv: list[str] = field(default_factory=list)


def _load_config_yaml(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def parse_args(argv: list[str] | None = None) -> RunSpec:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-list", type=int, nargs="+", default=[16, 18, 20, 24])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.30, 0.35, 0.40])
    parser.add_argument("--C-list", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    parser.add_argument("--threshold-targets", type=float, nargs="+", default=[0.990, 0.995, 1.000])
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--dtype", choices=["complex128", "complex64"], default="complex128")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--mode", choices=["centered"], default="centered",
                        help="Locked to centered_product. Bounded experiments live in stage_tn_bounded.py.")
    parser.add_argument("--save-kernels", action="store_true")
    parser.add_argument("--include-balanced", action="store_true",
                        help="Also evaluate class_weight='balanced'. Default is class_weight=None only.")
    parser.add_argument("--sample-train", type=int, default=None,
                        help="(smoke test) cap training set to this many rows after splitting")
    parser.add_argument("--sample-val", type=int, default=None)
    parser.add_argument("--sample-test", type=int, default=None)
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
        alphas=list(args.alphas),
        C_list=list(args.C_list),
        threshold_targets=list(args.threshold_targets),
        block_size=int(args.block_size),
        dtype=args.dtype,
        n_jobs=int(args.n_jobs),
        mode=args.mode,
        save_kernels=bool(args.save_kernels),
        include_balanced=bool(args.include_balanced),
        scaling_range=scaling_range,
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
    log_path = log_dir / "stage_tn_highn.log"
    logger = logging.getLogger("stage_tn_highn")
    logger.setLevel(logging.INFO)
    # Reset handlers so repeated calls (smoke tests) don't double-log.
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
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


def _scores_path(scores_dir: Path, *, prefix: str, n: int, alpha: float, C: float, cw: str, split: str) -> Path:
    cw_tag = "none" if cw is None or cw == "none" else cw
    return scores_dir / f"{prefix}_n{n}_alpha{alpha:.2f}_C{C:g}_{cw_tag}_{split}_scores.npy"


def _kernel_paths(kernel_dir: Path, *, n: int, alpha: float) -> dict[str, Path]:
    return {
        "K_train": kernel_dir / f"K_train_n{n}_alpha{alpha:.2f}.npy",
        "K_val": kernel_dir / f"K_val_train_n{n}_alpha{alpha:.2f}.npy",
        "K_test": kernel_dir / f"K_test_train_n{n}_alpha{alpha:.2f}.npy",
    }


def _format_artifact_paths(paths: dict[str, Path | str | None]) -> str:
    return json.dumps({k: (str(v) if v is not None else None) for k, v in paths.items()})


def run(spec: RunSpec) -> dict[str, Any]:
    logger = _setup_logging(spec.out_dir)
    logger.info("Starting stage_tn_highn run | argv=%s", spec.raw_argv)
    logger.info("artifact_root=%s", spec.artifact_root)
    logger.info("config_path=%s", spec.config_path)
    logger.info("out=%s", spec.out_dir)
    logger.info(
        "grid: n_list=%s alphas=%s C_list=%s targets=%s",
        spec.n_list, spec.alphas, spec.C_list, spec.threshold_targets,
    )
    logger.info("scaling_range=%s seed=%d dtype=%s", spec.scaling_range, spec.seed, spec.dtype)

    features_root = spec.out_dir / "features"
    features_root.mkdir(parents=True, exist_ok=True)
    scores_dir = spec.out_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    kernels_dir = spec.out_dir / "kernels" if spec.save_kernels else None
    if kernels_dir is not None:
        kernels_dir.mkdir(parents=True, exist_ok=True)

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
    diagnostics: list[dict[str, Any]] = []
    configs_expanded: list[dict[str, Any]] = []
    sweep_t0 = time.time()

    for n in spec.n_list:
        feature_dir = features_root / f"n_{n}"
        feats = load_or_build_pca_features(
            artifact_root=spec.artifact_root,
            out_dir=feature_dir,
            n_components=n,
            scaling_range=spec.scaling_range,
            random_state=spec.seed,
        )
        X_train = _maybe_subsample(feats.X_train, spec.sample_train)
        X_val = _maybe_subsample(feats.X_val, spec.sample_val)
        X_test = _maybe_subsample(feats.X_test, spec.sample_test)
        logger.info(
            "[n=%d] features %s shape: train=%s val=%s test=%s",
            n, feats.source, X_train.shape, X_val.shape, X_test.shape,
        )

        for alpha in spec.alphas:
            tcfg = TransferKernelConfig(
                n_qubits=n,
                alpha=alpha,
                interaction="centered_product",
                lambda_bound=None,
                single_phase_source="x",
                pair_phase_source="x",
                dtype=spec.dtype,
                topology="linear",
                reps=1,
            )
            logger.info("[n=%d alpha=%.3f] building transfer kernels", n, alpha)
            t0 = time.time()
            K_train = build_train_transfer_kernel(X_train, tcfg, block_size=spec.block_size)
            K_val = build_transfer_kernel(X_val, X_train, tcfg, symmetric=False, block_size=spec.block_size)
            K_test = build_transfer_kernel(X_test, X_train, tcfg, symmetric=False, block_size=spec.block_size)
            transfer_seconds = time.time() - t0
            logger.info(
                "[n=%d alpha=%.3f] kernels built in %.2fs (K_train=%s)",
                n, alpha, transfer_seconds, K_train.shape,
            )

            kernel_path = None
            if kernels_dir is not None:
                kp = _kernel_paths(kernels_dir, n=n, alpha=alpha)
                np.save(kp["K_train"], K_train)
                np.save(kp["K_val"], K_val)
                np.save(kp["K_test"], K_test)
                kernel_path = str(kp["K_train"])

            summary = kernel_summary(K_train, y_train)
            diag_row = {
                "stage": STAGE_TAG,
                "n_components": n,
                "alpha": alpha,
                "interaction": "centered_product",
                "lambda_bound": None,
                "single_phase_source": "x",
                "pair_phase_source": "x",
                "topology": "linear",
                "reps": 1,
                "scaling_range": json.dumps(list(spec.scaling_range)),
                "kernel_path": kernel_path,
                "transfer_kernel_seconds": transfer_seconds,
                **summary.to_dict(),
            }
            diagnostics.append(diag_row)

            for C, cw in product(spec.C_list, class_weights):
                cw_tag = "none" if cw is None else cw
                t1 = time.time()
                svc = SVC(kernel="precomputed", C=C, class_weight=cw, cache_size=2048)
                svc.fit(K_train, y_train)
                svm_fit_seconds = time.time() - t1
                val_scores = svc.decision_function(K_val)
                test_scores = svc.decision_function(K_test)
                val_score_path = _scores_path(scores_dir, prefix=STAGE_TAG, n=n, alpha=alpha, C=C, cw=cw_tag, split="val")
                test_score_path = _scores_path(scores_dir, prefix=STAGE_TAG, n=n, alpha=alpha, C=C, cw=cw_tag, split="test")
                np.save(val_score_path, val_scores)
                np.save(test_score_path, test_scores)
                sv_fraction = float(len(svc.support_) / len(y_train))

                for target in spec.threshold_targets:
                    config_row = {
                        "stage": STAGE_TAG,
                        "n_components": n,
                        "n_qubits": n,
                        "alpha": alpha,
                        "C": C,
                        "class_weight": cw_tag,
                        "interaction": "centered_product",
                        "lambda_bound": None,
                        "single_phase_source": "x",
                        "pair_phase_source": "x",
                        "reps": 1,
                        "topology": "linear",
                        "scaling_range": json.dumps(list(spec.scaling_range)),
                        "threshold_target": target,
                    }
                    configs_expanded.append(dict(config_row))

                    thr = find_threshold_for_target_recall(y_val, val_scores, target_recall=target)
                    vm = classification_metrics_at_threshold(y_val, val_scores, thr.threshold)
                    tm = classification_metrics_at_threshold(y_test, test_scores, thr.threshold)
                    row = dict(config_row)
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
                            "kernel_offdiag_mean": summary.off_diag_mean,
                            "kernel_offdiag_std": summary.off_diag_std,
                            "kernel_alignment": summary.kernel_target_alignment,
                            "delta_K": summary.class_separation,
                            "same_class_mean": summary.same_class_mean,
                            "opposite_class_mean": summary.opposite_class_mean,
                            "effective_rank": summary.effective_rank,
                            "min_eigenvalue_estimate": summary.min_eigenvalue,
                            "train_size": int(len(y_train)),
                            "val_size": int(len(y_val)),
                            "test_size": int(len(y_test)),
                            "runtime_seconds": float(transfer_seconds + svm_fit_seconds),
                            "transfer_kernel_seconds": transfer_seconds,
                            "svm_fit_seconds": svm_fit_seconds,
                            "features_source": feats.source,
                            "artifact_paths": _format_artifact_paths(
                                {
                                    "features_dir": str(feature_dir),
                                    "val_scores": str(val_score_path),
                                    "test_scores": str(test_score_path),
                                    "kernel_train": kernel_path,
                                }
                            ),
                        }
                    )
                    results.append(row)
                logger.info(
                    "[n=%d alpha=%.3f C=%g cw=%s] svm fit in %.2fs, sv_fraction=%.3f, scored val/test",
                    n, alpha, C, cw_tag, svm_fit_seconds, sv_fraction,
                )

            # Free large arrays before next geometry
            del K_train, K_val, K_test

    total_seconds = time.time() - sweep_t0

    results_path = spec.out_dir / "results.csv"
    diagnostics_path = spec.out_dir / "kernel_diagnostics.csv"
    ranked_path = spec.out_dir / "validation_ranked_results.csv"
    best_path = spec.out_dir / "best_by_validation_target.csv"
    configs_path = spec.out_dir / "configs_expanded.json"

    _write_csv(results_path, RESULT_COLUMNS, results)
    _write_csv(diagnostics_path, DIAGNOSTICS_COLUMNS, diagnostics)
    df = pd.DataFrame(results)
    ranked = _rank_validation(df)
    ranked.to_csv(ranked_path, index=False)
    best = _best_by_target(ranked)
    best.to_csv(best_path, index=False)
    configs_path.write_text(json.dumps(configs_expanded, indent=2), encoding="utf-8")

    logger.info(
        "wrote %d results rows, %d diagnostics rows in %.1fs",
        len(results), len(diagnostics), total_seconds,
    )
    logger.info("results: %s", results_path)
    logger.info("validation-ranked: %s", ranked_path)
    logger.info("best per target: %s", best_path)

    return {
        "results_path": str(results_path),
        "diagnostics_path": str(diagnostics_path),
        "ranked_path": str(ranked_path),
        "best_path": str(best_path),
        "configs_expanded_path": str(configs_path),
        "n_rows": len(results),
        "n_diagnostics": len(diagnostics),
        "total_seconds": total_seconds,
    }


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col) for col in columns})


def _rank_validation(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    sort_columns = [key for key, _ in VALIDATION_SORT_KEYS]
    ascending = [asc for _, asc in VALIDATION_SORT_KEYS]
    return df.sort_values(sort_columns, ascending=ascending, kind="mergesort").reset_index(drop=True)


def _best_by_target(ranked_df: pd.DataFrame) -> pd.DataFrame:
    if ranked_df.empty:
        return ranked_df
    return ranked_df.groupby("threshold_target", sort=True, as_index=False).head(1).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    spec = parse_args(argv)
    run(spec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
