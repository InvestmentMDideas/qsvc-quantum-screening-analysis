"""Stage TN Bounded: narrow bounded_centered_product experiment at n=16.

Compares bounded variants to the unbounded centered baseline
(n=16, alpha=0.30, lambda=inf, C=1.0).

Selection is validation-only. Test metrics reported but never used to choose configs.

By default:
  single_phase_source = "x"   (Rz(x_i))
  pair_phase_source   = "q"   (phi uses q_i = lambda * sin(x_i / lambda))

This isolates the *pairwise* bounded effect — only the entangling ZZ phases change.
Pass --bound-single-phase to also drive the single-qubit phase from q_i.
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

STAGE_TAG = "tn_bounded"

RESULT_COLUMNS = [
    "stage",
    "n_components",
    "n_qubits",
    "alpha",
    "lambda_bound",
    "C",
    "class_weight",
    "interaction",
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
]

DIAGNOSTICS_COLUMNS = [
    "stage",
    "n_components",
    "alpha",
    "lambda_bound",
    "interaction",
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
    "transfer_kernel_seconds",
]

COMPARISON_COLUMNS = [
    "alpha",
    "lambda_bound",
    "C",
    "class_weight",
    "threshold_target",
    "single_phase_source",
    "pair_phase_source",
    "val_specificity",
    "val_recall",
    "val_auc",
    "baseline_val_specificity",
    "baseline_val_recall",
    "baseline_val_auc",
    "delta_val_specificity",
    "delta_val_auc",
    "decision",
    "test_specificity",
    "test_auc",
    "test_recall",
    "baseline_test_specificity",
    "baseline_test_auc",
    "delta_test_specificity",
]

BASELINE_CONFIG = {
    "n_qubits": 16,
    "alpha": 0.30,
    "lambda_bound": float("inf"),
    "C": 1.0,
    "class_weight": None,
    "threshold_target_for_decision": 0.995,
}


@dataclass
class RunSpec:
    artifact_root: Path
    config_path: Path
    out_dir: Path
    n: int
    alphas: list[float]
    lambda_bounds: list[float]
    C_list: list[float]
    threshold_targets: list[float]
    block_size: int
    dtype: str
    bound_single_phase: bool
    include_balanced: bool
    sample_train: int | None
    sample_val: int | None
    sample_test: int | None
    scaling_range: tuple[float, float]
    seed: int
    raw_argv: list[str] = field(default_factory=list)


def _parse_lambda(value: str) -> float:
    """Accept 'inf', '-inf', or a finite float."""
    lower = value.strip().lower()
    if lower in {"inf", "+inf", "infinity"}:
        return float("inf")
    if lower in {"-inf", "-infinity"}:
        return float("-inf")
    return float(value)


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
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.30, 0.35])
    parser.add_argument(
        "--lambda-bounds",
        type=_parse_lambda,
        nargs="+",
        default=[float(np.pi), float(2 * np.pi), float("inf")],
    )
    parser.add_argument("--C-list", type=float, nargs="+", default=[1.0])
    parser.add_argument("--threshold-targets", type=float, nargs="+", default=[0.990, 0.995, 1.000])
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--dtype", choices=["complex128", "complex64"], default="complex128")
    parser.add_argument("--bound-single-phase", action="store_true",
                        help="If supplied, also use q_i for the single-qubit Rz phase.")
    parser.add_argument("--include-balanced", action="store_true")
    parser.add_argument("--sample-train", type=int, default=None)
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
        n=int(args.n),
        alphas=list(args.alphas),
        lambda_bounds=list(args.lambda_bounds),
        C_list=list(args.C_list),
        threshold_targets=list(args.threshold_targets),
        block_size=int(args.block_size),
        dtype=args.dtype,
        bound_single_phase=bool(args.bound_single_phase),
        include_balanced=bool(args.include_balanced),
        sample_train=args.sample_train,
        sample_val=args.sample_val,
        sample_test=args.sample_test,
        scaling_range=scaling_range,
        seed=seed,
        raw_argv=list(argv) if argv is not None else sys.argv[1:],
    )


def _setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / "stage_tn_bounded.log"
    logger = logging.getLogger("stage_tn_bounded")
    logger.setLevel(logging.INFO)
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


def _format_artifact_paths(paths: dict[str, Any]) -> str:
    return json.dumps({k: (str(v) if v is not None else None) for k, v in paths.items()})


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col) for col in columns})


def run(spec: RunSpec) -> dict[str, Any]:
    logger = _setup_logging(spec.out_dir)
    logger.info("Starting stage_tn_bounded | argv=%s", spec.raw_argv)
    logger.info("n=%d alphas=%s lambdas=%s C=%s targets=%s",
                spec.n, spec.alphas, spec.lambda_bounds, spec.C_list, spec.threshold_targets)
    logger.info("bound_single_phase=%s include_balanced=%s scaling=%s seed=%d dtype=%s",
                spec.bound_single_phase, spec.include_balanced, spec.scaling_range, spec.seed, spec.dtype)

    feature_root = spec.out_dir / "features"
    feature_dir = feature_root / f"n_{spec.n}"
    scores_dir = spec.out_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)

    y_train, y_val, y_test = ensure_labels_and_splits(spec.artifact_root)
    y_train = _maybe_subsample(y_train, spec.sample_train)
    y_val = _maybe_subsample(y_val, spec.sample_val)
    y_test = _maybe_subsample(y_test, spec.sample_test)

    feats = load_or_build_pca_features(
        artifact_root=spec.artifact_root,
        out_dir=feature_dir,
        n_components=spec.n,
        scaling_range=spec.scaling_range,
        random_state=spec.seed,
    )
    X_train = _maybe_subsample(feats.X_train, spec.sample_train)
    X_val = _maybe_subsample(feats.X_val, spec.sample_val)
    X_test = _maybe_subsample(feats.X_test, spec.sample_test)
    logger.info("features %s shapes: train=%s val=%s test=%s",
                feats.source, X_train.shape, X_val.shape, X_test.shape)

    class_weights = [None]
    if spec.include_balanced:
        class_weights.append("balanced")

    single_phase = "q" if spec.bound_single_phase else "x"
    pair_phase = "q"

    results: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    configs_expanded: list[dict[str, Any]] = []
    sweep_t0 = time.time()

    for alpha, lam in product(spec.alphas, spec.lambda_bounds):
        tcfg = TransferKernelConfig(
            n_qubits=spec.n,
            alpha=alpha,
            interaction="bounded_centered_product",
            lambda_bound=lam,
            single_phase_source=single_phase,
            pair_phase_source=pair_phase,
            dtype=spec.dtype,
            topology="linear",
            reps=1,
        )
        lam_tag = "inf" if not np.isfinite(lam) else f"{lam:.4f}"
        logger.info("[alpha=%.3f lambda=%s] building transfer kernels", alpha, lam_tag)
        t0 = time.time()
        K_train = build_train_transfer_kernel(X_train, tcfg, block_size=spec.block_size)
        K_val = build_transfer_kernel(X_val, X_train, tcfg, symmetric=False, block_size=spec.block_size)
        K_test = build_transfer_kernel(X_test, X_train, tcfg, symmetric=False, block_size=spec.block_size)
        transfer_seconds = time.time() - t0
        summary = kernel_summary(K_train, y_train)
        logger.info(
            "[alpha=%.3f lambda=%s] %.2fs  align=%.3f sep=%.4f sv-friendly off-diag mean=%.4f",
            alpha, lam_tag, transfer_seconds,
            summary.kernel_target_alignment, summary.class_separation, summary.off_diag_mean,
        )
        diag_row = {
            "stage": STAGE_TAG,
            "n_components": spec.n,
            "alpha": alpha,
            "lambda_bound": lam,
            "interaction": "bounded_centered_product",
            "single_phase_source": single_phase,
            "pair_phase_source": pair_phase,
            "topology": "linear",
            "reps": 1,
            "scaling_range": json.dumps(list(spec.scaling_range)),
            "transfer_kernel_seconds": transfer_seconds,
            **summary.to_dict(),
        }
        diagnostics.append(diag_row)

        for C, cw in product(spec.C_list, class_weights):
            cw_tag = "none" if cw is None else cw
            t1 = time.time()
            svc = SVC(kernel="precomputed", C=C, class_weight=cw, cache_size=2048)
            svc.fit(K_train, y_train)
            svm_seconds = time.time() - t1
            val_scores = svc.decision_function(K_val)
            test_scores = svc.decision_function(K_test)
            val_path = scores_dir / f"n{spec.n}_alpha{alpha:.2f}_lam{lam_tag}_C{C:g}_{cw_tag}_val.npy"
            test_path = scores_dir / f"n{spec.n}_alpha{alpha:.2f}_lam{lam_tag}_C{C:g}_{cw_tag}_test.npy"
            np.save(val_path, val_scores)
            np.save(test_path, test_scores)
            sv_fraction = float(len(svc.support_) / len(y_train))

            for target in spec.threshold_targets:
                row_cfg = {
                    "stage": STAGE_TAG,
                    "n_components": spec.n,
                    "n_qubits": spec.n,
                    "alpha": alpha,
                    "lambda_bound": lam,
                    "C": C,
                    "class_weight": cw_tag,
                    "interaction": "bounded_centered_product",
                    "single_phase_source": single_phase,
                    "pair_phase_source": pair_phase,
                    "reps": 1,
                    "topology": "linear",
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
                        "runtime_seconds": float(transfer_seconds + svm_seconds),
                        "artifact_paths": _format_artifact_paths(
                            {
                                "features_dir": str(feature_dir),
                                "val_scores": str(val_path),
                                "test_scores": str(test_path),
                            }
                        ),
                    }
                )
                results.append(row)
        del K_train, K_val, K_test

    total_seconds = time.time() - sweep_t0
    results_path = spec.out_dir / "results.csv"
    diagnostics_path = spec.out_dir / "kernel_diagnostics.csv"
    configs_path = spec.out_dir / "configs_expanded.json"
    comparison_path = spec.out_dir / "comparison_to_centered_baseline.csv"

    _write_csv(results_path, RESULT_COLUMNS, results)
    _write_csv(diagnostics_path, DIAGNOSTICS_COLUMNS, diagnostics)
    configs_path.write_text(json.dumps(configs_expanded, indent=2), encoding="utf-8")

    comparison_rows = _comparison_to_baseline(results)
    _write_csv(comparison_path, COMPARISON_COLUMNS, comparison_rows)

    logger.info("wrote %d result rows, %d diagnostics rows in %.1fs",
                len(results), len(diagnostics), total_seconds)
    logger.info("comparison: %s", comparison_path)
    decisions = pd.DataFrame(comparison_rows)["decision"].value_counts().to_dict() if comparison_rows else {}
    logger.info("decision counts: %s", decisions)
    return {
        "results_path": str(results_path),
        "diagnostics_path": str(diagnostics_path),
        "configs_expanded_path": str(configs_path),
        "comparison_path": str(comparison_path),
        "n_rows": len(results),
        "decision_counts": decisions,
    }


def _comparison_to_baseline(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """For each (alpha, lambda, C, class_weight, target) compare to the centered baseline.

    Baseline = (n=16, alpha=0.30, lambda=inf, C=1.0, class_weight=none) at the same
    threshold_target. The 'decision' field uses validation-only criteria.
    """
    if not results:
        return []
    df = pd.DataFrame(results)
    decision_target = BASELINE_CONFIG["threshold_target_for_decision"]

    baseline_lambda = BASELINE_CONFIG["lambda_bound"]
    baseline_alpha = BASELINE_CONFIG["alpha"]
    baseline_C = BASELINE_CONFIG["C"]

    def _is_baseline_row(r: pd.Series) -> bool:
        return (
            r["alpha"] == baseline_alpha
            and (
                (np.isinf(r["lambda_bound"]) and np.isinf(baseline_lambda))
                or r["lambda_bound"] == baseline_lambda
            )
            and r["C"] == baseline_C
            and r["class_weight"] == ("none" if BASELINE_CONFIG["class_weight"] is None else BASELINE_CONFIG["class_weight"])
        )

    baseline_rows = df[df.apply(_is_baseline_row, axis=1)]
    baseline_by_target = baseline_rows.set_index("threshold_target") if not baseline_rows.empty else None

    out: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        tt = row["threshold_target"]
        baseline_val_spec = baseline_val_auc = baseline_val_recall = None
        baseline_test_spec = baseline_test_auc = None
        if baseline_by_target is not None and tt in baseline_by_target.index:
            br = baseline_by_target.loc[tt]
            if isinstance(br, pd.DataFrame):
                br = br.iloc[0]
            baseline_val_spec = float(br["val_specificity"])
            baseline_val_auc = float(br["val_auc"])
            baseline_val_recall = float(br["val_recall"])
            baseline_test_spec = float(br["test_specificity"])
            baseline_test_auc = float(br["test_auc"])

        delta_val_spec = None
        delta_val_auc = None
        delta_test_spec = None
        if baseline_val_spec is not None:
            delta_val_spec = float(row["val_specificity"] - baseline_val_spec)
            delta_val_auc = float(row["val_auc"] - baseline_val_auc)
            delta_test_spec = float(row["test_specificity"] - baseline_test_spec)

        if (
            tt == decision_target
            and baseline_val_spec is not None
            and not _is_baseline_row(row)
        ):
            if delta_val_spec is not None and delta_val_spec > 0:
                decision = "keep"
            else:
                decision = "drop"
        else:
            decision = "baseline" if _is_baseline_row(row) else ""

        out.append(
            {
                "alpha": row["alpha"],
                "lambda_bound": row["lambda_bound"],
                "C": row["C"],
                "class_weight": row["class_weight"],
                "threshold_target": tt,
                "single_phase_source": row["single_phase_source"],
                "pair_phase_source": row["pair_phase_source"],
                "val_specificity": float(row["val_specificity"]),
                "val_recall": float(row["val_recall"]),
                "val_auc": float(row["val_auc"]),
                "baseline_val_specificity": baseline_val_spec,
                "baseline_val_recall": baseline_val_recall,
                "baseline_val_auc": baseline_val_auc,
                "delta_val_specificity": delta_val_spec,
                "delta_val_auc": delta_val_auc,
                "decision": decision,
                "test_specificity": float(row["test_specificity"]),
                "test_auc": float(row["test_auc"]),
                "test_recall": float(row["test_recall"]),
                "baseline_test_specificity": baseline_test_spec,
                "baseline_test_auc": baseline_test_auc,
                "delta_test_specificity": delta_test_spec,
            }
        )
    return out


def main(argv: list[str] | None = None) -> int:
    spec = parse_args(argv)
    run(spec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
