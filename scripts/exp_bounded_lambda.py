"""Bounded centered phase sweep using transfer_line backend.

Tests whether bounded centered maps reduce phase aliasing at sensitivity targets
{0.90, 0.92, 0.95, 0.97, 0.99}.

Feature maps:
  bounded_sin_product:  q_lambda(x) = lambda * sin(x / lambda)
  bounded_tanh_product: q_lambda(x) = lambda * tanh(x / lambda)

Edge phase: phi_ij = alpha * q_lambda(x_i) * q_lambda(x_j)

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
from sklearn.svm import SVC

from qsvc_pipeline.analysis.threshold_frontier import (
    confusion_at_threshold,
    frontier_table,
    select_threshold_for_sensitivity,
)
from qsvc_pipeline.diagnostics import kernel_summary
from qsvc_pipeline.experiments.feature_cache import (
    ensure_labels_and_splits,
    load_or_build_pca_features,
)
from qsvc_pipeline.quantum.transfer_kernel import (
    TransferKernelConfig,
    build_train_transfer_kernel,
    build_transfer_kernel,
)
from qsvc_pipeline.quantum.transfer_line import class_conditional_kernel_stats  # reuse the rich diag helper

STAGE_TAG = "exp_bounded_lambda"


RESULT_COLUMNS = [
    "stage",
    "phase_map",
    "base_kernel",
    "n_qubits",
    "alpha",
    "lambda_bound",
    "C",
    "class_weight",
    "target_sensitivity",
    "threshold",
    "val_sensitivity",
    "val_specificity",
    "val_precision",
    "val_npv",
    "val_screen_positive_rate",
    "val_workload_reduction",
    "val_auc",
    "val_ap",
    "test_sensitivity",
    "test_specificity",
    "test_precision",
    "test_npv",
    "test_screen_positive_rate",
    "test_workload_reduction",
    "test_auc",
    "test_ap",
    "test_fp",
    "test_fn",
    "support_vector_fraction",
    "kernel_alignment",
    "delta_K",
    "same_class_mean",
    "opposite_class_mean",
    "offdiag_mean",
    "offdiag_std",
    "effective_rank",
    "min_eigenvalue",
    "train_size",
    "val_size",
    "test_size",
    "kernel_seconds",
    "svm_seconds",
]


DIAGNOSTICS_COLUMNS = [
    "stage",
    "phase_map",
    "n_qubits",
    "alpha",
    "lambda_bound",
    "kernel_seconds",
    "kernel_alignment",
    "delta_K",
    "same_class_mean",
    "opposite_class_mean",
    "offdiag_mean",
    "offdiag_std",
    "min_eigenvalue",
    "max_eigenvalue",
    "effective_rank",
    "trace",
]


@dataclass
class RunSpec:
    artifact_root: Path
    config_path: Path
    out_dir: Path
    phase_map: str           # "bounded_sin" | "bounded_tanh"
    base_kernel: str         # "centered_product"
    lambdas: list[float]
    alphas: list[float]
    n_list: list[int]
    m_grid: list[int]
    C_list: list[float]
    target_sens: list[float]
    include_balanced: bool
    block_size: int
    seed: int
    upstream_features_root: Path | None
    scaling_range: tuple[float, float]
    raw_argv: list[str] = field(default_factory=list)


def _load_config_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def parse_args(argv: list[str] | None = None) -> RunSpec:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase-map", choices=["bounded_sin", "bounded_tanh"], default="bounded_sin")
    parser.add_argument("--base-kernel", choices=["centered_product"], default="centered_product")
    parser.add_argument("--lambda", dest="lambdas", type=float, nargs="+", default=[0.75, 1.0, 1.25, 1.5])
    parser.add_argument("--alpha", dest="alphas", type=float, nargs="+", default=[0.1875, 0.25, 0.3125, 0.40])
    parser.add_argument("--n-qubits", type=int, nargs="+", default=[16, 20, 24])
    parser.add_argument("--m-grid", type=int, nargs="+", default=[6000],
                        help="Train+val+test combined dataset size; only m=4000 or m=6000 supported here")
    parser.add_argument("--C-list", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    parser.add_argument("--target-sens", type=float, nargs="+", default=[0.90, 0.92, 0.95, 0.97, 0.99])
    parser.add_argument("--include-balanced", action="store_true")
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--upstream-features-root", type=Path, default=None,
                        help="Reuse features from stage_tn_highn/features for matching n")
    args = parser.parse_args(argv)

    cfg = _load_config_yaml(args.config)
    sr_raw = cfg.get("compression", {}).get("scaler_range", [-np.pi, np.pi])
    scaling_range = (float(sr_raw[0]), float(sr_raw[1]))
    seed = int(cfg.get("project", {}).get("seed", 42))

    return RunSpec(
        artifact_root=args.artifact_root.resolve(),
        config_path=args.config.resolve(),
        out_dir=args.out.resolve(),
        phase_map=args.phase_map,
        base_kernel=args.base_kernel,
        lambdas=list(args.lambdas),
        alphas=list(args.alphas),
        n_list=list(args.n_qubits),
        m_grid=list(args.m_grid),
        C_list=list(args.C_list),
        target_sens=list(args.target_sens),
        include_balanced=bool(args.include_balanced),
        block_size=int(args.block_size),
        seed=seed,
        upstream_features_root=args.upstream_features_root.resolve() if args.upstream_features_root else None,
        scaling_range=scaling_range,
        raw_argv=list(argv) if argv is not None else sys.argv[1:],
    )


def _setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(exist_ok=True)
    logger = logging.getLogger("exp_bounded_lambda")
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fh = logging.FileHandler(out_dir / "logs" / "exp_bounded_lambda.log", mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(sh)
    return logger


def _load_features(spec: RunSpec, n: int):
    if spec.upstream_features_root is not None:
        candidate = spec.upstream_features_root / f"n_{n}"
        if all((candidate / f).exists() for f in ("X_train.npy", "X_val.npy", "X_test.npy")):
            return (
                np.load(candidate / "X_train.npy"),
                np.load(candidate / "X_val.npy"),
                np.load(candidate / "X_test.npy"),
                "upstream",
            )
    bundle = load_or_build_pca_features(
        artifact_root=spec.artifact_root,
        out_dir=spec.out_dir / "features" / f"n_{n}",
        n_components=n,
        scaling_range=spec.scaling_range,
        random_state=spec.seed,
    )
    return bundle.X_train, bundle.X_val, bundle.X_test, bundle.source


def _interaction_name(phase_map: str) -> str:
    return {
        "bounded_sin": "bounded_sin_product",
        "bounded_tanh": "bounded_tanh_product",
    }[phase_map]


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


def run(spec: RunSpec) -> dict[str, Any]:
    logger = _setup_logging(spec.out_dir)
    logger.info("Starting exp_bounded_lambda | %s", spec.raw_argv)
    logger.info("phase_map=%s lambdas=%s alphas=%s n_list=%s C=%s target_sens=%s",
                spec.phase_map, spec.lambdas, spec.alphas, spec.n_list, spec.C_list, spec.target_sens)

    y_train_all, y_val_all, y_test_all = ensure_labels_and_splits(spec.artifact_root)
    logger.info(
        "labels: train=%d (pos %d) val=%d (pos %d) test=%d (pos %d)",
        len(y_train_all), int(y_train_all.sum()),
        len(y_val_all), int(y_val_all.sum()),
        len(y_test_all), int(y_test_all.sum()),
    )

    class_weights = [None]
    if spec.include_balanced:
        class_weights.append("balanced")

    interaction = _interaction_name(spec.phase_map)
    results: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    configs_expanded: list[dict[str, Any]] = []

    for n in spec.n_list:
        X_train, X_val, X_test, src = _load_features(spec, n)
        logger.info("[n=%d] features %s shapes: train=%s val=%s test=%s",
                    n, src, X_train.shape, X_val.shape, X_test.shape)

        for alpha, lam in product(spec.alphas, spec.lambdas):
            tlcfg = TransferKernelConfig(
                n_qubits=n,
                alpha=alpha,
                interaction=interaction,
                lambda_bound=lam,
                topology="linear",
                reps=1,
            )
            t0 = time.time()
            K_train = build_train_transfer_kernel(X_train, tlcfg, block_size=spec.block_size)
            K_val = build_transfer_kernel(X_val, X_train, tlcfg, symmetric=False, block_size=spec.block_size)
            K_test = build_transfer_kernel(X_test, X_train, tlcfg, symmetric=False, block_size=spec.block_size)
            kernel_seconds = time.time() - t0
            stats = class_conditional_kernel_stats(K_train, y_train_all)
            summary = kernel_summary(K_train, y_train_all)
            logger.info(
                "[n=%d alpha=%g lambda=%g] %s kernels %.2fs align=%.3f sep=%.4f svf-precursor=%.3f",
                n, alpha, lam, spec.phase_map, kernel_seconds,
                stats["kernel_alignment"], stats["delta_K"], stats["offdiag_mean"],
            )

            diagnostics.append({
                "stage": STAGE_TAG,
                "phase_map": spec.phase_map,
                "n_qubits": n,
                "alpha": alpha,
                "lambda_bound": lam,
                "kernel_seconds": kernel_seconds,
                **stats,
            })

            for C, cw in product(spec.C_list, class_weights):
                cw_tag = "none" if cw is None else cw
                fit_t0 = time.time()
                svc = SVC(kernel="precomputed", C=C, class_weight=cw, cache_size=2048)
                svc.fit(K_train, y_train_all)
                fit_seconds = time.time() - fit_t0
                val_scores = svc.decision_function(K_val)
                test_scores = svc.decision_function(K_test)
                sv_fraction = float(len(svc.support_) / len(y_train_all))

                vf = frontier_table(y_val_all, val_scores)
                for target in spec.target_sens:
                    cfg_row = {
                        "stage": STAGE_TAG,
                        "phase_map": spec.phase_map,
                        "base_kernel": spec.base_kernel,
                        "n_qubits": n,
                        "alpha": alpha,
                        "lambda_bound": lam,
                        "C": C,
                        "class_weight": cw_tag,
                        "target_sensitivity": target,
                    }
                    configs_expanded.append(dict(cfg_row))

                    sel = select_threshold_for_sensitivity(vf, target)
                    if sel is None:
                        logger.info("  C=%g cw=%s target=%.3f: infeasible on validation", C, cw_tag, target)
                        continue
                    test_metrics = confusion_at_threshold(y_test_all, test_scores, sel["threshold"])
                    from sklearn.metrics import average_precision_score, roc_auc_score
                    try:
                        val_auc = float(roc_auc_score(y_val_all, val_scores))
                        val_ap = float(average_precision_score(y_val_all, val_scores))
                        test_auc = float(roc_auc_score(y_test_all, test_scores))
                        test_ap = float(average_precision_score(y_test_all, test_scores))
                    except Exception:
                        val_auc = val_ap = test_auc = test_ap = float("nan")
                    row = {
                        **cfg_row,
                        "threshold": sel["threshold"],
                        "val_sensitivity": sel["sensitivity"],
                        "val_specificity": sel["specificity"],
                        "val_precision": sel["precision"],
                        "val_npv": sel["npv"],
                        "val_screen_positive_rate": sel["screen_positive_rate"],
                        "val_workload_reduction": sel["workload_reduction_empirical"],
                        "val_auc": val_auc,
                        "val_ap": val_ap,
                        "test_sensitivity": test_metrics["sensitivity"],
                        "test_specificity": test_metrics["specificity"],
                        "test_precision": test_metrics["precision"],
                        "test_npv": test_metrics["npv"],
                        "test_screen_positive_rate": test_metrics["screen_positive_rate"],
                        "test_workload_reduction": test_metrics["workload_reduction_empirical"],
                        "test_auc": test_auc,
                        "test_ap": test_ap,
                        "test_fp": test_metrics["fp"],
                        "test_fn": test_metrics["fn"],
                        "support_vector_fraction": sv_fraction,
                        "kernel_alignment": stats["kernel_alignment"],
                        "delta_K": stats["delta_K"],
                        "same_class_mean": stats["same_class_mean"],
                        "opposite_class_mean": stats["opposite_class_mean"],
                        "offdiag_mean": stats["offdiag_mean"],
                        "offdiag_std": stats["offdiag_std"],
                        "effective_rank": stats["effective_rank"],
                        "min_eigenvalue": summary.min_eigenvalue,
                        "train_size": int(len(y_train_all)),
                        "val_size": int(len(y_val_all)),
                        "test_size": int(len(y_test_all)),
                        "kernel_seconds": kernel_seconds,
                        "svm_seconds": fit_seconds,
                    }
                    results.append(row)
            del K_train, K_val, K_test

    out = spec.out_dir
    results_path = out / "results.csv"
    diag_path = out / "kernel_diagnostics.csv"
    ranked_path = out / "validation_ranked_results.csv"
    audit_path = out / "test_audit_only.csv"
    summary_md = out / "model_comparison_summary.md"
    configs_path = out / "configs_expanded.json"
    _write_csv(results_path, RESULT_COLUMNS, results)
    _write_csv(diag_path, DIAGNOSTICS_COLUMNS, diagnostics)
    df = pd.DataFrame(results)
    if not df.empty:
        sort_keys = ["target_sensitivity", "val_specificity", "val_sensitivity", "val_auc", "support_vector_fraction"]
        ascending = [True, False, False, False, True]
        ranked = df.sort_values(sort_keys, ascending=ascending, kind="mergesort").reset_index(drop=True)
        ranked.to_csv(ranked_path, index=False)
        # test_audit_only = same data, explicitly labeled
        audit = ranked.copy()
        audit.insert(0, "audit_only", True)
        audit.to_csv(audit_path, index=False)

        # Markdown summary
        md_lines = [
            f"# Bounded lambda sweep summary ({spec.phase_map})",
            "",
            f"- N configurations: {len(df)}",
            f"- phase_map: {spec.phase_map}",
            f"- lambdas: {spec.lambdas}",
            f"- alphas: {spec.alphas}",
            f"- n_qubits: {spec.n_list}",
            f"- target sensitivities: {spec.target_sens}",
            "",
            "## Best per target sensitivity (validation-selected)",
            "",
        ]
        for target in spec.target_sens:
            sub = df[df["target_sensitivity"] == target].sort_values(
                ["val_specificity", "val_sensitivity"], ascending=[False, False],
            ).head(1)
            if sub.empty:
                md_lines.append(f"- target={target}: no feasible config")
                continue
            r = sub.iloc[0]
            md_lines.append(
                f"- target={target}: n={int(r.n_qubits)} alpha={r.alpha} "
                f"lambda={r.lambda_bound} C={r.C} -> val(spec={r.val_specificity:.4f} "
                f"sens={r.val_sensitivity:.4f}) | test(spec={r.test_specificity:.4f} "
                f"sens={r.test_sensitivity:.4f} AUC={r.test_auc:.4f})"
            )
        summary_md.write_text("\n".join(md_lines), encoding="utf-8")

    configs_path.write_text(json.dumps(configs_expanded, indent=2), encoding="utf-8")
    return {
        "n_rows": len(results),
        "n_diagnostics": len(diagnostics),
        "results_path": str(results_path),
        "ranked_path": str(ranked_path),
        "summary_md": str(summary_md),
    }


def main(argv: list[str] | None = None) -> int:
    spec = parse_args(argv)
    run(spec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
