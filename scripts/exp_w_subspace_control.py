"""W-subspace controls: triplet DFT features + W phase / CSS probability kernels.

These are *classical* and *quantum-inspired* controls — they test whether local
cyclic / DFT structure on overlapping ordered-PCA triples carries label signal that
a centred-product QSVC could be (mis)attributing to genuine quantum geometry.

Models:
  linear       LogisticRegression on triplet DFT power features.
  rbf          SVC(rbf) on triplet DFT power features.
  w_phase      Precomputed W-phase kernel |<psi(y), psi(x)>|^2.
  css_prob     Precomputed CSS sector probability kernel p(x).T @ p(y).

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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from qsvc_pipeline.analysis.threshold_frontier import (
    confusion_at_threshold,
    frontier_table,
    select_threshold_for_sensitivity,
)
from qsvc_pipeline.controls.w_triplet_control import (
    WTripletConfig,
    triplet_dft_power_features,
    w_phase_kernel,
    css_probability_kernel,
    css_sector_probabilities,
    css_diagnostics as css_diagnostics_fn,
)
from qsvc_pipeline.experiments.feature_cache import (
    ensure_labels_and_splits,
    load_or_build_pca_features,
)

STAGE_TAG = "exp_w_subspace_control"

RESULT_COLUMNS = [
    "stage",
    "model",
    "triplet_mode",
    "source_dim",
    "beta",
    "gamma",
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
    "train_size",
    "val_size",
    "test_size",
    "runtime_seconds",
]

CSS_DIAGNOSTICS_COLUMNS = [
    "stage",
    "model",
    "source_dim",
    "beta",
    "gamma",
    "sector_entropy_mean",
    "sector_entropy_std",
    "max_sector_probability_mean",
    "max_sector_probability_std",
    "sector_centroid_distance",
    "dominant_sector_label_agreement",
]


@dataclass
class RunSpec:
    artifact_root: Path
    config_path: Path
    out_dir: Path
    triplet_mode: str
    source_dim: int
    models: list[str]
    betas: list[float]
    gammas: list[float]
    m_grid: list[int]
    C_list: list[float]
    target_sens: list[float]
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
    parser.add_argument("--triplets", dest="triplet_mode", choices=["overlap", "nonoverlap", "ring"],
                        default="overlap")
    parser.add_argument("--source-dim", type=int, default=24)
    parser.add_argument("--models", nargs="+",
                        default=["linear", "rbf", "w_phase", "css_prob"])
    parser.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.25, 0.5])
    parser.add_argument("--gammas", type=float, nargs="+", default=[0.20, 0.30, 0.40])
    parser.add_argument("--m-grid", type=int, nargs="+", default=[6000])
    parser.add_argument("--C-list", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    parser.add_argument("--target-sens", type=float, nargs="+",
                        default=[0.90, 0.92, 0.95, 0.97, 0.99])
    parser.add_argument("--upstream-features-root", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg = _load_config_yaml(args.config)
    sr_raw = cfg.get("compression", {}).get("scaler_range", [-np.pi, np.pi])
    scaling_range = (float(sr_raw[0]), float(sr_raw[1]))
    seed = int(cfg.get("project", {}).get("seed", 42))

    return RunSpec(
        artifact_root=args.artifact_root.resolve(),
        config_path=args.config.resolve(),
        out_dir=args.out.resolve(),
        triplet_mode=args.triplet_mode,
        source_dim=int(args.source_dim),
        models=list(args.models),
        betas=list(args.betas),
        gammas=list(args.gammas),
        m_grid=list(args.m_grid),
        C_list=list(args.C_list),
        target_sens=list(args.target_sens),
        seed=seed,
        upstream_features_root=args.upstream_features_root.resolve() if args.upstream_features_root else None,
        scaling_range=scaling_range,
        raw_argv=list(argv) if argv is not None else sys.argv[1:],
    )


def _setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(exist_ok=True)
    logger = logging.getLogger("exp_w_subspace_control")
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fh = logging.FileHandler(out_dir / "logs" / "exp_w_subspace_control.log", mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(sh)
    return logger


def _load_source_features(spec: RunSpec):
    """Load features at dimensionality source_dim (PCA + train-only scaling to [-pi, pi])."""
    if spec.upstream_features_root is not None:
        candidate = spec.upstream_features_root / f"n_{spec.source_dim}"
        if all((candidate / f).exists() for f in ("X_train.npy", "X_val.npy", "X_test.npy")):
            return (
                np.load(candidate / "X_train.npy"),
                np.load(candidate / "X_val.npy"),
                np.load(candidate / "X_test.npy"),
                "upstream",
            )
    bundle = load_or_build_pca_features(
        artifact_root=spec.artifact_root,
        out_dir=spec.out_dir / "features" / f"n_{spec.source_dim}",
        n_components=spec.source_dim,
        scaling_range=spec.scaling_range,
        random_state=spec.seed,
    )
    return bundle.X_train, bundle.X_val, bundle.X_test, bundle.source


def _ap_auc(y, scores):
    from sklearn.metrics import average_precision_score, roc_auc_score
    try:
        return float(roc_auc_score(y, scores)), float(average_precision_score(y, scores))
    except Exception:
        return float("nan"), float("nan")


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
    logger.info("Starting exp_w_subspace_control | %s", spec.raw_argv)
    logger.info("models=%s betas=%s gammas=%s source_dim=%d target_sens=%s",
                spec.models, spec.betas, spec.gammas, spec.source_dim, spec.target_sens)

    y_train, y_val, y_test = ensure_labels_and_splits(spec.artifact_root)
    logger.info(
        "labels: train=%d (pos %d) val=%d (pos %d) test=%d (pos %d)",
        len(y_train), int(y_train.sum()),
        len(y_val), int(y_val.sum()),
        len(y_test), int(y_test.sum()),
    )

    X_train, X_val, X_test, src = _load_source_features(spec)
    logger.info("[source_dim=%d] features %s shapes: train=%s val=%s test=%s",
                spec.source_dim, src, X_train.shape, X_val.shape, X_test.shape)

    triplet_cfg = WTripletConfig(source_dim=spec.source_dim, mode=spec.triplet_mode)

    results: list[dict[str, Any]] = []
    css_diag_rows: list[dict[str, Any]] = []
    configs_expanded: list[dict[str, Any]] = []
    sweep_t0 = time.time()

    # --- 1. Classical models on triplet DFT power features ---
    if any(m in spec.models for m in ("linear", "rbf")):
        logger.info("Computing triplet DFT power features (%s)", spec.triplet_mode)
        Ft_train = triplet_dft_power_features(X_train, triplet_cfg)
        Ft_val = triplet_dft_power_features(X_val, triplet_cfg)
        Ft_test = triplet_dft_power_features(X_test, triplet_cfg)
        logger.info("triplet feature dim: %d", Ft_train.shape[1])

        for clf_name in ("linear", "rbf"):
            if clf_name not in spec.models:
                continue
            for C in spec.C_list:
                cfg_row = {
                    "stage": STAGE_TAG,
                    "model": clf_name,
                    "triplet_mode": spec.triplet_mode,
                    "source_dim": spec.source_dim,
                    "beta": None,
                    "gamma": None,
                    "C": C,
                    "class_weight": "balanced",
                }
                fit_t0 = time.time()
                if clf_name == "linear":
                    model = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(C=C, max_iter=5000, class_weight="balanced"),
                    )
                else:
                    model = make_pipeline(
                        StandardScaler(),
                        SVC(C=C, kernel="rbf", class_weight="balanced", probability=False),
                    )
                model.fit(Ft_train, y_train)
                fit_seconds = time.time() - fit_t0
                # Get continuous scores
                if hasattr(model, "decision_function"):
                    try:
                        val_scores = np.asarray(model.decision_function(Ft_val), dtype=float)
                        test_scores = np.asarray(model.decision_function(Ft_test), dtype=float)
                    except Exception:
                        val_scores = np.asarray(model.predict_proba(Ft_val)[:, 1], dtype=float)
                        test_scores = np.asarray(model.predict_proba(Ft_test)[:, 1], dtype=float)
                else:
                    val_scores = np.asarray(model.predict_proba(Ft_val)[:, 1], dtype=float)
                    test_scores = np.asarray(model.predict_proba(Ft_test)[:, 1], dtype=float)

                vf = frontier_table(y_val, val_scores)
                val_auc, val_ap = _ap_auc(y_val, val_scores)
                test_auc, test_ap = _ap_auc(y_test, test_scores)
                for target in spec.target_sens:
                    row_cfg = {**cfg_row, "target_sensitivity": target}
                    configs_expanded.append(dict(row_cfg))
                    sel = select_threshold_for_sensitivity(vf, target)
                    if sel is None:
                        continue
                    tm = confusion_at_threshold(y_test, test_scores, sel["threshold"])
                    results.append({
                        **row_cfg,
                        "threshold": sel["threshold"],
                        "val_sensitivity": sel["sensitivity"],
                        "val_specificity": sel["specificity"],
                        "val_precision": sel["precision"],
                        "val_npv": sel["npv"],
                        "val_screen_positive_rate": sel["screen_positive_rate"],
                        "val_workload_reduction": sel["workload_reduction_empirical"],
                        "val_auc": val_auc,
                        "val_ap": val_ap,
                        "test_sensitivity": tm["sensitivity"],
                        "test_specificity": tm["specificity"],
                        "test_precision": tm["precision"],
                        "test_npv": tm["npv"],
                        "test_screen_positive_rate": tm["screen_positive_rate"],
                        "test_workload_reduction": tm["workload_reduction_empirical"],
                        "test_auc": test_auc,
                        "test_ap": test_ap,
                        "test_fp": tm["fp"],
                        "test_fn": tm["fn"],
                        "support_vector_fraction": float("nan"),
                        "train_size": int(len(y_train)),
                        "val_size": int(len(y_val)),
                        "test_size": int(len(y_test)),
                        "runtime_seconds": fit_seconds,
                    })
                logger.info("[%s C=%g] fit %.2fs", clf_name, C, fit_seconds)

    # --- 2. W phase + CSS probability quantum-inspired kernels ---
    for kernel_name in ("w_phase", "css_prob"):
        if kernel_name not in spec.models:
            continue
        for beta, gamma in product(spec.betas, spec.gammas):
            kbuild_t0 = time.time()
            if kernel_name == "w_phase":
                K_train = w_phase_kernel(X_train, X_train, beta=beta, gamma=gamma, source_dim=spec.source_dim)
                K_val = w_phase_kernel(X_val, X_train, beta=beta, gamma=gamma, source_dim=spec.source_dim)
                K_test = w_phase_kernel(X_test, X_train, beta=beta, gamma=gamma, source_dim=spec.source_dim)
            else:
                K_train = css_probability_kernel(X_train, X_train, beta=beta, gamma=gamma, source_dim=spec.source_dim)
                K_val = css_probability_kernel(X_val, X_train, beta=beta, gamma=gamma, source_dim=spec.source_dim)
                K_test = css_probability_kernel(X_test, X_train, beta=beta, gamma=gamma, source_dim=spec.source_dim)
            kernel_seconds = time.time() - kbuild_t0

            # CSS sector diagnostics on the training set
            P_train = css_sector_probabilities(X_train, beta=beta, gamma=gamma, source_dim=spec.source_dim)
            css_diag = css_diagnostics_fn(P_train, y_train)
            css_diag_rows.append({
                "stage": STAGE_TAG,
                "model": kernel_name,
                "source_dim": spec.source_dim,
                "beta": beta,
                "gamma": gamma,
                **css_diag,
            })
            logger.info(
                "[%s beta=%.2f gamma=%.2f] kernel %.2fs sector_dist=%.3f max_p_mean=%.3f",
                kernel_name, beta, gamma, kernel_seconds,
                css_diag.get("sector_centroid_distance", float("nan")),
                css_diag.get("max_sector_probability_mean", float("nan")),
            )

            for C in spec.C_list:
                cfg_row = {
                    "stage": STAGE_TAG,
                    "model": kernel_name,
                    "triplet_mode": spec.triplet_mode,
                    "source_dim": spec.source_dim,
                    "beta": beta,
                    "gamma": gamma,
                    "C": C,
                    "class_weight": "balanced",
                }
                fit_t0 = time.time()
                svc = SVC(kernel="precomputed", C=C, class_weight="balanced", cache_size=2048)
                svc.fit(K_train, y_train)
                fit_seconds = time.time() - fit_t0
                val_scores = svc.decision_function(K_val)
                test_scores = svc.decision_function(K_test)
                sv_fraction = float(len(svc.support_) / len(y_train))
                vf = frontier_table(y_val, val_scores)
                val_auc, val_ap = _ap_auc(y_val, val_scores)
                test_auc, test_ap = _ap_auc(y_test, test_scores)
                for target in spec.target_sens:
                    row_cfg = {**cfg_row, "target_sensitivity": target}
                    configs_expanded.append(dict(row_cfg))
                    sel = select_threshold_for_sensitivity(vf, target)
                    if sel is None:
                        continue
                    tm = confusion_at_threshold(y_test, test_scores, sel["threshold"])
                    results.append({
                        **row_cfg,
                        "threshold": sel["threshold"],
                        "val_sensitivity": sel["sensitivity"],
                        "val_specificity": sel["specificity"],
                        "val_precision": sel["precision"],
                        "val_npv": sel["npv"],
                        "val_screen_positive_rate": sel["screen_positive_rate"],
                        "val_workload_reduction": sel["workload_reduction_empirical"],
                        "val_auc": val_auc,
                        "val_ap": val_ap,
                        "test_sensitivity": tm["sensitivity"],
                        "test_specificity": tm["specificity"],
                        "test_precision": tm["precision"],
                        "test_npv": tm["npv"],
                        "test_screen_positive_rate": tm["screen_positive_rate"],
                        "test_workload_reduction": tm["workload_reduction_empirical"],
                        "test_auc": test_auc,
                        "test_ap": test_ap,
                        "test_fp": tm["fp"],
                        "test_fn": tm["fn"],
                        "support_vector_fraction": sv_fraction,
                        "train_size": int(len(y_train)),
                        "val_size": int(len(y_val)),
                        "test_size": int(len(y_test)),
                        "runtime_seconds": fit_seconds,
                    })

    total_seconds = time.time() - sweep_t0
    out = spec.out_dir
    results_path = out / "results.csv"
    css_path = out / "css_diagnostics.csv"
    ranked_path = out / "validation_ranked_results.csv"
    audit_path = out / "test_audit_only.csv"
    configs_path = out / "configs_expanded.json"
    summary_md = out / "w_control_summary.md"

    _write_csv(results_path, RESULT_COLUMNS, results)
    _write_csv(css_path, CSS_DIAGNOSTICS_COLUMNS, css_diag_rows)
    df = pd.DataFrame(results)
    if not df.empty:
        ranked = df.sort_values(
            ["target_sensitivity", "val_specificity", "val_sensitivity", "val_auc", "support_vector_fraction"],
            ascending=[True, False, False, False, True], kind="mergesort",
        ).reset_index(drop=True)
        ranked.to_csv(ranked_path, index=False)
        audit = ranked.copy()
        audit.insert(0, "audit_only", True)
        audit.to_csv(audit_path, index=False)

        md = [
            "# W-subspace controls summary",
            "",
            f"- triplet_mode: {spec.triplet_mode}",
            f"- source_dim: {spec.source_dim}",
            f"- models: {spec.models}",
            f"- N configs: {len(df)}",
            f"- total compute: {total_seconds:.1f}s",
            "",
            "## Best per target sensitivity (validation-selected)",
            "",
        ]
        for target in spec.target_sens:
            sub = df[df.target_sensitivity == target]
            if sub.empty:
                md.append(f"- target={target}: no feasible configs")
                continue
            best = sub.sort_values(["val_specificity", "val_sensitivity"], ascending=[False, False]).iloc[0]
            md.append(
                f"- target={target}: {best.model} beta={best.beta} gamma={best.gamma} C={best.C} "
                f"-> val(spec={best.val_specificity:.3f} sens={best.val_sensitivity:.3f}) "
                f"test(spec={best.test_specificity:.3f} sens={best.test_sensitivity:.3f} AUC={best.test_auc:.3f})"
            )
        summary_md.write_text("\n".join(md), encoding="utf-8")

    configs_path.write_text(json.dumps(configs_expanded, indent=2), encoding="utf-8")
    return {"n_rows": len(results), "out": str(out)}


def main(argv: list[str] | None = None) -> int:
    spec = parse_args(argv)
    run(spec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
