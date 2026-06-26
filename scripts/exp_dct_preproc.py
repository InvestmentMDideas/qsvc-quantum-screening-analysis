"""DCT / random-rotation preprocessing controls for centered_product transfer kernel.

Per Tyler's Prompt 3 spec: PCA(source_dim) is fit on training embeddings only,
then a post-PCA transform from {plain_pca, dct_after_pca, lowpass_idct,
random_rotation} reduces to n_qubits dimensions. Phase scaling to [-pi, pi] is
fit on train only. The centered_product transfer kernel is then evaluated per
(n_qubits, preproc, alpha) and an SVC(precomputed) is fit for each C, with
thresholds tuned on validation only at each target sensitivity.

Outputs:
  results.csv
  kernel_diagnostics.csv
  validation_ranked_results.csv
  test_audit_only.csv
  configs_expanded.json
  preproc_winner_summary.md
  logs/exp_dct_preproc.log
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
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.svm import SVC

from qsvc_pipeline.analysis.threshold_frontier import (
    confusion_at_threshold,
    frontier_table,
    select_threshold_for_sensitivity,
)
from qsvc_pipeline.diagnostics import kernel_summary
from qsvc_pipeline.experiments.feature_cache import ensure_labels_and_splits
from qsvc_pipeline.preprocessing.dct_features import (
    DCTPreprocConfig,
    fit_scale_train_only,
    transform_from_pca_matrix,
)
from qsvc_pipeline.quantum.transfer_kernel import (
    TransferKernelConfig,
    build_train_transfer_kernel,
    build_transfer_kernel,
)
from qsvc_pipeline.quantum.transfer_line import class_conditional_kernel_stats

STAGE_TAG = "exp_dct_preproc"

PREPROC_CHOICES = ("plain_pca", "dct_after_pca", "lowpass_idct", "random_rotation")


RESULT_COLUMNS = [
    "stage",
    "n_qubits",
    "alpha",
    "preproc",
    "source_dim",
    "C",
    "class_weight",
    "target_sensitivity",
    "threshold",
    "val_sensitivity",
    "val_specificity",
    "val_auc",
    "val_ap",
    "test_sensitivity",
    "test_specificity",
    "test_auc",
    "test_ap",
    "test_fp",
    "test_fn",
    "support_vector_fraction",
    "kernel_alignment",
    "delta_K",
    "train_size",
    "val_size",
    "test_size",
    "runtime_seconds",
]


DIAGNOSTICS_COLUMNS = [
    "stage",
    "n_qubits",
    "preproc",
    "source_dim",
    "alpha",
    "kernel_alignment",
    "delta_K",
    "offdiag_mean",
    "offdiag_std",
    "same_class_mean",
    "opposite_class_mean",
    "min_eigenvalue",
    "max_eigenvalue",
    "effective_rank",
    "kernel_seconds",
]


@dataclass
class RunSpec:
    artifact_root: Path
    config_path: Path
    save_dir: Path
    preproc_kinds: list[str]
    source_dim: int
    n_list: list[int]
    alphas: list[float]
    m_grid: list[int]
    C_list: list[float]
    target_sens: list[float]
    block_size: int
    seed: int
    scaling_range: tuple[float, float]
    raw_argv: list[str] = field(default_factory=list)


def _load_config_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def parse_args(argv: list[str] | None = None) -> RunSpec:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/titan_run_6000"))
    parser.add_argument("--config", type=Path, default=Path("configs/titan_6000.yaml"))
    parser.add_argument(
        "--preproc",
        nargs="+",
        choices=list(PREPROC_CHOICES),
        default=list(PREPROC_CHOICES),
    )
    parser.add_argument("--source-dim", type=int, default=24)
    parser.add_argument("--n-qubits", type=int, nargs="+", default=[16, 18, 20, 22, 24])
    parser.add_argument("--alpha", dest="alphas", type=float, nargs="+", default=[0.25, 0.3125])
    parser.add_argument("--m-grid", type=int, nargs="+", default=[6000])
    parser.add_argument("--C-list", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    parser.add_argument("--target-sens", type=float, nargs="+", default=[0.90, 0.92, 0.95, 0.97, 0.99])
    parser.add_argument("--save-dir", type=Path, default=Path("artifacts/exp_dct_controls"))
    parser.add_argument("--block-size", type=int, default=256)
    args = parser.parse_args(argv)

    cfg = _load_config_yaml(args.config)
    sr_raw = cfg.get("compression", {}).get("scaler_range", [-np.pi, np.pi])
    scaling_range = (float(sr_raw[0]), float(sr_raw[1]))
    seed = int(cfg.get("project", {}).get("seed", 42))

    return RunSpec(
        artifact_root=args.artifact_root.resolve(),
        config_path=args.config.resolve(),
        save_dir=args.save_dir.resolve(),
        preproc_kinds=list(args.preproc),
        source_dim=int(args.source_dim),
        n_list=list(args.n_qubits),
        alphas=list(args.alphas),
        m_grid=list(args.m_grid),
        C_list=list(args.C_list),
        target_sens=list(args.target_sens),
        block_size=int(args.block_size),
        seed=seed,
        scaling_range=scaling_range,
        raw_argv=list(argv) if argv is not None else sys.argv[1:],
    )


def _setup_logging(save_dir: Path) -> logging.Logger:
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "logs").mkdir(exist_ok=True)
    logger = logging.getLogger("exp_dct_preproc")
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fh = logging.FileHandler(save_dir / "logs" / "exp_dct_preproc.log", mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(sh)
    return logger


def _load_raw_embeddings(artifact_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    logger = _setup_logging(spec.save_dir)
    logger.info("Starting %s | %s", STAGE_TAG, spec.raw_argv)
    logger.info(
        "preproc=%s source_dim=%d n_list=%s alphas=%s C=%s target_sens=%s",
        spec.preproc_kinds, spec.source_dim, spec.n_list, spec.alphas, spec.C_list, spec.target_sens,
    )

    # m-grid: only m=6000 is supported in this script. Filter and warn on others.
    valid_m = [m for m in spec.m_grid if m == 6000]
    if not valid_m:
        logger.warning("m-grid %s contains no supported values (only 6000); proceeding with 6000.", spec.m_grid)

    y_train, y_val, y_test = ensure_labels_and_splits(spec.artifact_root)
    logger.info(
        "labels: train=%d (pos %d) val=%d (pos %d) test=%d (pos %d)",
        len(y_train), int(y_train.sum()),
        len(y_val), int(y_val.sum()),
        len(y_test), int(y_test.sum()),
    )

    raw_train, raw_val, raw_test = _load_raw_embeddings(spec.artifact_root)
    logger.info(
        "raw embeddings: train=%s val=%s test=%s",
        raw_train.shape, raw_val.shape, raw_test.shape,
    )
    if raw_train.shape[1] < spec.source_dim:
        raise ValueError(
            f"raw embedding dim {raw_train.shape[1]} < source_dim {spec.source_dim}",
        )

    # Fit PCA(source_dim) once on train embeddings; reuse across all (n, preproc, alpha).
    pca = PCA(n_components=spec.source_dim, random_state=spec.seed)
    pca_train = pca.fit_transform(raw_train)
    pca_val = pca.transform(raw_val)
    pca_test = pca.transform(raw_test)
    logger.info(
        "PCA(n=%d) explained variance ratio sum=%.4f",
        spec.source_dim, float(pca.explained_variance_ratio_.sum()),
    )

    results: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    configs_expanded: list[dict[str, Any]] = []

    for n in spec.n_list:
        if n > spec.source_dim:
            logger.warning("Skipping n=%d (> source_dim=%d)", n, spec.source_dim)
            continue
        for preproc in spec.preproc_kinds:
            preproc_cfg = DCTPreprocConfig(
                kind=preproc,
                source_dim=spec.source_dim,
                out_dim=n,
                lowpass_keep=None,
                random_state=spec.seed,
                scaling_range=spec.scaling_range,
                standardize_before_phase=False,
            )
            X_train_pre = transform_from_pca_matrix(pca_train, preproc_cfg)
            X_val_pre = transform_from_pca_matrix(pca_val, preproc_cfg)
            X_test_pre = transform_from_pca_matrix(pca_test, preproc_cfg)
            X_train, X_val, X_test, _scalers = fit_scale_train_only(
                X_train_pre, X_val_pre, X_test_pre, preproc_cfg,
            )
            logger.info(
                "[n=%d preproc=%s] features train=%s val=%s test=%s",
                n, preproc, X_train.shape, X_val.shape, X_test.shape,
            )

            for alpha in spec.alphas:
                tcfg = TransferKernelConfig(
                    n_qubits=n,
                    alpha=alpha,
                    interaction="centered_product",
                    lambda_bound=None,
                    single_phase_source="x",
                    pair_phase_source="x",
                    dtype="complex128",
                    topology="linear",
                    reps=1,
                )
                t0 = time.time()
                K_train = build_train_transfer_kernel(X_train, tcfg, block_size=spec.block_size)
                K_val = build_transfer_kernel(X_val, X_train, tcfg, symmetric=False, block_size=spec.block_size)
                K_test = build_transfer_kernel(X_test, X_train, tcfg, symmetric=False, block_size=spec.block_size)
                kernel_seconds = time.time() - t0
                stats = class_conditional_kernel_stats(K_train, y_train)
                summary = kernel_summary(K_train, y_train)
                logger.info(
                    "[n=%d preproc=%s alpha=%g] kernels %.2fs align=%.3f deltaK=%.4f",
                    n, preproc, alpha, kernel_seconds,
                    stats["kernel_alignment"], stats["delta_K"],
                )
                diagnostics.append({
                    "stage": STAGE_TAG,
                    "n_qubits": n,
                    "preproc": preproc,
                    "source_dim": spec.source_dim,
                    "alpha": alpha,
                    "kernel_seconds": kernel_seconds,
                    **stats,
                })

                for C in spec.C_list:
                    cw = None
                    cw_tag = "none"
                    fit_t0 = time.time()
                    svc = SVC(kernel="precomputed", C=C, class_weight=cw, cache_size=2048)
                    svc.fit(K_train, y_train)
                    fit_seconds = time.time() - fit_t0
                    val_scores = svc.decision_function(K_val)
                    test_scores = svc.decision_function(K_test)
                    sv_fraction = float(len(svc.support_) / len(y_train))

                    try:
                        val_auc = float(roc_auc_score(y_val, val_scores))
                        val_ap = float(average_precision_score(y_val, val_scores))
                        test_auc = float(roc_auc_score(y_test, test_scores))
                        test_ap = float(average_precision_score(y_test, test_scores))
                    except Exception:
                        val_auc = val_ap = test_auc = test_ap = float("nan")

                    vf = frontier_table(y_val, val_scores)
                    for target in spec.target_sens:
                        cfg_row = {
                            "stage": STAGE_TAG,
                            "n_qubits": n,
                            "alpha": alpha,
                            "preproc": preproc,
                            "source_dim": spec.source_dim,
                            "C": C,
                            "class_weight": cw_tag,
                            "target_sensitivity": target,
                        }
                        configs_expanded.append(dict(cfg_row))

                        sel = select_threshold_for_sensitivity(vf, target)
                        if sel is None:
                            logger.info(
                                "  C=%g target=%.3f: infeasible on validation", C, target,
                            )
                            continue
                        tm = confusion_at_threshold(y_test, test_scores, sel["threshold"])
                        row = {
                            **cfg_row,
                            "threshold": sel["threshold"],
                            "val_sensitivity": sel["sensitivity"],
                            "val_specificity": sel["specificity"],
                            "val_auc": val_auc,
                            "val_ap": val_ap,
                            "test_sensitivity": tm["sensitivity"],
                            "test_specificity": tm["specificity"],
                            "test_auc": test_auc,
                            "test_ap": test_ap,
                            "test_fp": tm["fp"],
                            "test_fn": tm["fn"],
                            "support_vector_fraction": sv_fraction,
                            "kernel_alignment": stats["kernel_alignment"],
                            "delta_K": stats["delta_K"],
                            "train_size": int(len(y_train)),
                            "val_size": int(len(y_val)),
                            "test_size": int(len(y_test)),
                            "runtime_seconds": float(kernel_seconds + fit_seconds),
                        }
                        results.append(row)
                del K_train, K_val, K_test

    out = spec.save_dir
    results_path = out / "results.csv"
    diag_path = out / "kernel_diagnostics.csv"
    ranked_path = out / "validation_ranked_results.csv"
    audit_path = out / "test_audit_only.csv"
    summary_md = out / "preproc_winner_summary.md"
    configs_path = out / "configs_expanded.json"

    _write_csv(results_path, RESULT_COLUMNS, results)
    _write_csv(diag_path, DIAGNOSTICS_COLUMNS, diagnostics)
    df = pd.DataFrame(results)
    if not df.empty:
        sort_keys = ["target_sensitivity", "val_specificity", "val_sensitivity", "val_auc", "support_vector_fraction"]
        ascending = [True, False, False, False, True]
        ranked = df.sort_values(sort_keys, ascending=ascending, kind="mergesort").reset_index(drop=True)
        ranked.to_csv(ranked_path, index=False)
        audit = ranked.copy()
        audit.insert(0, "audit_only", True)
        audit.to_csv(audit_path, index=False)

        md_lines = [
            "# DCT preprocessing winner summary",
            "",
            f"- N rows: {len(df)}",
            f"- preproc kinds: {spec.preproc_kinds}",
            f"- source_dim: {spec.source_dim}",
            f"- n_qubits: {spec.n_list}",
            f"- alphas: {spec.alphas}",
            f"- target sensitivities: {spec.target_sens}",
            "",
            "## Winner per target sensitivity (validation-selected)",
            "",
        ]
        for target in spec.target_sens:
            sub = df[df["target_sensitivity"] == target].sort_values(
                ["val_specificity", "val_sensitivity", "val_auc"],
                ascending=[False, False, False],
            ).head(1)
            if sub.empty:
                md_lines.append(f"- target={target}: no feasible config")
                continue
            r = sub.iloc[0]
            md_lines.append(
                f"- target={target}: preproc={r.preproc} n={int(r.n_qubits)} "
                f"alpha={r.alpha} C={r.C} -> val(spec={r.val_specificity:.4f} "
                f"sens={r.val_sensitivity:.4f}) | test(spec={r.test_specificity:.4f} "
                f"sens={r.test_sensitivity:.4f} AUC={r.test_auc:.4f})"
            )
        md_lines.append("")
        md_lines.append("## Mean val_specificity per preproc (across all configs)")
        md_lines.append("")
        if not df.empty:
            preproc_summary = (
                df.groupby("preproc")["val_specificity"].mean().sort_values(ascending=False)
            )
            for name, val in preproc_summary.items():
                md_lines.append(f"- {name}: {val:.4f}")
        summary_md.write_text("\n".join(md_lines), encoding="utf-8")
    else:
        summary_md.write_text("# DCT preprocessing winner summary\n\nNo results produced.\n", encoding="utf-8")

    configs_path.write_text(json.dumps(configs_expanded, indent=2), encoding="utf-8")

    logger.info("wrote %d result rows, %d diagnostics rows", len(results), len(diagnostics))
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
