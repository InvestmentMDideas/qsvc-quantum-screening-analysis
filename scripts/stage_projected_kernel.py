"""Projected quantum-kernel sweep for TITAN-SR.

This stage evaluates Huang et al.'s projected kernel for the existing diagonal
Rz / linear-ZZ feature family. It deliberately does not refit transformer,
PCA, or scaler artifacts. Features must already exist under:

    <features-source>/features/n_<n>/X_train.npy
    <features-source>/features/n_<n>/X_val.npy
    <features-source>/features/n_<n>/X_test.npy

Selection is validation-only. Test metrics are written for the final readout,
but validation_ranked_results.csv is sorted without using any test column.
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
from sklearn.svm import SVC

from qsvc_pipeline.diagnostics import kernel_summary
from qsvc_pipeline.metrics import classification_metrics_at_threshold
from qsvc_pipeline.quantum.projected_kernel import (
    ProjectedKernelConfig,
    build_projected_kernel_from_c,
    compute_c_vector,
)
from qsvc_pipeline.threshold import find_threshold_for_target_recall

STAGE = "projected_kernel"

RESULT_COLUMNS = [
    "stage",
    "n_qubits",
    "alpha",
    "gamma",
    "C",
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
    "min_eigenvalue",
    "train_size",
    "val_size",
    "test_size",
    "runtime_seconds",
    "interaction",
    "topology",
    "single_phase_source",
    "pair_phase_source",
    "lambda_bound",
    "features_dir",
    "val_scores_path",
    "test_scores_path",
]

DIAGNOSTIC_COLUMNS = [
    "stage",
    "n_qubits",
    "alpha",
    "gamma",
    "interaction",
    "topology",
    "single_phase_source",
    "pair_phase_source",
    "lambda_bound",
    "kernel_seconds",
    "n_rows",
    "n_cols",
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
]

ALIGNMENT_COLUMNS = [
    "stage",
    "n_qubits",
    "alpha",
    "gamma",
    "kernel_alignment",
    "delta_K",
    "same_class_mean",
    "opposite_class_mean",
    "support_vector_fraction",
    "support_vector_fraction_min",
    "support_vector_fraction_max",
    "effective_rank",
    "min_eigenvalue",
    "fidelity_best_alignment",
]

VALIDATION_SORT_KEYS = [
    ("threshold_target", True),
    ("val_specificity", False),
    ("val_recall", False),
    ("val_auc", False),
    ("kernel_alignment", False),
    ("support_vector_fraction", True),
]


@dataclass(frozen=True)
class RunSpec:
    artifact_root: Path
    features_source: Path
    out_dir: Path
    n_list: list[int]
    alphas: list[float]
    gammas: list[float]
    C_list: list[float]
    threshold_targets: list[float]
    interaction: str
    topology: str
    single_phase_source: str
    pair_phase_source: str
    lambda_bound: float | None
    block_size: int
    dtype: str
    raw_argv: list[str] = field(default_factory=list)


def parse_args(argv: list[str] | None = None) -> RunSpec:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact-root", type=Path, default=Path("artifacts/titan_run_6000"))
    p.add_argument("--features-source", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("artifacts/stage_projected_kernel"))
    p.add_argument("--n-list", nargs="+", type=int, default=[12, 16, 20, 24, 32])
    p.add_argument("--alphas", nargs="+", type=float, default=[0.25, 0.30, 0.35, 0.40])
    p.add_argument("--gammas", nargs="+", type=float, default=[0.1, 0.5, 1.0, 2.0, 5.0])
    p.add_argument("--C-list", nargs="+", type=float, default=[0.3, 1.0, 3.0])
    p.add_argument("--threshold-targets", nargs="+", type=float, default=[0.990, 0.995, 1.000])
    p.add_argument("--interaction", choices=["centered_product", "bounded_centered_product"], default="centered_product")
    p.add_argument("--topology", choices=["linear"], default="linear")
    p.add_argument("--single-phase-source", choices=["x", "q"], default="x")
    p.add_argument("--pair-phase-source", choices=["x", "q"], default="q")
    p.add_argument("--lambda-bound", type=float, default=None)
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--dtype", choices=["complex64", "complex128"], default="complex128")
    args = p.parse_args(argv)

    return RunSpec(
        artifact_root=args.artifact_root.resolve(),
        features_source=args.features_source.resolve(),
        out_dir=args.out.resolve(),
        n_list=list(args.n_list),
        alphas=list(args.alphas),
        gammas=list(args.gammas),
        C_list=list(args.C_list),
        threshold_targets=list(args.threshold_targets),
        interaction=args.interaction,
        topology=args.topology,
        single_phase_source=args.single_phase_source,
        pair_phase_source=args.pair_phase_source,
        lambda_bound=args.lambda_bound,
        block_size=int(args.block_size),
        dtype=args.dtype,
        raw_argv=list(argv) if argv is not None else sys.argv[1:],
    )


def setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("stage_projected_kernel")
    logger.setLevel(logging.INFO)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_dir / "stage_projected_kernel.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def feature_root(features_source: Path) -> Path:
    candidate = features_source / "features"
    return candidate if candidate.exists() else features_source


def feature_dir_for(root: Path, n: int) -> Path:
    return root / f"n_{n}"


def validate_feature_source(features_source: Path, n_list: list[int]) -> dict[int, Path]:
    root = feature_root(features_source)
    paths: dict[int, Path] = {}
    missing: list[str] = []
    for n in n_list:
        d = feature_dir_for(root, n)
        needed = [d / "X_train.npy", d / "X_val.npy", d / "X_test.npy"]
        absent = [str(p) for p in needed if not p.exists()]
        if absent:
            missing.extend(absent)
        else:
            paths[n] = d
    if missing:
        msg = "Missing cached projected-kernel feature files; refusing to refit:\n" + "\n".join(missing)
        raise FileNotFoundError(msg)
    return paths


def load_features(features_dir: Path, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_train = np.load(features_dir / "X_train.npy")
    X_val = np.load(features_dir / "X_val.npy")
    X_test = np.load(features_dir / "X_test.npy")
    for name, arr in [("X_train", X_train), ("X_val", X_val), ("X_test", X_test)]:
        if arr.ndim != 2 or arr.shape[1] != n:
            raise ValueError(f"{features_dir}/{name}.npy has shape {arr.shape}, expected (*, {n})")
    return X_train, X_val, X_test


def load_labels(artifact_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split_dir = artifact_root / "splits"
    y_train = pd.read_csv(split_dir / "train.csv")["label"].astype(int).to_numpy()
    y_val = pd.read_csv(split_dir / "validation.csv")["label"].astype(int).to_numpy()
    y_test = pd.read_csv(split_dir / "test.csv")["label"].astype(int).to_numpy()
    return y_train, y_val, y_test


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})


def safe_name(value: float) -> str:
    return str(value).replace(".", "p").replace("-", "m")


def load_fidelity_best_alignment(features_source: Path) -> dict[int, float]:
    """Read best fidelity alignments from stage_tn_highn-style diagnostic files."""
    candidates = [features_source / "kernel_diagnostics.csv"]
    parent = features_source.parent
    for path in parent.glob(f"{features_source.name}*"):
        cand = path / "kernel_diagnostics.csv"
        if cand not in candidates and cand.exists():
            candidates.append(cand)

    best: dict[int, float] = {}
    for path in candidates:
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        n_col = "n_components" if "n_components" in df.columns else "n_qubits"
        align_col = "kernel_target_alignment" if "kernel_target_alignment" in df.columns else "kernel_alignment"
        if n_col not in df.columns or align_col not in df.columns:
            continue
        for n, group in df.groupby(n_col):
            vals = pd.to_numeric(group[align_col], errors="coerce").dropna()
            if len(vals):
                n_int = int(n)
                best[n_int] = max(best.get(n_int, float("-inf")), float(vals.max()))
    return best


def make_alignment_plot(alignment_csv: Path, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(alignment_csv)
    proj = (
        df.groupby("n_qubits", as_index=False)["kernel_alignment"]
        .max()
        .sort_values("n_qubits")
    )
    fid = (
        df[["n_qubits", "fidelity_best_alignment"]]
        .dropna()
        .groupby("n_qubits", as_index=False)["fidelity_best_alignment"]
        .max()
        .sort_values("n_qubits")
    )

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(proj["n_qubits"], proj["kernel_alignment"], marker="o", label="Projected best")
    if not fid.empty:
        ax.plot(fid["n_qubits"], fid["fidelity_best_alignment"], marker="s", label="Fidelity best")
    ax.set_xlabel("n qubits")
    ax.set_ylabel("Kernel-target alignment")
    ax.set_title("Projected vs fidelity alignment")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def run(spec: RunSpec) -> dict[str, Any]:
    logger = setup_logging(spec.out_dir)
    logger.info("Starting projected-kernel sweep")
    logger.info("argv=%s", spec.raw_argv)
    logger.info("artifact_root=%s", spec.artifact_root)
    logger.info("features_source=%s", spec.features_source)

    feature_dirs = validate_feature_source(spec.features_source, spec.n_list)
    y_train, y_val, y_test = load_labels(spec.artifact_root)
    logger.info(
        "labels train=%d val=%d test=%d pos=(%d,%d,%d)",
        len(y_train), len(y_val), len(y_test),
        int(y_train.sum()), int(y_val.sum()), int(y_test.sum()),
    )

    scores_dir = spec.out_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)

    fidelity_best = load_fidelity_best_alignment(spec.features_source)
    results: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    alignment_rows: list[dict[str, Any]] = []
    configs: list[dict[str, Any]] = []
    total_t0 = time.time()

    for n in spec.n_list:
        X_train, X_val, X_test = load_features(feature_dirs[n], n)
        if len(X_train) != len(y_train) or len(X_val) != len(y_val) or len(X_test) != len(y_test):
            raise ValueError(
                f"Feature/label size mismatch for n={n}: "
                f"{X_train.shape}, {X_val.shape}, {X_test.shape} vs "
                f"{len(y_train)}, {len(y_val)}, {len(y_test)}"
            )
        logger.info("[n=%d] features train=%s val=%s test=%s", n, X_train.shape, X_val.shape, X_test.shape)

        for alpha in spec.alphas:
            cfg_no_gamma = ProjectedKernelConfig(
                n_qubits=n,
                alpha=alpha,
                interaction=spec.interaction,
                lambda_bound=spec.lambda_bound,
                topology=spec.topology,
                gamma=1.0,
                single_phase_source=spec.single_phase_source,
                pair_phase_source=spec.pair_phase_source,
                dtype=spec.dtype,
            )
            c_train = compute_c_vector(X_train, cfg_no_gamma)
            c_val = compute_c_vector(X_val, cfg_no_gamma)
            c_test = compute_c_vector(X_test, cfg_no_gamma)

            for gamma in spec.gammas:
                kernel_t0 = time.time()
                K_train = build_projected_kernel_from_c(c_train, c_train, gamma, block_size=spec.block_size)
                K_val = build_projected_kernel_from_c(c_val, c_train, gamma, block_size=spec.block_size)
                K_test = build_projected_kernel_from_c(c_test, c_train, gamma, block_size=spec.block_size)
                kernel_seconds = time.time() - kernel_t0

                summary = kernel_summary(K_train, y_train)
                diag = {
                    "stage": STAGE,
                    "n_qubits": n,
                    "alpha": alpha,
                    "gamma": gamma,
                    "interaction": spec.interaction,
                    "topology": spec.topology,
                    "single_phase_source": spec.single_phase_source,
                    "pair_phase_source": spec.pair_phase_source,
                    "lambda_bound": spec.lambda_bound,
                    "kernel_seconds": kernel_seconds,
                    **summary.to_dict(),
                }
                diagnostics.append(diag)
                logger.info(
                    "[n=%d alpha=%.3f gamma=%.3f] kernel %.2fs align=%.4f delta_K=%.5f offdiag=%.4f+-%.4f",
                    n, alpha, gamma, kernel_seconds,
                    summary.kernel_target_alignment, summary.class_separation,
                    summary.off_diag_mean, summary.off_diag_std,
                )

                sv_fractions: list[float] = []
                for C in spec.C_list:
                    fit_t0 = time.time()
                    svc = SVC(kernel="precomputed", C=C, cache_size=2048)
                    svc.fit(K_train, y_train)
                    fit_seconds = time.time() - fit_t0
                    sv_fraction = float(len(svc.support_) / len(y_train))
                    sv_fractions.append(sv_fraction)
                    val_scores = svc.decision_function(K_val)
                    test_scores = svc.decision_function(K_test)

                    for target in spec.threshold_targets:
                        stem = (
                            f"n_{n}_alpha_{safe_name(alpha)}_gamma_{safe_name(gamma)}_"
                            f"C_{safe_name(C)}_target_{safe_name(target)}"
                        )
                        val_scores_path = scores_dir / f"{stem}_val_scores.npy"
                        test_scores_path = scores_dir / f"{stem}_test_scores.npy"
                        np.save(val_scores_path, val_scores)
                        np.save(test_scores_path, test_scores)

                        threshold = find_threshold_for_target_recall(
                            y_val,
                            val_scores,
                            target_recall=target,
                        )
                        val_metrics = classification_metrics_at_threshold(y_val, val_scores, threshold.threshold)
                        test_metrics = classification_metrics_at_threshold(y_test, test_scores, threshold.threshold)
                        row = {
                            "stage": STAGE,
                            "n_qubits": n,
                            "alpha": alpha,
                            "gamma": gamma,
                            "C": C,
                            "threshold_target": target,
                            "threshold": threshold.threshold,
                            "val_recall": val_metrics["recall"],
                            "val_specificity": val_metrics["specificity"],
                            "val_precision": val_metrics["precision"],
                            "val_auc": val_metrics["roc_auc"],
                            "val_auprc": val_metrics["average_precision"],
                            "test_recall": test_metrics["recall"],
                            "test_specificity": test_metrics["specificity"],
                            "test_precision": test_metrics["precision"],
                            "test_auc": test_metrics["roc_auc"],
                            "test_auprc": test_metrics["average_precision"],
                            "test_false_negatives": int(test_metrics["fn"]),
                            "test_false_positives": int(test_metrics["fp"]),
                            "support_vector_fraction": sv_fraction,
                            "kernel_offdiag_mean": summary.off_diag_mean,
                            "kernel_offdiag_std": summary.off_diag_std,
                            "kernel_alignment": summary.kernel_target_alignment,
                            "delta_K": summary.class_separation,
                            "same_class_mean": summary.same_class_mean,
                            "opposite_class_mean": summary.opposite_class_mean,
                            "effective_rank": summary.effective_rank,
                            "min_eigenvalue": summary.min_eigenvalue,
                            "train_size": int(len(y_train)),
                            "val_size": int(len(y_val)),
                            "test_size": int(len(y_test)),
                            "runtime_seconds": float(kernel_seconds + fit_seconds),
                            "interaction": spec.interaction,
                            "topology": spec.topology,
                            "single_phase_source": spec.single_phase_source,
                            "pair_phase_source": spec.pair_phase_source,
                            "lambda_bound": spec.lambda_bound,
                            "features_dir": str(feature_dirs[n]),
                            "val_scores_path": str(val_scores_path),
                            "test_scores_path": str(test_scores_path),
                        }
                        results.append(row)
                        configs.append(
                            {
                                "n_qubits": n,
                                "alpha": alpha,
                                "gamma": gamma,
                                "C": C,
                                "threshold_target": target,
                                "interaction": spec.interaction,
                                "topology": spec.topology,
                            }
                        )

                alignment_rows.append(
                    {
                        "stage": STAGE,
                        "n_qubits": n,
                        "alpha": alpha,
                        "gamma": gamma,
                        "kernel_alignment": summary.kernel_target_alignment,
                        "delta_K": summary.class_separation,
                        "same_class_mean": summary.same_class_mean,
                        "opposite_class_mean": summary.opposite_class_mean,
                        "support_vector_fraction": float(np.mean(sv_fractions)),
                        "support_vector_fraction_min": float(np.min(sv_fractions)),
                        "support_vector_fraction_max": float(np.max(sv_fractions)),
                        "effective_rank": summary.effective_rank,
                        "min_eigenvalue": summary.min_eigenvalue,
                        "fidelity_best_alignment": fidelity_best.get(n, np.nan),
                    }
                )

                del K_train, K_val, K_test

    results_path = spec.out_dir / "results.csv"
    diagnostics_path = spec.out_dir / "kernel_diagnostics.csv"
    ranked_path = spec.out_dir / "validation_ranked_results.csv"
    best_path = spec.out_dir / "best_by_validation_target.csv"
    alignment_path = spec.out_dir / "alignment_vs_n.csv"
    plot_path = spec.out_dir / "alignment_vs_n.png"
    configs_path = spec.out_dir / "configs_expanded.json"

    write_csv(results_path, RESULT_COLUMNS, results)
    write_csv(diagnostics_path, DIAGNOSTIC_COLUMNS, diagnostics)
    write_csv(alignment_path, ALIGNMENT_COLUMNS, alignment_rows)
    configs_path.write_text(json.dumps(configs, indent=2), encoding="utf-8")

    results_df = pd.DataFrame(results)
    ranked = results_df.sort_values(
        [
            "threshold_target",
            "val_specificity",
            "val_recall",
            "val_auc",
            "kernel_alignment",
            "support_vector_fraction",
        ],
        ascending=[True, False, False, False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranked.to_csv(ranked_path, index=False)
    best = ranked.groupby("threshold_target", as_index=False, sort=True).head(1).reset_index(drop=True)
    best.to_csv(best_path, index=False)

    try:
        make_alignment_plot(alignment_path, plot_path)
    except Exception as exc:
        logger.exception("Failed to write alignment plot: %s", exc)
        raise

    total_seconds = time.time() - total_t0
    logger.info("Wrote %d result rows and %d diagnostic rows in %.1fs", len(results), len(diagnostics), total_seconds)
    logger.info("results=%s", results_path)
    logger.info("best=%s", best_path)
    logger.info("alignment=%s", alignment_path)
    logger.info("plot=%s", plot_path)

    return {
        "results_path": str(results_path),
        "diagnostics_path": str(diagnostics_path),
        "ranked_path": str(ranked_path),
        "best_path": str(best_path),
        "alignment_path": str(alignment_path),
        "plot_path": str(plot_path),
        "n_results": len(results),
        "n_diagnostics": len(diagnostics),
        "runtime_seconds": total_seconds,
    }


def main(argv: list[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
