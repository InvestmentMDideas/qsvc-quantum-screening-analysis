"""Kernel spectral diagnostics across quantum and classical kernel families.

For each (model, n_qubits, alpha) combination this script:
  1. Loads training features (cached PCA when available, else fits fresh).
  2. Subsamples ``M`` rows for spectrum analysis.
  3. Builds the kernel matrix.
  4. Runs exact eigendecomposition (when M <= --exact-max-m) and SLQ spectrum.
  5. Saves eigenvalues, spectral density figures, summary CSV, and run config.

Selection logic does not apply — this is a diagnostic sweep.

Models:
  quantum_transfer        Exact transfer-matrix kernel, centered_product
  quantum_bounded         Exact transfer-matrix kernel, bounded_sin_product
  classical_rbf           sklearn.metrics.pairwise.rbf_kernel on PCA features
  classical_linear768     Linear kernel on raw 768-d embeddings (X @ X.T)

Outputs (under --save-dir):
  kernel_spectrum_results.csv
  eigs/eigs_{model}_n{n}_alpha{alpha}.npy
  figures/spectral_density_{model}_n{n}_alpha{alpha}.png
  figures/effective_rank_vs_n.png
  figures/near_zero_mass_summary.png
  run_config.json
  logs/exp_kernel_spectrum.log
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
import yaml
from sklearn.metrics.pairwise import rbf_kernel

from qsvc_pipeline.diagnostics_pkg.kernel_spectrum import (
    SLQConfig,
    dense_matvec,
    exact_spectrum_diagnostics,
    slq_spectrum,
)
from qsvc_pipeline.experiments.feature_cache import (
    ensure_labels_and_splits,
    load_or_build_pca_features,
)
from qsvc_pipeline.quantum.transfer_kernel import (
    TransferKernelConfig,
    build_train_transfer_kernel,
)


STAGE_TAG = "exp_kernel_spectrum"

VALID_MODELS = (
    "quantum_transfer",
    "quantum_bounded",
    "classical_rbf",
    "classical_linear768",
)

RESULT_COLUMNS = [
    "stage",
    "model",
    "n_qubits",
    "alpha",
    "M",
    "kernel_seconds",
    "exact_used",
    "min_eigenvalue",
    "max_eigenvalue",
    "trace",
    "effective_rank",
    "near_zero_count_1e-8",
    "negative_count_1e-8",
    "condition_proxy",
    "slq_trace_estimate",
    "slq_trace2_estimate",
    "slq_effective_rank_estimate",
    "slq_min_ritz",
    "slq_max_ritz",
    "slq_positive_mass",
    "slq_near_zero_mass_1e-6",
    "slq_near_zero_mass_1e-4",
    "slq_seconds",
    "exact_seconds",
    "features_source",
    "eigs_path",
    "figure_path",
]


@dataclass
class RunSpec:
    artifact_root: Path
    config_path: Path
    save_dir: Path
    models: list[str]
    n_qubits_list: list[int]
    alphas: list[float]
    slq_probes: int
    slq_steps: int
    m: int
    exact_max_m: int
    scaling_range: tuple[float, float]
    seed: int
    raw_argv: list[str] = field(default_factory=list)


def _load_config_yaml(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def parse_args(argv: list[str] | None = None) -> RunSpec:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/titan_run_6000"))
    parser.add_argument("--config", type=Path, default=Path("configs/titan_6000.yaml"))
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(VALID_MODELS),
        default=list(VALID_MODELS),
    )
    parser.add_argument("--n-qubits", type=int, nargs="+", default=[16, 20, 24])
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.25, 0.3125])
    parser.add_argument("--slq-probes", type=int, default=48)
    parser.add_argument("--slq-steps", type=int, default=96)
    parser.add_argument("--m", type=int, default=1500,
                        help="Number of rows for spectrum analysis (subsample of train).")
    parser.add_argument("--exact-max-m", type=int, default=1500,
                        help="If M <= this, also run exact eigendecomposition.")
    parser.add_argument("--save-dir", type=Path, default=Path("artifacts/exp_kernel_spectrum"))
    args = parser.parse_args(argv)

    cfg = _load_config_yaml(args.config)
    sr_raw = cfg.get("compression", {}).get("scaler_range", [-np.pi, np.pi])
    scaling_range = (float(sr_raw[0]), float(sr_raw[1]))
    seed = int(cfg.get("project", {}).get("seed", 42))

    return RunSpec(
        artifact_root=args.artifact_root.resolve(),
        config_path=args.config.resolve(),
        save_dir=args.save_dir.resolve(),
        models=list(args.models),
        n_qubits_list=list(args.n_qubits),
        alphas=list(args.alpha),
        slq_probes=int(args.slq_probes),
        slq_steps=int(args.slq_steps),
        m=int(args.m),
        exact_max_m=int(args.exact_max_m),
        scaling_range=scaling_range,
        seed=seed,
        raw_argv=list(argv) if argv is not None else sys.argv[1:],
    )


def _setup_logging(save_dir: Path) -> logging.Logger:
    save_dir.mkdir(parents=True, exist_ok=True)
    log_dir = save_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / "exp_kernel_spectrum.log"
    logger = logging.getLogger("exp_kernel_spectrum")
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


def _subsample_indices(n_rows: int, m: int, rng: np.random.Generator) -> np.ndarray:
    if m >= n_rows:
        return np.arange(n_rows)
    return rng.choice(n_rows, size=m, replace=False)


def _resolve_feature_dir(spec: RunSpec, n: int) -> Path:
    """Prefer the existing stage_tn_highn feature caches; else write under save_dir."""
    repo_root = spec.artifact_root.parent.parent if spec.artifact_root.parent.name == "artifacts" else None
    artifacts_dir = spec.artifact_root.parent if spec.artifact_root.parent.name == "artifacts" else Path("artifacts")

    candidates = [
        artifacts_dir / "stage_tn_highn" / "features" / f"n_{n}",
        artifacts_dir / "stage_tn_highn_n32" / "features" / f"n_{n}",
    ]
    for cand in candidates:
        if (cand / "X_train.npy").exists() and (cand / "pca.joblib").exists() and (cand / "scaler.joblib").exists():
            return cand
    # Fallback: build/cache into save_dir/features/n_{n}
    return spec.save_dir / "features" / f"n_{n}"


def _load_pca_features(spec: RunSpec, n: int, logger: logging.Logger) -> tuple[np.ndarray, str]:
    feature_dir = _resolve_feature_dir(spec, n)
    bundle = load_or_build_pca_features(
        artifact_root=spec.artifact_root,
        out_dir=feature_dir,
        n_components=n,
        scaling_range=spec.scaling_range,
        random_state=spec.seed,
    )
    logger.info("[n=%d] features source=%s dir=%s shape=%s", n, bundle.source, feature_dir, bundle.X_train.shape)
    return bundle.X_train, bundle.source


def _load_raw_train_embeddings(artifact_root: Path) -> np.ndarray:
    path = artifact_root / "embeddings" / "train.npy"
    if not path.exists():
        raise FileNotFoundError(f"Raw train embeddings not found at {path}")
    return np.load(path)


def _build_kernel(
    model: str,
    n: int,
    alpha: float,
    X_pca_sub: np.ndarray,
    X_raw_sub: np.ndarray | None,
    logger: logging.Logger,
) -> tuple[np.ndarray, float]:
    t0 = time.time()
    if model == "quantum_transfer":
        tcfg = TransferKernelConfig(
            n_qubits=n,
            alpha=alpha,
            interaction="centered_product",
            lambda_bound=None,
        )
        K = build_train_transfer_kernel(X_pca_sub, tcfg)
    elif model == "quantum_bounded":
        tcfg = TransferKernelConfig(
            n_qubits=n,
            alpha=alpha,
            interaction="bounded_sin_product",
            lambda_bound=1.0,
        )
        K = build_train_transfer_kernel(X_pca_sub, tcfg)
    elif model == "classical_rbf":
        gamma = 1.0 / float(X_pca_sub.shape[1])
        K = rbf_kernel(X_pca_sub, X_pca_sub, gamma=gamma)
    elif model == "classical_linear768":
        if X_raw_sub is None:
            raise RuntimeError("classical_linear768 requires raw embeddings")
        K = X_raw_sub @ X_raw_sub.T
    else:
        raise ValueError(f"Unknown model: {model!r}")
    elapsed = time.time() - t0
    logger.info("[model=%s n=%d alpha=%.4f] kernel shape=%s built in %.2fs", model, n, alpha, K.shape, elapsed)
    return np.asarray(K, dtype=np.float64), elapsed


def _save_eigs(eigs_dir: Path, model: str, n: int, alpha: float, eigs: np.ndarray) -> Path:
    eigs_dir.mkdir(parents=True, exist_ok=True)
    path = eigs_dir / f"eigs_{model}_n{n}_alpha{alpha:.4f}.npy"
    np.save(path, eigs)
    return path


def _plot_spectral_density(
    figures_dir: Path,
    model: str,
    n: int,
    alpha: float,
    eigs: np.ndarray,
    logger: logging.Logger,
) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning("matplotlib unavailable, skipping spectral density figure: %s", exc)
        return None

    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / f"spectral_density_{model}_n{n}_alpha{alpha:.4f}.png"
    try:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        finite = eigs[np.isfinite(eigs)]
        axes[0].hist(finite, bins=80, color="steelblue", alpha=0.8)
        axes[0].set_title(f"Eigenvalue histogram\n{model} n={n} alpha={alpha:.4f}")
        axes[0].set_xlabel("eigenvalue")
        axes[0].set_ylabel("count")
        axes[0].grid(alpha=0.3)

        positive = finite[finite > 0]
        if positive.size > 0:
            axes[1].hist(np.log10(positive + 1e-20), bins=80, color="darkorange", alpha=0.8)
            axes[1].set_title("log10(positive eigenvalues)")
            axes[1].set_xlabel("log10(lambda)")
            axes[1].set_ylabel("count")
            axes[1].grid(alpha=0.3)
        else:
            axes[1].text(0.5, 0.5, "no positive eigenvalues", ha="center", va="center", transform=axes[1].transAxes)

        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as exc:
        logger.warning("failed to write spectral density figure for %s n=%d alpha=%.4f: %s",
                       model, n, alpha, exc)
        try:
            plt.close("all")
        except Exception:
            pass
        return None


def _plot_effective_rank_vs_n(figures_dir: Path, rows: list[dict[str, Any]], logger: logging.Logger) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning("matplotlib unavailable, skipping effective_rank_vs_n figure: %s", exc)
        return None

    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / "effective_rank_vs_n.png"
    try:
        fig, ax = plt.subplots(figsize=(8, 5))
        by_model: dict[str, list[tuple[int, float, float]]] = {}
        for row in rows:
            model = row["model"]
            n = int(row["n_qubits"]) if row.get("n_qubits") is not None else 0
            # Use exact effective rank when available, else SLQ.
            er = row.get("effective_rank")
            if er is None or (isinstance(er, float) and np.isnan(er)):
                er = row.get("slq_effective_rank_estimate")
            alpha = float(row.get("alpha") or 0.0)
            if er is None:
                continue
            by_model.setdefault(model, []).append((n, float(er), alpha))

        for model, points in sorted(by_model.items()):
            # Average across alpha at each n for the curve, but also show scatter.
            points_sorted = sorted(points, key=lambda t: (t[0], t[2]))
            xs = [p[0] for p in points_sorted]
            ys = [p[1] for p in points_sorted]
            ax.plot(xs, ys, marker="o", label=model, alpha=0.85)

        ax.set_xlabel("n_qubits (or feature dim)")
        ax.set_ylabel("effective rank")
        ax.set_title("Effective rank vs n_qubits")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as exc:
        logger.warning("failed to write effective_rank_vs_n figure: %s", exc)
        try:
            plt.close("all")
        except Exception:
            pass
        return None


def _plot_near_zero_mass_summary(figures_dir: Path, rows: list[dict[str, Any]], logger: logging.Logger) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning("matplotlib unavailable, skipping near_zero_mass figure: %s", exc)
        return None

    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / "near_zero_mass_summary.png"
    try:
        # Group by model: scatter (n, near_zero_mass_1e-6) and (n, near_zero_mass_1e-4)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
        by_model_6: dict[str, list[tuple[int, float]]] = {}
        by_model_4: dict[str, list[tuple[int, float]]] = {}
        for row in rows:
            model = row["model"]
            n = int(row["n_qubits"]) if row.get("n_qubits") is not None else 0
            m6 = row.get("slq_near_zero_mass_1e-6")
            m4 = row.get("slq_near_zero_mass_1e-4")
            if m6 is not None:
                by_model_6.setdefault(model, []).append((n, float(m6)))
            if m4 is not None:
                by_model_4.setdefault(model, []).append((n, float(m4)))

        for model, pts in sorted(by_model_6.items()):
            pts.sort()
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            axes[0].plot(xs, ys, marker="o", label=model, alpha=0.85)
        axes[0].set_title("SLQ near-zero mass (|lambda| < 1e-6)")
        axes[0].set_xlabel("n_qubits")
        axes[0].set_ylabel("weighted mass")
        axes[0].grid(alpha=0.3)
        axes[0].legend()

        for model, pts in sorted(by_model_4.items()):
            pts.sort()
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            axes[1].plot(xs, ys, marker="o", label=model, alpha=0.85)
        axes[1].set_title("SLQ near-zero mass (|lambda| < 1e-4)")
        axes[1].set_xlabel("n_qubits")
        axes[1].set_ylabel("weighted mass")
        axes[1].grid(alpha=0.3)
        axes[1].legend()

        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as exc:
        logger.warning("failed to write near_zero_mass_summary figure: %s", exc)
        try:
            plt.close("all")
        except Exception:
            pass
        return None


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col) for col in columns})


def run(spec: RunSpec) -> dict[str, Any]:
    logger = _setup_logging(spec.save_dir)
    logger.info("Starting %s | argv=%s", STAGE_TAG, spec.raw_argv)
    logger.info("artifact_root=%s", spec.artifact_root)
    logger.info("config_path=%s", spec.config_path)
    logger.info("save_dir=%s", spec.save_dir)
    logger.info(
        "grid: models=%s n_qubits=%s alphas=%s",
        spec.models, spec.n_qubits_list, spec.alphas,
    )
    logger.info(
        "M=%d exact_max_m=%d slq_probes=%d slq_steps=%d seed=%d",
        spec.m, spec.exact_max_m, spec.slq_probes, spec.slq_steps, spec.seed,
    )

    eigs_dir = spec.save_dir / "eigs"
    figures_dir = spec.save_dir / "figures"
    eigs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Per-(n) feature load: load once per n; reuse across models that need PCA features.
    pca_features_by_n: dict[int, tuple[np.ndarray, str]] = {}

    needs_pca = any(m in ("quantum_transfer", "quantum_bounded", "classical_rbf") for m in spec.models)
    needs_raw = "classical_linear768" in spec.models

    if needs_pca:
        for n in spec.n_qubits_list:
            X_train, src = _load_pca_features(spec, n, logger)
            pca_features_by_n[n] = (X_train, src)

    raw_train: np.ndarray | None = None
    if needs_raw:
        raw_train = _load_raw_train_embeddings(spec.artifact_root)
        logger.info("raw train embeddings shape=%s", raw_train.shape)

    # Shared subsampling: use seed for reproducibility but keep one rng so different
    # combinations all see the same M-row sample (good for cross-model comparison).
    # However, raw embeddings and PCA features must use the SAME row indices since
    # both come from the same train split. So compute the indices once on the
    # smallest available training set size.
    train_size_pca = next(iter(pca_features_by_n.values()))[0].shape[0] if pca_features_by_n else None
    train_size_raw = raw_train.shape[0] if raw_train is not None else None
    candidate_sizes = [s for s in (train_size_pca, train_size_raw) if s is not None]
    if not candidate_sizes:
        raise RuntimeError("No features available for any selected model")
    train_size = min(candidate_sizes)
    rng = np.random.default_rng(spec.seed)
    sub_idx = _subsample_indices(train_size, spec.m, rng)
    M = sub_idx.shape[0]
    logger.info("subsample M=%d from train_size=%d", M, train_size)

    slq_cfg = SLQConfig(
        probes=spec.slq_probes,
        steps=spec.slq_steps,
        random_state=spec.seed,
    )

    rows: list[dict[str, Any]] = []

    for model in spec.models:
        # alpha is only meaningful for quantum kernels.
        alphas_for_model = spec.alphas if model in ("quantum_transfer", "quantum_bounded") else [float("nan")]
        # n only matters for quantum (qubit count) and PCA dim for classical_rbf.
        # For classical_linear768, n does not affect raw embeddings, but we still
        # iterate so the row is comparable; record n_qubits=feature dim of raw.
        if model == "classical_linear768":
            ns_for_model = [int(raw_train.shape[1])] if raw_train is not None else []
            alphas_for_model = [float("nan")]
        else:
            ns_for_model = list(spec.n_qubits_list)

        for n in ns_for_model:
            # Build the subsampled feature matrix this model needs.
            X_pca_sub = None
            if model in ("quantum_transfer", "quantum_bounded", "classical_rbf"):
                if n not in pca_features_by_n:
                    X_train, src = _load_pca_features(spec, n, logger)
                    pca_features_by_n[n] = (X_train, src)
                X_train_full, features_source = pca_features_by_n[n]
                X_pca_sub = X_train_full[sub_idx]
            else:
                features_source = "raw_embeddings"

            X_raw_sub = raw_train[sub_idx] if raw_train is not None else None

            for alpha in alphas_for_model:
                alpha_for_kernel = 0.0 if (model == "classical_rbf" or model == "classical_linear768") else float(alpha)
                try:
                    K, kernel_seconds = _build_kernel(
                        model, n, alpha_for_kernel, X_pca_sub if X_pca_sub is not None else np.empty((0, 0)),
                        X_raw_sub, logger,
                    )
                except Exception as exc:
                    logger.warning("kernel build failed for model=%s n=%d alpha=%s: %s", model, n, alpha, exc)
                    continue

                exact_used = (M <= spec.exact_max_m)
                exact_diag: dict[str, Any] = {}
                exact_seconds = 0.0
                eigs_for_save: np.ndarray
                if exact_used:
                    try:
                        t0 = time.time()
                        S = (K + K.T) / 2.0
                        eigvals = np.linalg.eigvalsh(S)
                        exact_seconds = time.time() - t0
                        exact_diag = exact_spectrum_diagnostics(K)
                        eigs_for_save = eigvals
                        logger.info(
                            "[model=%s n=%d alpha=%s] exact eig in %.2fs min=%.3e max=%.3e eff_rank=%.2f",
                            model, n, f"{alpha:.4f}" if not np.isnan(alpha) else "nan",
                            exact_seconds, exact_diag["min_eigenvalue"], exact_diag["max_eigenvalue"],
                            exact_diag["effective_rank"],
                        )
                    except Exception as exc:
                        logger.warning("exact eigendecomp failed: %s; falling back to SLQ-only", exc)
                        exact_used = False
                        exact_diag = {}
                        eigs_for_save = np.array([])
                else:
                    eigs_for_save = np.array([])

                # SLQ always runs.
                try:
                    t1 = time.time()
                    slq = slq_spectrum(dense_matvec(K), n=K.shape[0], config=slq_cfg)
                    slq_seconds = time.time() - t1
                    logger.info(
                        "[model=%s n=%d alpha=%s] SLQ in %.2fs trace_est=%.3e eff_rank_est=%.2f",
                        model, n, f"{alpha:.4f}" if not np.isnan(alpha) else "nan",
                        slq_seconds, slq["trace_estimate"], slq["effective_rank_estimate"],
                    )
                except Exception as exc:
                    logger.warning("SLQ failed for model=%s n=%d alpha=%s: %s", model, n, alpha, exc)
                    slq = {}
                    slq_seconds = 0.0

                # Save eigenvalues: prefer exact; else SLQ ritz samples.
                if eigs_for_save.size == 0 and slq:
                    eigs_for_save = np.asarray(slq.get("eigenvalue_samples", []), dtype=np.float64)

                alpha_tag = alpha if not (isinstance(alpha, float) and np.isnan(alpha)) else 0.0
                eigs_path = _save_eigs(eigs_dir, model, n, alpha_tag, eigs_for_save)
                figure_path = _plot_spectral_density(figures_dir, model, n, alpha_tag, eigs_for_save, logger)

                row: dict[str, Any] = {
                    "stage": STAGE_TAG,
                    "model": model,
                    "n_qubits": n,
                    "alpha": None if (isinstance(alpha, float) and np.isnan(alpha)) else float(alpha),
                    "M": int(M),
                    "kernel_seconds": float(kernel_seconds),
                    "exact_used": bool(exact_used),
                    "min_eigenvalue": exact_diag.get("min_eigenvalue"),
                    "max_eigenvalue": exact_diag.get("max_eigenvalue"),
                    "trace": exact_diag.get("trace"),
                    "effective_rank": exact_diag.get("effective_rank"),
                    "near_zero_count_1e-8": exact_diag.get("near_zero_count_1e-8"),
                    "negative_count_1e-8": exact_diag.get("negative_count_1e-8"),
                    "condition_proxy": exact_diag.get("condition_proxy"),
                    "slq_trace_estimate": slq.get("trace_estimate"),
                    "slq_trace2_estimate": slq.get("trace2_estimate"),
                    "slq_effective_rank_estimate": slq.get("effective_rank_estimate"),
                    "slq_min_ritz": slq.get("min_ritz"),
                    "slq_max_ritz": slq.get("max_ritz"),
                    "slq_positive_mass": slq.get("positive_mass"),
                    "slq_near_zero_mass_1e-6": slq.get("near_zero_mass_1e-6"),
                    "slq_near_zero_mass_1e-4": slq.get("near_zero_mass_1e-4"),
                    "slq_seconds": float(slq_seconds),
                    "exact_seconds": float(exact_seconds),
                    "features_source": features_source,
                    "eigs_path": str(eigs_path),
                    "figure_path": str(figure_path) if figure_path is not None else None,
                }
                rows.append(row)

                # Free large arrays.
                del K
                if exact_used:
                    del eigvals

    results_path = spec.save_dir / "kernel_spectrum_results.csv"
    _write_csv(results_path, RESULT_COLUMNS, rows)

    rank_fig_path = _plot_effective_rank_vs_n(figures_dir, rows, logger)
    nzm_fig_path = _plot_near_zero_mass_summary(figures_dir, rows, logger)

    # run_config.json
    run_config = {
        "stage": STAGE_TAG,
        "argv": spec.raw_argv,
        "artifact_root": str(spec.artifact_root),
        "config_path": str(spec.config_path),
        "save_dir": str(spec.save_dir),
        "models": spec.models,
        "n_qubits": spec.n_qubits_list,
        "alphas": spec.alphas,
        "M": int(M),
        "exact_max_m": spec.exact_max_m,
        "slq_probes": spec.slq_probes,
        "slq_steps": spec.slq_steps,
        "scaling_range": list(spec.scaling_range),
        "seed": spec.seed,
        "n_rows": len(rows),
        "results_csv": str(results_path),
        "effective_rank_figure": str(rank_fig_path) if rank_fig_path else None,
        "near_zero_mass_figure": str(nzm_fig_path) if nzm_fig_path else None,
    }
    run_cfg_path = spec.save_dir / "run_config.json"
    run_cfg_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    logger.info("wrote %d results rows -> %s", len(rows), results_path)
    logger.info("run_config -> %s", run_cfg_path)

    return {
        "results_path": str(results_path),
        "run_config_path": str(run_cfg_path),
        "n_rows": len(rows),
    }


def main(argv: list[str] | None = None) -> int:
    spec = parse_args(argv)
    run(spec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
