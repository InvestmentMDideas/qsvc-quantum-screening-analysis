"""Operating frontier + paired bootstrap on cached model scores.

Reframes the comparison around the new primary sensitivity target (0.95) while
retaining 0.97 and 0.99 as stress tests. No new kernel computation: all scores are
loaded from existing artifact directories or refit classical models on cached
features.

Model spec strings the loader recognises (case-insensitive):

  classical_logreg                  -> LR on 16d PCA scaled (titan_run_6000)
  classical_linear_svm              -> LinearSVC on 16d PCA
  classical_rbf                     -> SVC(rbf) on 16d PCA
  classical_linear768               -> LR on raw 768d transformer embeddings
  quantum_default                   -> titan_run_6000 cached QSVC scores
  quantum_tn_n{N}_alpha{A}_C{C}     -> stage_tn_highn(_n32) cached scores at (n, alpha, C, cw=none)
  quantum_projected_n{N}_alpha{A}_gamma{G}_C{C}  -> stage_projected_kernel scores
  quantum_hybrid_lambda{L}_C{C}_gamma{G}         -> stage_hybrid_kernel scores

Selection rule: thresholds are tuned on validation only. Test metrics are reported
as held-out audit only.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from qsvc_pipeline.analysis.threshold_frontier import (
    add_score_level_metrics,
    confusion_at_threshold,
    frontier_table,
    paired_bootstrap_metrics,
    prevalence_adjusted,
    select_exploratory_optima,
    select_threshold_for_sensitivity,
)


@dataclass
class ModelScores:
    name: str
    y_val: np.ndarray
    val_scores: np.ndarray
    y_test: np.ndarray
    test_scores: np.ndarray
    provenance: dict


def _load_labels(artifact_root: Path) -> tuple[np.ndarray, np.ndarray]:
    splits = artifact_root / "splits"
    y_val = pd.read_csv(splits / "validation.csv")["label"].astype(int).to_numpy()
    y_test = pd.read_csv(splits / "test.csv")["label"].astype(int).to_numpy()
    return y_val, y_test


def _load_classical_features(artifact_root: Path, raw: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if raw:
        emb = artifact_root / "embeddings"
        return (
            np.load(emb / "train.npy"),
            np.load(emb / "validation.npy"),
            np.load(emb / "test.npy"),
        )
    feat = artifact_root / "features"
    return (
        np.load(feat / "train_reduced_scaled.npy"),
        np.load(feat / "validation_reduced_scaled.npy"),
        np.load(feat / "test_reduced_scaled.npy"),
    )


def _fit_and_score_classical(name: str, artifact_root: Path, raw_768: bool = False) -> ModelScores:
    X_train, X_val, X_test = _load_classical_features(artifact_root, raw=raw_768)
    splits = artifact_root / "splits"
    y_train = pd.read_csv(splits / "train.csv")["label"].astype(int).to_numpy()
    y_val = pd.read_csv(splits / "validation.csv")["label"].astype(int).to_numpy()
    y_test = pd.read_csv(splits / "test.csv")["label"].astype(int).to_numpy()

    if name == "classical_logreg":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
    elif name == "classical_linear_svm":
        model = make_pipeline(StandardScaler(), LinearSVC(class_weight="balanced", max_iter=10000))
    elif name == "classical_rbf":
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    elif name == "classical_linear768":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
    else:
        raise ValueError(f"unknown classical model: {name}")

    model.fit(X_train, y_train)
    if hasattr(model, "decision_function"):
        try:
            val_scores = np.asarray(model.decision_function(X_val), dtype=float)
            test_scores = np.asarray(model.decision_function(X_test), dtype=float)
        except Exception:
            val_scores = np.asarray(model.predict_proba(X_val)[:, 1], dtype=float)
            test_scores = np.asarray(model.predict_proba(X_test)[:, 1], dtype=float)
    else:
        val_scores = np.asarray(model.predict_proba(X_val)[:, 1], dtype=float)
        test_scores = np.asarray(model.predict_proba(X_test)[:, 1], dtype=float)

    return ModelScores(
        name=name,
        y_val=y_val,
        val_scores=val_scores,
        y_test=y_test,
        test_scores=test_scores,
        provenance={
            "source": "refit_from_cached_features",
            "feature_basis": "raw_768d" if raw_768 else "16d_pca_scaled",
            "artifact_root": str(artifact_root),
        },
    )


def _load_quantum_default(artifact_root: Path) -> ModelScores:
    y_val, y_test = _load_labels(artifact_root)
    val_scores = np.load(artifact_root / "scores" / "validation_scores.npy")
    test_scores = np.load(artifact_root / "scores" / "test_scores.npy")
    return ModelScores(
        name="quantum_default",
        y_val=y_val,
        val_scores=val_scores,
        y_test=y_test,
        test_scores=test_scores,
        provenance={
            "source": "cached_titan_run_scores",
            "artifact_root": str(artifact_root),
        },
    )


def _load_tn_scores(name: str, n: int, alpha: float, C: float, artifact_root: Path) -> ModelScores:
    y_val, y_test = _load_labels(artifact_root)
    # Candidate dirs to search (n=28/32 are in _n32).
    candidate_dirs = [
        Path("artifacts/stage_tn_highn/scores"),
        Path("artifacts/stage_tn_highn_n32/scores"),
    ]
    # File naming: tn_highn_centered_n{N}_alpha{A:.2f}_C{C:g}_none_{split}_scores.npy
    alpha_tag = f"{alpha:.2f}"
    c_tag = f"{C:g}"
    fname_val = f"tn_highn_centered_n{n}_alpha{alpha_tag}_C{c_tag}_none_val_scores.npy"
    fname_test = f"tn_highn_centered_n{n}_alpha{alpha_tag}_C{c_tag}_none_test_scores.npy"
    for d in candidate_dirs:
        if (d / fname_val).exists() and (d / fname_test).exists():
            return ModelScores(
                name=name,
                y_val=y_val,
                val_scores=np.load(d / fname_val),
                y_test=y_test,
                test_scores=np.load(d / fname_test),
                provenance={"source": "stage_tn_highn", "dir": str(d), "n": n, "alpha": alpha, "C": C},
            )
    raise FileNotFoundError(f"could not find cached quantum scores for n={n}, alpha={alpha}, C={C} in {candidate_dirs}")


def _load_projected_scores(name: str, n: int, alpha: float, gamma: float, C: float) -> ModelScores:
    y_val, y_test = _load_labels(Path("artifacts/titan_run_6000"))
    d = Path("artifacts/stage_projected_kernel/scores")
    fname_val = f"n{n}_alpha{alpha:.2f}_gamma{gamma:g}_C{C:g}_none_val.npy"
    fname_test = f"n{n}_alpha{alpha:.2f}_gamma{gamma:g}_C{C:g}_none_test.npy"
    if not (d / fname_val).exists():
        raise FileNotFoundError(f"projected score not found: {d / fname_val}")
    return ModelScores(
        name=name,
        y_val=y_val,
        val_scores=np.load(d / fname_val),
        y_test=y_test,
        test_scores=np.load(d / fname_test),
        provenance={"source": "stage_projected_kernel", "n": n, "alpha": alpha, "gamma": gamma, "C": C},
    )


# Regex parsers for compound model spec strings
_TN_REGEX = re.compile(r"^quantum_tn_n(\d+)_alpha([0-9.]+)_C([0-9.]+)$", re.IGNORECASE)
_PROJ_REGEX = re.compile(
    r"^quantum_projected_n(\d+)_alpha([0-9.]+)_gamma([0-9.]+)_C([0-9.]+)$",
    re.IGNORECASE,
)


def load_model_scores(model_spec: str, artifact_root: Path) -> ModelScores:
    spec = model_spec.strip()
    lower = spec.lower()
    if lower == "quantum_default":
        return _load_quantum_default(artifact_root)
    if lower == "classical_logreg":
        return _fit_and_score_classical("classical_logreg", artifact_root, raw_768=False)
    if lower == "classical_linear_svm":
        return _fit_and_score_classical("classical_linear_svm", artifact_root, raw_768=False)
    if lower == "classical_rbf":
        return _fit_and_score_classical("classical_rbf", artifact_root, raw_768=False)
    if lower == "classical_linear768":
        return _fit_and_score_classical("classical_linear768", artifact_root, raw_768=True)

    m = _TN_REGEX.match(spec)
    if m:
        return _load_tn_scores(spec, int(m.group(1)), float(m.group(2)), float(m.group(3)), artifact_root)

    m = _PROJ_REGEX.match(spec)
    if m:
        return _load_projected_scores(spec, int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)))

    raise ValueError(f"unknown model spec: {spec!r}")


def _setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    logger = logging.getLogger("exp_threshold_frontier")
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fh = logging.FileHandler(log_dir / "exp_threshold_frontier.log", mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(sh)
    return logger


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True,
                        help="e.g. artifacts/titan_run_6000")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--target-sens", nargs="+", type=float,
                        default=[0.90, 0.92, 0.95, 0.97, 0.99])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--metric", nargs="+",
                        default=["spec_at_sens", "auc", "ap"])
    parser.add_argument("--prevalence-grid", nargs="+", type=float,
                        default=[0.01, 0.03, 0.05, 0.10, 0.20])
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--reference-model", type=str, default=None,
                        help="Optional model spec to use as the bootstrap baseline (pairs all others against this)")
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger = _setup_logging(args.save_dir)
    logger.info("Starting exp_threshold_frontier | models=%s targets=%s", args.models, args.target_sens)

    artifact_root = args.artifact_root.resolve()
    scores_cache: dict[str, ModelScores] = {}
    for model_spec in args.models:
        logger.info("loading scores for %s", model_spec)
        scores_cache[model_spec] = load_model_scores(model_spec, artifact_root)

    out_dir = args.save_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    target_rows: list[dict[str, Any]] = []
    opt_rows: list[dict[str, Any]] = []
    prevalence_rows: list[dict[str, Any]] = []
    selected_for_bootstrap: dict[tuple[str, float], dict] = {}

    for model_spec, ms in scores_cache.items():
        logger.info("=== %s ===", model_spec)
        vf = frontier_table(ms.y_val, ms.val_scores)
        for target in args.target_sens:
            sel = select_threshold_for_sensitivity(vf, target)
            if sel is None:
                logger.info("  no val threshold meets target %.3f", target)
                continue
            tm = confusion_at_threshold(ms.y_test, ms.test_scores, sel["threshold"])
            val_row = add_score_level_metrics(sel, ms.y_val, ms.val_scores)
            test_row = add_score_level_metrics(tm, ms.y_test, ms.test_scores)
            row = {
                "model": model_spec,
                "target_sensitivity": target,
                **{f"val_{k}": v for k, v in val_row.items()},
                **{f"test_{k}": v for k, v in test_row.items()},
            }
            target_rows.append(row)
            selected_for_bootstrap[(model_spec, target)] = {
                "threshold": sel["threshold"],
            }
            for pi in args.prevalence_grid:
                prev = prevalence_adjusted(tm["sensitivity"], tm["specificity"], pi)
                prevalence_rows.append({
                    "model": model_spec,
                    "target_sensitivity": target,
                    **prev,
                })

        for name, sel in select_exploratory_optima(vf).items():
            tm = confusion_at_threshold(ms.y_test, ms.test_scores, sel["threshold"])
            opt_rows.append({
                "model": model_spec,
                "selection": name,
                **{f"val_{k}": v for k, v in add_score_level_metrics(sel, ms.y_val, ms.val_scores).items()},
                **{f"test_{k}": v for k, v in add_score_level_metrics(tm, ms.y_test, ms.test_scores).items()},
            })

    pd.DataFrame(target_rows).to_csv(out_dir / "sensitivity_target_results.csv", index=False)
    pd.DataFrame(opt_rows).to_csv(out_dir / "exploratory_optima_results.csv", index=False)
    pd.DataFrame(prevalence_rows).to_csv(out_dir / "prevalence_adjusted_results.csv", index=False)

    # Paired bootstrap. If --reference-model not set, pair the first model against all others.
    pairs: list[tuple[str, str]] = []
    if args.reference_model:
        if args.reference_model not in scores_cache:
            scores_cache[args.reference_model] = load_model_scores(args.reference_model, artifact_root)
        ref = args.reference_model
        pairs = [(ref, m) for m in args.models if m != ref]
    else:
        if len(args.models) >= 2:
            ref = args.models[0]
            pairs = [(ref, m) for m in args.models[1:]]

    bootstrap_results: dict[str, dict] = {}
    if pairs and args.bootstrap > 0:
        logger.info("Paired bootstrap: %d pairs × %d resamples", len(pairs), args.bootstrap)
        for ref, other in pairs:
            for target in args.target_sens:
                k_ref = (ref, target)
                k_other = (other, target)
                if k_ref not in selected_for_bootstrap or k_other not in selected_for_bootstrap:
                    continue
                t_ref = selected_for_bootstrap[k_ref]["threshold"]
                t_other = selected_for_bootstrap[k_other]["threshold"]
                ms_ref = scores_cache[ref]
                ms_other = scores_cache[other]
                pb = paired_bootstrap_metrics(
                    ms_ref.y_test,
                    ms_ref.test_scores, t_ref,
                    ms_other.test_scores, t_other,
                    n_boot=args.bootstrap, random_state=args.bootstrap_seed,
                )
                bootstrap_results[f"{ref}__vs__{other}__target{target:.3f}"] = pb
                logger.info(
                    "  pair %s vs %s target=%.3f | dspec mean=%.4f CI[%.4f,%.4f] p(ref>other)=%.3f",
                    ref, other, target,
                    pb["delta_specificity"]["mean"],
                    pb["delta_specificity"]["ci95_low"],
                    pb["delta_specificity"]["ci95_high"],
                    pb["delta_specificity"]["prob_gt_0"],
                )
    (out_dir / "paired_bootstrap_results.json").write_text(json.dumps(bootstrap_results, indent=2), encoding="utf-8")

    # Run config + summary
    summary = {
        "models": args.models,
        "target_sens": args.target_sens,
        "bootstrap": args.bootstrap,
        "reference_model": args.reference_model,
        "n_target_rows": len(target_rows),
        "n_opt_rows": len(opt_rows),
        "n_prev_rows": len(prevalence_rows),
        "n_bootstrap_pairs": len(bootstrap_results),
    }
    (out_dir / "run_config.json").write_text(json.dumps({"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "summary": summary}, indent=2), encoding="utf-8")
    logger.info("wrote outputs to %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
