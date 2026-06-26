"""Smoke tests for scripts/stage_tn_highn.py and scripts/stage_tn_bounded.py.

The tests build a tiny synthetic artifact root and tiny YAML config, then call each
script's `main()` directly with `--sample-train`, `--sample-val`, `--sample-test` caps.

What we verify:
  * Both scripts complete on a 24-sample synthetic dataset at n=4 in seconds.
  * results.csv and kernel_diagnostics.csv exist with the expected columns.
  * validation_ranked_results.csv is ordered by the documented validation-only criteria
    (no test_* column appears in the sort keys).
  * Test metrics are present as columns but their values are NOT consulted when
    constructing the ranking (verified by sort stability check).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

# Make scripts/ importable for direct main() calls.
REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import stage_tn_bounded  # noqa: E402
import stage_tn_highn  # noqa: E402


def _build_synthetic_artifact_root(root: Path, *, n_train: int, n_val: int, n_test: int, dim: int) -> Path:
    """Write embeddings/ + splits/ in the shape the scripts expect.

    Labels are roughly stratified so threshold-tuning has feasible solutions.
    """
    rng = np.random.default_rng(2026)
    root.mkdir(parents=True, exist_ok=True)
    emb_dir = root / "embeddings"
    splits_dir = root / "splits"
    emb_dir.mkdir(exist_ok=True)
    splits_dir.mkdir(exist_ok=True)

    def _split(n_rows: int, name: str) -> None:
        # Two-component mixture in embedding space so PCA + simple kernels can separate.
        labels = np.concatenate([np.ones(n_rows // 2, dtype=int), np.zeros(n_rows - n_rows // 2, dtype=int)])
        offsets = np.where(labels == 1, 1.5, -1.5)[:, None]
        emb = rng.standard_normal(size=(n_rows, dim)).astype(np.float32) + offsets
        np.save(emb_dir / f"{name}.npy", emb)
        df = pd.DataFrame({"id": [f"{name[:1].upper()}{i:04d}" for i in range(n_rows)], "label": labels})
        df.to_csv(splits_dir / f"{name}.csv", index=False)

    _split(n_train, "train")
    _split(n_val, "validation")
    _split(n_test, "test")
    return root


def _write_tiny_config(path: Path, *, scaling_range=(-np.pi, np.pi), seed: int = 42) -> Path:
    cfg = {
        "project": {"name": "smoke", "seed": seed, "artifact_dir": "artifacts/smoke"},
        "compression": {"scaler_range": list(scaling_range)},
    }
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


# ---------------------------------------------------------------- highn smoke

def test_stage_tn_highn_smoke(tmp_path):
    art_root = _build_synthetic_artifact_root(
        tmp_path / "artifact_root", n_train=24, n_val=12, n_test=12, dim=32
    )
    cfg_path = _write_tiny_config(tmp_path / "config.yaml")
    out_dir = tmp_path / "stage_out"

    argv = [
        "--artifact-root", str(art_root),
        "--config", str(cfg_path),
        "--out", str(out_dir),
        "--n-list", "4",
        "--alphas", "0.3",
        "--C-list", "1.0",
        "--threshold-targets", "0.99",
        "--block-size", "8",
        "--dtype", "complex128",
        "--mode", "centered",
        "--sample-train", "24",
        "--sample-val", "12",
        "--sample-test", "12",
    ]
    rc = stage_tn_highn.main(argv)
    assert rc == 0

    results_csv = out_dir / "results.csv"
    diagnostics_csv = out_dir / "kernel_diagnostics.csv"
    ranked_csv = out_dir / "validation_ranked_results.csv"
    best_csv = out_dir / "best_by_validation_target.csv"
    configs_json = out_dir / "configs_expanded.json"

    assert results_csv.exists()
    assert diagnostics_csv.exists()
    assert ranked_csv.exists()
    assert best_csv.exists()
    assert configs_json.exists()

    df = pd.read_csv(results_csv)
    expected_cols = {
        "stage", "n_components", "n_qubits", "alpha", "C", "interaction", "lambda_bound", "reps",
        "topology", "scaling_range", "threshold_target", "threshold",
        "val_recall", "val_specificity", "val_precision", "val_auc", "val_auprc",
        "test_recall", "test_specificity", "test_precision", "test_auc", "test_auprc",
        "test_false_negatives", "test_false_positives", "support_vector_fraction",
        "kernel_offdiag_mean", "kernel_offdiag_std", "kernel_alignment",
        "delta_K", "same_class_mean", "opposite_class_mean", "effective_rank",
        "min_eigenvalue_estimate", "train_size", "val_size", "test_size",
        "runtime_seconds", "artifact_paths",
    }
    missing = expected_cols - set(df.columns)
    assert not missing, f"results.csv missing columns: {sorted(missing)}"
    assert len(df) == 1  # 1 n * 1 alpha * 1 C * 1 cw (none) * 1 target
    assert str(df.loc[0, "stage"]) == "tn_highn_centered"
    assert int(df.loc[0, "n_qubits"]) == 4

    # Validation ranking must use validation columns only (test_* never appears in keys).
    sort_keys = [k for k, _ in stage_tn_highn.VALIDATION_SORT_KEYS]
    assert all(not key.startswith("test_") for key in sort_keys)
    assert "val_specificity" in sort_keys

    # Diagnostics row should exist with kernel summary fields
    diag = pd.read_csv(diagnostics_csv)
    assert len(diag) == 1
    for col in ("kernel_target_alignment", "class_separation", "off_diag_mean"):
        assert col in diag.columns


def test_stage_tn_highn_multi_alpha_ranking_uses_validation_only(tmp_path):
    """Two-alpha sweep: confirm ranking order matches sorting by val criteria, not test."""
    art_root = _build_synthetic_artifact_root(
        tmp_path / "art", n_train=24, n_val=12, n_test=12, dim=24
    )
    cfg_path = _write_tiny_config(tmp_path / "config.yaml")
    out_dir = tmp_path / "out"
    argv = [
        "--artifact-root", str(art_root),
        "--config", str(cfg_path),
        "--out", str(out_dir),
        "--n-list", "4",
        "--alphas", "0.25", "0.40",
        "--C-list", "1.0",
        "--threshold-targets", "0.99",
        "--block-size", "8",
    ]
    rc = stage_tn_highn.main(argv)
    assert rc == 0

    ranked = pd.read_csv(out_dir / "validation_ranked_results.csv")
    # All rows share threshold_target=0.99 so ordering is by val_specificity desc, val_recall desc, etc.
    assert len(ranked) == 2
    # Manually verify the sort: val_specificity descending must hold within each threshold_target group.
    target_groups = ranked.groupby("threshold_target", sort=False)
    for _, group in target_groups:
        spec_vals = group["val_specificity"].to_list()
        assert spec_vals == sorted(spec_vals, reverse=True), \
            f"ranking violates val_specificity descending: {spec_vals}"


# ---------------------------------------------------------------- bounded smoke

def test_stage_tn_bounded_smoke(tmp_path):
    art_root = _build_synthetic_artifact_root(
        tmp_path / "artifact_root", n_train=24, n_val=12, n_test=12, dim=32
    )
    cfg_path = _write_tiny_config(tmp_path / "config.yaml")
    out_dir = tmp_path / "stage_out"

    argv = [
        "--artifact-root", str(art_root),
        "--config", str(cfg_path),
        "--out", str(out_dir),
        "--n", "4",
        "--alphas", "0.3",
        "--lambda-bounds", str(float(np.pi)),
        "--C-list", "1.0",
        "--threshold-targets", "0.99",
        "--block-size", "8",
        "--dtype", "complex128",
        "--sample-train", "24",
        "--sample-val", "12",
        "--sample-test", "12",
    ]
    rc = stage_tn_bounded.main(argv)
    assert rc == 0

    results_csv = out_dir / "results.csv"
    diag_csv = out_dir / "kernel_diagnostics.csv"
    comparison_csv = out_dir / "comparison_to_centered_baseline.csv"
    configs_json = out_dir / "configs_expanded.json"
    assert results_csv.exists()
    assert diag_csv.exists()
    assert comparison_csv.exists()
    assert configs_json.exists()

    df = pd.read_csv(results_csv)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["interaction"] == "bounded_centered_product"
    assert row["single_phase_source"] == "x"
    assert row["pair_phase_source"] == "q"
    assert abs(float(row["lambda_bound"]) - float(np.pi)) < 1e-12
    # No test_* column drives comparison decision logic
    comp = pd.read_csv(comparison_csv)
    assert "decision" in comp.columns
    # Smoke single-row run has no baseline (lambda != inf), so decision should be blank (NaN after CSV round-trip).
    decision = comp.loc[0, "decision"]
    assert pd.isna(decision) or decision == "", f"unexpected decision value: {decision!r}"


def test_stage_tn_bounded_marks_baseline_when_lambda_inf(tmp_path):
    art_root = _build_synthetic_artifact_root(
        tmp_path / "artifact_root", n_train=24, n_val=12, n_test=12, dim=32
    )
    cfg_path = _write_tiny_config(tmp_path / "config.yaml")
    out_dir = tmp_path / "stage_out"

    argv = [
        "--artifact-root", str(art_root),
        "--config", str(cfg_path),
        "--out", str(out_dir),
        # n=16 to match baseline alpha=0.30, lambda=inf, C=1.0
        "--n", "16",
        "--alphas", "0.30",
        "--lambda-bounds", "inf", str(float(np.pi)),
        "--C-list", "1.0",
        "--threshold-targets", "0.990", "0.995",
        "--block-size", "8",
    ]
    rc = stage_tn_bounded.main(argv)
    assert rc == 0

    comp = pd.read_csv(out_dir / "comparison_to_centered_baseline.csv")
    # We should see 'baseline' decision for lambda=inf rows
    baseline_rows = comp[comp["lambda_bound"].apply(lambda v: np.isinf(float(v)))]
    assert (baseline_rows["decision"] == "baseline").any()
    # And keep/drop for the finite-lambda row at threshold_target=0.995
    finite_995 = comp[
        (~comp["lambda_bound"].apply(lambda v: np.isinf(float(v))))
        & (comp["threshold_target"] == 0.995)
    ]
    assert not finite_995.empty
    assert (finite_995["decision"].isin(["keep", "drop"])).all()


def test_stage_tn_bounded_bound_single_phase_flag(tmp_path):
    art_root = _build_synthetic_artifact_root(
        tmp_path / "artifact_root", n_train=24, n_val=12, n_test=12, dim=32
    )
    cfg_path = _write_tiny_config(tmp_path / "config.yaml")
    out_dir = tmp_path / "stage_out"

    argv = [
        "--artifact-root", str(art_root),
        "--config", str(cfg_path),
        "--out", str(out_dir),
        "--n", "4",
        "--alphas", "0.30",
        "--lambda-bounds", str(float(np.pi)),
        "--C-list", "1.0",
        "--threshold-targets", "0.99",
        "--block-size", "8",
        "--bound-single-phase",
    ]
    rc = stage_tn_bounded.main(argv)
    assert rc == 0
    df = pd.read_csv(out_dir / "results.csv")
    assert df.loc[0, "single_phase_source"] == "q"
    assert df.loc[0, "pair_phase_source"] == "q"
