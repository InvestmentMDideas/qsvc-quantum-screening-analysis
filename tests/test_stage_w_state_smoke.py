"""Smoke test for scripts/stage_w_state_controls.py.

Builds a tiny synthetic artifact root (raw embeddings + splits) and runs the script
through main() with a minimal grid.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import stage_w_state_controls  # noqa: E402


def _build_synthetic_artifact_root(root: Path, n_train, n_val, n_test, dim):
    rng = np.random.default_rng(31415)
    root.mkdir(parents=True, exist_ok=True)
    (root / "embeddings").mkdir(exist_ok=True)
    (root / "splits").mkdir(exist_ok=True)
    for name, n_rows in (("train", n_train), ("validation", n_val), ("test", n_test)):
        labels = np.concatenate([np.ones(n_rows // 2, dtype=int), np.zeros(n_rows - n_rows // 2, dtype=int)])
        offsets = np.where(labels == 1, 1.2, -1.2)[:, None]
        emb = rng.standard_normal(size=(n_rows, dim)).astype(np.float32) + offsets
        np.save(root / "embeddings" / f"{name}.npy", emb)
        df = pd.DataFrame({"id": [f"{name[:1].upper()}{i:04d}" for i in range(n_rows)], "label": labels})
        df.to_csv(root / "splits" / f"{name}.csv", index=False)
    return root


def _write_tiny_config(path: Path):
    cfg = {
        "project": {"name": "smoke_w", "seed": 7, "artifact_dir": "artifacts/smoke_w"},
        "compression": {"scaler_range": [-float(np.pi), float(np.pi)]},
    }
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_stage_w_state_controls_smoke(tmp_path):
    artifact_root = _build_synthetic_artifact_root(
        tmp_path / "art", n_train=24, n_val=12, n_test=12, dim=32
    )
    cfg_path = _write_tiny_config(tmp_path / "config.yaml")
    out_dir = tmp_path / "out"

    argv = [
        "--artifact-root", str(artifact_root),
        "--config", str(cfg_path),
        "--out", str(out_dir),
        "--n-list", "4",
        "--kernel-types", "phase", "css_probability",
        "--feature-transforms", "raw_pca", "dct_pca",
        "--betas", "0.5",
        "--gammas", "0.30",
        "--lambda-bounds", "inf",
        "--C-list", "1.0",
        "--threshold-targets", "0.99",
        "--skip-synthetic",
    ]
    rc = stage_w_state_controls.main(argv)
    assert rc == 0

    results_csv = out_dir / "results.csv"
    css_csv = out_dir / "css_diagnostics.csv"
    ker_csv = out_dir / "kernel_diagnostics.csv"
    ranked_csv = out_dir / "validation_ranked_results.csv"
    configs_json = out_dir / "configs_expanded.json"
    for p in (results_csv, css_csv, ker_csv, ranked_csv, configs_json):
        assert p.exists(), f"missing output: {p}"

    df = pd.read_csv(results_csv)
    # 1 n * 2 kernels * 2 transforms * 1 beta * 1 gamma * 1 lambda * 1 C * 1 cw * 1 target = 4
    assert len(df) == 4
    expected_cols = {
        "stage", "n_components", "kernel_type", "feature_transform", "beta", "gamma",
        "lambda_bound", "C", "threshold_target", "threshold",
        "val_recall", "val_specificity", "val_precision", "val_auc", "val_auprc",
        "test_recall", "test_specificity", "test_precision", "test_auc", "test_auprc",
        "support_vector_fraction",
        "sector_entropy_mean", "max_sector_probability_mean", "sector_centroid_distance",
        "kernel_alignment", "delta_K", "same_class_mean", "opposite_class_mean",
        "train_size", "val_size", "test_size", "runtime_seconds",
    }
    missing = expected_cols - set(df.columns)
    assert not missing, f"results.csv missing columns: {sorted(missing)}"
    assert df["stage"].unique().tolist() == ["w_state_controls"]
    assert set(df["kernel_type"].unique()) == {"phase", "css_probability"}

    sort_keys = [k for k, _ in stage_w_state_controls.VALIDATION_SORT_KEYS]
    assert all(not k.startswith("test_") for k in sort_keys)
    assert "val_specificity" in sort_keys


def test_stage_w_state_includes_synthetic_validation(tmp_path):
    artifact_root = _build_synthetic_artifact_root(
        tmp_path / "art", n_train=24, n_val=12, n_test=12, dim=32
    )
    cfg_path = _write_tiny_config(tmp_path / "config.yaml")
    out_dir = tmp_path / "out"

    argv = [
        "--artifact-root", str(artifact_root),
        "--config", str(cfg_path),
        "--out", str(out_dir),
        "--n-list", "4",
        "--kernel-types", "phase",
        "--feature-transforms", "raw_pca",
        "--betas", "0.5",
        "--gammas", "0.30",
        "--lambda-bounds", "inf",
        "--C-list", "1.0",
        "--threshold-targets", "0.99",
    ]
    rc = stage_w_state_controls.main(argv)
    assert rc == 0

    snap_path = out_dir / "synthetic_css_validation.json"
    assert snap_path.exists()
    import json
    payload = json.loads(snap_path.read_text(encoding="utf-8"))
    assert "snapshot" in payload
    assert len(payload["snapshot"]) >= 1
    for row in payload["snapshot"]:
        assert row["n"] == 16
        assert "dominant_accuracy" in row
