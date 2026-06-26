"""Smoke test for scripts/stage_projected_kernel.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import stage_projected_kernel  # noqa: E402


def _build_synthetic_artifact_root(root: Path, n_train, n_val, n_test, dim):
    rng = np.random.default_rng(2718)
    root.mkdir(parents=True, exist_ok=True)
    (root / "embeddings").mkdir(exist_ok=True)
    (root / "splits").mkdir(exist_ok=True)
    for name, n_rows in (("train", n_train), ("validation", n_val), ("test", n_test)):
        labels = np.concatenate([np.ones(n_rows // 2, dtype=int), np.zeros(n_rows - n_rows // 2, dtype=int)])
        offsets = np.where(labels == 1, 1.4, -1.4)[:, None]
        emb = rng.standard_normal(size=(n_rows, dim)).astype(np.float32) + offsets
        np.save(root / "embeddings" / f"{name}.npy", emb)
        df = pd.DataFrame({"id": [f"{name[:1].upper()}{i:04d}" for i in range(n_rows)], "label": labels})
        df.to_csv(root / "splits" / f"{name}.csv", index=False)
    return root


def _build_feature_source(artifact_root: Path, root: Path, n_components: int) -> Path:
    feature_dir = root / "features" / f"n_{n_components}"
    feature_dir.mkdir(parents=True, exist_ok=True)
    for split, out_name in [("train", "X_train"), ("validation", "X_val"), ("test", "X_test")]:
        emb = np.load(artifact_root / "embeddings" / f"{split}.npy")
        np.save(feature_dir / f"{out_name}.npy", emb[:, :n_components].astype(np.float64))
    return root


def test_stage_projected_kernel_smoke(tmp_path):
    artifact_root = _build_synthetic_artifact_root(
        tmp_path / "art", n_train=24, n_val=12, n_test=12, dim=24
    )
    features_source = _build_feature_source(artifact_root, tmp_path / "features_source", n_components=4)
    out_dir = tmp_path / "out"

    argv = [
        "--artifact-root", str(artifact_root),
        "--features-source", str(features_source),
        "--out", str(out_dir),
        "--n-list", "4",
        "--alphas", "0.30",
        "--gammas", "1.0",
        "--C-list", "1.0",
        "--threshold-targets", "0.99",
        "--block-size", "8",
    ]
    rc = stage_projected_kernel.main(argv)
    assert rc == 0

    for fname in ("results.csv", "kernel_diagnostics.csv", "alignment_vs_n.csv", "alignment_vs_n.png",
                  "validation_ranked_results.csv", "best_by_validation_target.csv",
                  "configs_expanded.json"):
        assert (out_dir / fname).exists(), f"missing: {fname}"

    df = pd.read_csv(out_dir / "results.csv")
    assert len(df) == 1
    assert df.loc[0, "stage"] == "projected_kernel"
    assert int(df.loc[0, "n_qubits"]) == 4
    # Verify validation sort key set has no test_* columns
    sort_keys = [k for k, _ in stage_projected_kernel.VALIDATION_SORT_KEYS]
    assert all(not k.startswith("test_") for k in sort_keys)
    assert "val_specificity" in sort_keys
