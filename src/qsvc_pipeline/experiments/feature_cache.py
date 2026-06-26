"""PCA + scaler feature cache shared by stage_tn experiment scripts.

Enforces:
  * PCA fit on training embeddings only.
  * MinMaxScaler fit on the resulting training PCA only.
  * Validation and test splits are transformed by the train-fitted objects only.

Cache layout (per n):
    <out_dir>/X_train.npy
    <out_dir>/X_val.npy
    <out_dir>/X_test.npy
    <out_dir>/pca.joblib
    <out_dir>/scaler.joblib
    <out_dir>/feature_info.json   (provenance)

When cached files are present and have the requested n_components, they are returned
unchanged. Otherwise the script fits fresh and persists.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class FeatureBundle:
    """Loaded or freshly-fit features for one n_components value."""
    n_components: int
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    pca: PCA
    scaler: MinMaxScaler
    source: str  # "cached" or "fit"
    scaling_range: tuple[float, float]
    paths: dict[str, str] = field(default_factory=dict)


def ensure_labels_and_splits(artifact_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the (y_train, y_val, y_test) label vectors from an existing artifact root."""
    artifact_root = Path(artifact_root)
    splits = artifact_root / "splits"
    needed = ["train.csv", "validation.csv", "test.csv"]
    missing = [name for name in needed if not (splits / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing split CSVs under {splits}: {missing}")
    y_train = pd.read_csv(splits / "train.csv")["label"].astype(int).to_numpy()
    y_val = pd.read_csv(splits / "validation.csv")["label"].astype(int).to_numpy()
    y_test = pd.read_csv(splits / "test.csv")["label"].astype(int).to_numpy()
    return y_train, y_val, y_test


def _load_raw_embeddings(artifact_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    artifact_root = Path(artifact_root)
    emb = artifact_root / "embeddings"
    needed = ["train.npy", "validation.npy", "test.npy"]
    missing = [name for name in needed if not (emb / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing raw embedding files under {emb}: {missing}")
    return (
        np.load(emb / "train.npy"),
        np.load(emb / "validation.npy"),
        np.load(emb / "test.npy"),
    )


def save_feature_artifacts(
    out_dir: Path,
    pca: PCA,
    scaler: MinMaxScaler,
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    scaling_range: tuple[float, float],
    source: str,
    random_state: int,
) -> dict[str, str]:
    """Write all five artifacts plus feature_info.json. Returns absolute path map."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "X_train": str(out_dir / "X_train.npy"),
        "X_val": str(out_dir / "X_val.npy"),
        "X_test": str(out_dir / "X_test.npy"),
        "pca": str(out_dir / "pca.joblib"),
        "scaler": str(out_dir / "scaler.joblib"),
        "feature_info": str(out_dir / "feature_info.json"),
    }
    np.save(paths["X_train"], X_train)
    np.save(paths["X_val"], X_val)
    np.save(paths["X_test"], X_test)
    joblib.dump(pca, paths["pca"])
    joblib.dump(scaler, paths["scaler"])
    info = {
        "n_components": int(X_train.shape[1]),
        "n_train": int(X_train.shape[0]),
        "n_val": int(X_val.shape[0]),
        "n_test": int(X_test.shape[0]),
        "scaling_range": list(scaling_range),
        "source": source,
        "random_state": int(random_state),
        "pca_random_state": int(getattr(pca, "random_state", random_state) or random_state),
        "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum())
        if hasattr(pca, "explained_variance_ratio_") and pca.explained_variance_ratio_ is not None
        else None,
    }
    Path(paths["feature_info"]).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return paths


def load_or_build_pca_features(
    artifact_root: Path,
    out_dir: Path,
    n_components: int,
    scaling_range: tuple[float, float],
    random_state: int,
) -> FeatureBundle:
    """Return cached or freshly-fit features for this n_components.

    The cache layout under ``out_dir`` is described in the module docstring. The PCA and
    scaler objects are fit only on the training embeddings; validation and test splits
    are transformed by the trained preprocessing only.
    """
    out_dir = Path(out_dir)
    artifact_root = Path(artifact_root)
    x_train_path = out_dir / "X_train.npy"
    x_val_path = out_dir / "X_val.npy"
    x_test_path = out_dir / "X_test.npy"
    pca_path = out_dir / "pca.joblib"
    scaler_path = out_dir / "scaler.joblib"

    if all(p.exists() for p in (x_train_path, x_val_path, x_test_path, pca_path, scaler_path)):
        X_train = np.load(x_train_path)
        X_val = np.load(x_val_path)
        X_test = np.load(x_test_path)
        if X_train.shape[1] == n_components and X_val.shape[1] == n_components and X_test.shape[1] == n_components:
            pca = joblib.load(pca_path)
            scaler = joblib.load(scaler_path)
            LOGGER.info("feature cache hit: %s (n_components=%d)", out_dir, n_components)
            return FeatureBundle(
                n_components=n_components,
                X_train=X_train,
                X_val=X_val,
                X_test=X_test,
                pca=pca,
                scaler=scaler,
                source="cached",
                scaling_range=tuple(scaling_range),
                paths={
                    "X_train": str(x_train_path),
                    "X_val": str(x_val_path),
                    "X_test": str(x_test_path),
                    "pca": str(pca_path),
                    "scaler": str(scaler_path),
                    "feature_info": str(out_dir / "feature_info.json"),
                },
            )
        LOGGER.info(
            "feature cache stale at %s (have n=%d, want n=%d) — refitting",
            out_dir,
            X_train.shape[1],
            n_components,
        )

    LOGGER.info("fitting PCA(n_components=%d) on train embeddings only", n_components)
    raw_train, raw_val, raw_test = _load_raw_embeddings(artifact_root)
    pca = PCA(n_components=n_components, random_state=random_state)
    train_red = pca.fit_transform(raw_train)
    val_red = pca.transform(raw_val)
    test_red = pca.transform(raw_test)
    scaler = MinMaxScaler(feature_range=tuple(scaling_range))
    scaler.fit(train_red)
    X_train = scaler.transform(train_red).astype(np.float64, copy=False)
    X_val = scaler.transform(val_red).astype(np.float64, copy=False)
    X_test = scaler.transform(test_red).astype(np.float64, copy=False)

    paths = save_feature_artifacts(
        out_dir,
        pca=pca,
        scaler=scaler,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        scaling_range=scaling_range,
        source="fit",
        random_state=random_state,
    )
    return FeatureBundle(
        n_components=n_components,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        pca=pca,
        scaler=scaler,
        source="fit",
        scaling_range=tuple(scaling_range),
        paths=paths,
    )
