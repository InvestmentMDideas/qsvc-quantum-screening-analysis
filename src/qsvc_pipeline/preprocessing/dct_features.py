"""DCT and rotation controls for PCA feature experiments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
from scipy.fft import dct, idct
from sklearn.preprocessing import MinMaxScaler, StandardScaler

PreprocKind = Literal["plain_pca", "dct_after_pca", "lowpass_idct", "random_rotation"]


@dataclass(frozen=True)
class DCTPreprocConfig:
    kind: PreprocKind
    source_dim: int = 24
    out_dim: int = 16
    lowpass_keep: Optional[int] = None
    random_state: int = 17
    scaling_range: Tuple[float, float] = (-np.pi, np.pi)
    standardize_before_phase: bool = False


def _orthogonal_matrix(dim: int, random_state: int) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    A = rng.normal(size=(dim, dim))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return Q * signs


def transform_from_pca_matrix(X_pca: np.ndarray, config: DCTPreprocConfig) -> np.ndarray:
    """Apply a post-PCA control transform before phase scaling.

    X_pca must already be produced by a PCA fitted on the train split only.
    """
    if X_pca.shape[1] < config.source_dim:
        raise ValueError(f"X_pca has {X_pca.shape[1]} columns but source_dim={config.source_dim}")
    if config.out_dim > config.source_dim:
        raise ValueError("out_dim cannot exceed source_dim")

    X = np.asarray(X_pca[:, : config.source_dim], dtype=np.float64)

    if config.kind == "plain_pca":
        return X[:, : config.out_dim]

    if config.kind == "dct_after_pca":
        Z = dct(X, type=2, norm="ortho", axis=1)
        return Z[:, : config.out_dim]

    if config.kind == "lowpass_idct":
        keep = config.lowpass_keep or config.out_dim
        if keep > config.source_dim:
            raise ValueError("lowpass_keep cannot exceed source_dim")
        Z = dct(X, type=2, norm="ortho", axis=1)
        Z[:, keep:] = 0.0
        X_smooth = idct(Z, type=2, norm="ortho", axis=1)
        return X_smooth[:, : config.out_dim]

    if config.kind == "random_rotation":
        Q = _orthogonal_matrix(config.source_dim, config.random_state)
        return (X @ Q)[:, : config.out_dim]

    raise ValueError(f"Unknown preproc kind: {config.kind}")


def fit_scale_train_only(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray, config: DCTPreprocConfig):
    """Optional standardization and phase MinMax scaling fitted on train only."""
    Xt, Xv, Xs = map(lambda z: np.asarray(z, dtype=np.float64), (X_train, X_val, X_test))
    standardizer = None
    if config.standardize_before_phase:
        standardizer = StandardScaler().fit(Xt)
        Xt = standardizer.transform(Xt)
        Xv = standardizer.transform(Xv)
        Xs = standardizer.transform(Xs)

    scaler = MinMaxScaler(feature_range=config.scaling_range).fit(Xt)
    return scaler.transform(Xt), scaler.transform(Xv), scaler.transform(Xs), {"standardizer": standardizer, "phase_scaler": scaler}
