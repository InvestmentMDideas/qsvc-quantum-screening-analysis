"""W-state / cyclic-shift inspired controls for ordered PCA features.

These are classical controls inspired by W-state DFT measurements. They test
whether local cyclic/DFT structure in overlapping triples of ordered PCA
coordinates carries label signal.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

TripletMode = Literal["overlap", "nonoverlap", "ring"]


@dataclass(frozen=True)
class WTripletConfig:
    source_dim: int = 24
    mode: TripletMode = "overlap"
    include_raw_triplet_stats: bool = True
    normalize_rows: bool = True


def _triplet_indices(n: int, mode: TripletMode):
    if mode == "overlap":
        return [(i, i + 1, i + 2) for i in range(n - 2)]
    if mode == "nonoverlap":
        return [(i, i + 1, i + 2) for i in range(0, n - 2, 3)]
    if mode == "ring":
        return [(i, (i + 1) % n, (i + 2) % n) for i in range(n)]
    raise ValueError(f"Unknown triplet mode: {mode}")


def triplet_dft_power_features(X: np.ndarray, config: WTripletConfig = WTripletConfig()) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.shape[1] < config.source_dim:
        raise ValueError(f"X has {X.shape[1]} columns but source_dim={config.source_dim}")
    X = X[:, : config.source_dim]
    idxs = _triplet_indices(config.source_dim, config.mode)
    feats = []
    for row in X:
        out = []
        for idx in idxs:
            u = row[list(idx)].astype(np.complex128)
            y = np.fft.fft(u) / np.sqrt(3.0)
            p = (np.abs(y) ** 2).real
            out.extend(p.tolist())
            if config.include_raw_triplet_stats:
                out.extend([float(u.real.mean()), float(u.real.std()), float(u.real.max() - u.real.min())])
        feats.append(out)
    F = np.asarray(feats, dtype=np.float64)
    if config.normalize_rows:
        norm = np.linalg.norm(F, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        F = F / norm
    return F


def w_phase_kernel_features(X: np.ndarray, beta: float = 0.0, gamma: float = 0.30, source_dim: int = 24) -> np.ndarray:
    """Complex W-subspace features ψ_i(x)=exp(iθ_i)/sqrt(n) on a ring."""
    X = np.asarray(X, dtype=np.float64)[:, :source_dim]
    X_next = np.roll(X, shift=-1, axis=1)
    theta = beta * X + gamma * X * X_next
    return np.exp(1j * theta) / np.sqrt(source_dim)


def w_phase_kernel(X_left: np.ndarray, X_right: np.ndarray, beta: float = 0.0, gamma: float = 0.30, source_dim: int = 24) -> np.ndarray:
    Phi_l = w_phase_kernel_features(X_left, beta=beta, gamma=gamma, source_dim=source_dim)
    Phi_r = w_phase_kernel_features(X_right, beta=beta, gamma=gamma, source_dim=source_dim)
    G = Phi_l @ Phi_r.conj().T
    return np.abs(G) ** 2


def css_sector_probabilities(X: np.ndarray, beta: float = 0.0, gamma: float = 0.30, source_dim: int = 24) -> np.ndarray:
    Phi = w_phase_kernel_features(X, beta=beta, gamma=gamma, source_dim=source_dim)
    A = np.fft.fft(Phi, axis=1, norm="ortho")
    P = (np.abs(A) ** 2).real
    row_sum = P.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return P / row_sum


def css_probability_kernel(X_left: np.ndarray, X_right: np.ndarray, beta: float = 0.0, gamma: float = 0.30, source_dim: int = 24) -> np.ndarray:
    P_left = css_sector_probabilities(X_left, beta=beta, gamma=gamma, source_dim=source_dim)
    P_right = css_sector_probabilities(X_right, beta=beta, gamma=gamma, source_dim=source_dim)
    return P_left @ P_right.T


def css_diagnostics(P: np.ndarray, y: np.ndarray) -> dict:
    P = np.asarray(P, dtype=np.float64)
    y = np.asarray(y)
    entropy = -np.sum(P * np.log(np.maximum(P, 1e-300)), axis=1)
    dominant = P.argmax(axis=1)
    out = {
        "sector_entropy_mean": float(entropy.mean()),
        "sector_entropy_std": float(entropy.std()),
        "max_sector_probability_mean": float(P.max(axis=1).mean()),
        "max_sector_probability_std": float(P.max(axis=1).std()),
    }
    if len(np.unique(y)) == 2:
        c0 = P[y == 0].mean(axis=0)
        c1 = P[y == 1].mean(axis=0)
        out["sector_centroid_distance"] = float(np.linalg.norm(c1 - c0))
        # Agreement: sample dominant sector equals class centroid's dominant sector.
        cdom = {0: int(c0.argmax()), 1: int(c1.argmax())}
        out["dominant_sector_label_agreement"] = float(np.mean([dominant[i] == cdom[int(y[i])] for i in range(len(y))]))
    return out
