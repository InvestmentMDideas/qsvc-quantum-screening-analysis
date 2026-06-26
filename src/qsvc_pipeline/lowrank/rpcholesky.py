"""Randomly pivoted Cholesky approximation for PSD kernels.

This implementation is intended as an experimental baseline/diagnostic. It
accepts a kernel entry oracle so it can be used with the exact transfer matrix
kernel without materializing the full matrix first.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

KernelEntry = Callable[[int, int], float]


@dataclass(frozen=True)
class RPCholeskyConfig:
    rank: int
    random_state: int = 17
    jitter: float = 1e-12


def rpcholesky_from_oracle(n: int, diag: np.ndarray, entry: KernelEntry, config: RPCholeskyConfig) -> dict:
    """Build low-rank K ≈ L L^T using randomly pivoted Cholesky.

    Pivots are sampled proportional to current residual diagonal.
    """
    rng = np.random.default_rng(config.random_state)
    diag_resid = np.asarray(diag, dtype=np.float64).copy()
    L = np.zeros((n, config.rank), dtype=np.float64)
    pivots = []

    for k in range(config.rank):
        mass = diag_resid.clip(min=0).sum()
        if mass <= config.jitter:
            L = L[:, :k]
            break
        probs = diag_resid.clip(min=0) / mass
        p = int(rng.choice(n, p=probs))
        pivot_resid = diag_resid[p]
        if pivot_resid <= config.jitter:
            L = L[:, :k]
            break

        col = np.array([entry(i, p) for i in range(n)], dtype=np.float64)
        if k > 0:
            col = col - L[:, :k] @ L[p, :k]
        col = col / np.sqrt(max(pivot_resid, config.jitter))
        L[:, k] = col
        diag_resid = np.maximum(diag_resid - col**2, 0.0)
        pivots.append(p)

    return {
        "L": L,
        "pivots": np.asarray(pivots, dtype=np.int64),
        "residual_trace": float(diag_resid.sum()),
        "residual_diag": diag_resid,
    }


def nystrom_from_landmarks(K_nm: np.ndarray, K_mm: np.ndarray, jitter: float = 1e-8) -> np.ndarray:
    """Return low-rank feature matrix Φ such that ΦΦ^T approximates K.

    K_nm: n x m kernel between all points and landmarks.
    K_mm: m x m kernel among landmarks.
    """
    S = (K_mm + K_mm.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(S)
    keep = eigvals > jitter
    if not np.any(keep):
        raise ValueError("No positive landmark eigenvalues")
    inv_sqrt = eigvecs[:, keep] @ np.diag(1.0 / np.sqrt(eigvals[keep]))
    return K_nm @ inv_sqrt
