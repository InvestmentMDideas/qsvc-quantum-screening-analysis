"""W state measurement-inspired control kernels and CSS sector diagnostics.

Two kernels are provided as numerical analogues of the W measurement paper:

1. *Phase-preserving W subspace kernel* — treats x as a phase pattern on a ring of
   single-excitation modes and computes the overlap of the resulting equal-amplitude
   superpositions:

       psi_i(x) = exp(i theta_i(x)) / sqrt(n)
       K_W_phase(x, y) = |sum_i conj(psi_i(y)) psi_i(x)|^2
                       = |mean_i exp(i (theta_i(x) - theta_i(y)))|^2

2. *CSS sector probability kernel* — projects each sample onto cyclic shift sectors via
   the unitary DFT of psi and uses the resulting probability distribution as the
   feature representation:

       a_K(x) = (1/sqrt(n)) sum_i psi_i(x) exp(-2 pi i K i / n)
       p_K(x) = |a_K(x)|^2
       K_CSS_prob(x, y) = sum_K p_K(x) p_K(y)

Both kernels are positive semidefinite by construction (the phase kernel is the
Hadamard product of a Hermitian Gram matrix with its conjugate, and the CSS kernel is
the Gram matrix of the probability vectors).

The local phase model is:

    theta_i(x) = beta q_i(x) + gamma q_i(x) q_{i+1}(x)   (ring indexing: q_n = q_0)

where q_i(x) = x_i for lambda=inf and q_i(x) = lambda sin(x_i / lambda) otherwise.

This module is intentionally framework-light: it depends only on NumPy (and SciPy for
the DCT in the upstream feature pipeline). PennyLane is not required.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class WStateKernelConfig:
    n_components: int
    beta: float = 0.5
    gamma: float = 0.30
    lambda_bound: float | None = None
    kernel_type: Literal["phase", "css_probability"] = "phase"
    feature_transform: Literal[
        "raw_pca", "whitened_pca", "dct_pca", "dct_whitened_pca"
    ] = "raw_pca"
    topology: Literal["ring"] = "ring"
    dtype: Literal["complex64", "complex128"] = "complex128"

    def __post_init__(self) -> None:
        if self.n_components < 2:
            raise ValueError(f"n_components must be >= 2 (got {self.n_components})")
        if self.kernel_type not in {"phase", "css_probability"}:
            raise ValueError(f"unsupported kernel_type {self.kernel_type!r}")
        if self.topology != "ring":
            raise ValueError(f"W state kernels are ring-only (got {self.topology!r})")
        if self.feature_transform not in {
            "raw_pca", "whitened_pca", "dct_pca", "dct_whitened_pca"
        }:
            raise ValueError(f"unsupported feature_transform {self.feature_transform!r}")
        if self.dtype not in {"complex64", "complex128"}:
            raise ValueError(f"unsupported dtype {self.dtype!r}")


def _complex_dtype(config: WStateKernelConfig):
    return np.complex128 if config.dtype == "complex128" else np.complex64


def _real_dtype(config: WStateKernelConfig):
    return np.float64 if config.dtype == "complex128" else np.float32


def bounded_q(X: np.ndarray, lambda_bound: float | None) -> np.ndarray:
    """Apply the optional bounded transform q_i(x; Lambda).

    Lambda = None or inf  ->  identity
    Lambda finite          ->  lambda * sin(x / lambda)
    """
    X = np.asarray(X)
    if lambda_bound is None or not np.isfinite(lambda_bound):
        return X
    L = float(lambda_bound)
    if L == 0:
        raise ValueError("lambda_bound = 0 is undefined")
    return L * np.sin(X / L)


def theta_w_state(X: np.ndarray, config: WStateKernelConfig) -> np.ndarray:
    """Compute the local phase array theta_i(x) on a ring.

    Returns an array with the same shape as X. The pair term uses ring indexing
    (q_n = q_0).
    """
    X = np.asarray(X)
    if X.shape[-1] != config.n_components:
        raise ValueError(
            f"feature dim {X.shape[-1]} != n_components={config.n_components}"
        )
    q = bounded_q(X, config.lambda_bound)
    q_next = np.roll(q, -1, axis=-1)
    return config.beta * q + config.gamma * q * q_next


def w_phase_features(X: np.ndarray, config: WStateKernelConfig) -> np.ndarray:
    """Per-site amplitudes psi_i(x) = exp(i theta_i(x)) / sqrt(n).

    Returns a (..., n) complex array with unit Euclidean norm per row.
    """
    theta = theta_w_state(X, config)
    cdt = _complex_dtype(config)
    norm = np.asarray(1.0 / np.sqrt(config.n_components), dtype=_real_dtype(config))
    return (np.exp(1j * theta.astype(_real_dtype(config))) * norm).astype(cdt)


def css_sector_probabilities(X: np.ndarray, config: WStateKernelConfig) -> np.ndarray:
    """Unitary-DFT sector probabilities p_K(x).

    Returns a (..., n) real array. The output normalises to 1 along the last axis by
    Parseval's theorem (we explicitly use the unitary DFT factor 1/sqrt(n)).
    """
    psi = w_phase_features(X, config)
    cdt = _complex_dtype(config)
    a = np.fft.fft(psi, axis=-1)
    a = a.astype(cdt, copy=False) / np.sqrt(config.n_components)
    return (a.real ** 2 + a.imag ** 2).astype(_real_dtype(config))


def build_w_state_kernel(
    X_left: np.ndarray,
    X_right: np.ndarray,
    config: WStateKernelConfig,
) -> np.ndarray:
    """Compute a (M1, M2) W-state kernel matrix according to config.kernel_type."""
    X_left = np.asarray(X_left)
    X_right = np.asarray(X_right)

    if config.kernel_type == "phase":
        psi_L = w_phase_features(X_left, config)
        psi_R = w_phase_features(X_right, config)
        gram = psi_L @ psi_R.conj().T  # complex Hermitian-like gram
        K = (gram.real ** 2 + gram.imag ** 2).astype(np.float64)
        return K

    if config.kernel_type == "css_probability":
        p_L = css_sector_probabilities(X_left, config).astype(np.float64, copy=False)
        p_R = css_sector_probabilities(X_right, config).astype(np.float64, copy=False)
        return p_L @ p_R.T

    raise ValueError(f"unsupported kernel_type: {config.kernel_type}")


def _sector_entropy(p: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    """Shannon entropy of each row of a probability matrix p (in nats)."""
    p_safe = np.clip(p, eps, 1.0)
    return -np.sum(p * np.log(p_safe), axis=-1)


def _dominant_sector_label_agreement(dominant: np.ndarray, y: np.ndarray) -> float:
    """For each occupied dominant sector, score the majority-label accuracy."""
    y = np.asarray(y)
    correct = 0
    total = 0
    for k in np.unique(dominant):
        mask = dominant == k
        if not np.any(mask):
            continue
        labels_in_sector = y[mask]
        majority = int(round(float(labels_in_sector.mean())))
        correct += int(np.sum(labels_in_sector == majority))
        total += int(mask.sum())
    if total == 0:
        return 0.0
    return correct / total


def compute_css_diagnostics(
    X: np.ndarray,
    y: np.ndarray,
    config: WStateKernelConfig,
    *,
    K: np.ndarray | None = None,
) -> dict:
    """Compute extended diagnostics for a W-state kernel + CSS sector distribution.

    If a precomputed training kernel K is provided it is reused for the kernel-level
    diagnostics (alignment, delta_K, etc.); otherwise the kernel is rebuilt internally.
    """
    from qsvc_pipeline.diagnostics import kernel_summary

    X = np.asarray(X)
    y = np.asarray(y)
    p = css_sector_probabilities(X, config)
    entropies = _sector_entropy(p)
    max_prob = p.max(axis=-1)
    dominant = np.argmax(p, axis=-1)

    pos_mask = (y == 1)
    neg_mask = (y == 0)
    centroid_pos = (
        p[pos_mask].mean(axis=0)
        if np.any(pos_mask)
        else np.zeros(config.n_components, dtype=p.dtype)
    )
    centroid_neg = (
        p[neg_mask].mean(axis=0)
        if np.any(neg_mask)
        else np.zeros(config.n_components, dtype=p.dtype)
    )
    sector_centroid_distance = float(np.linalg.norm(centroid_pos - centroid_neg))

    K_train = K if K is not None else build_w_state_kernel(X, X, config)
    summary = kernel_summary(K_train, y)

    return {
        "sector_entropy_mean": float(entropies.mean()),
        "sector_entropy_std": float(entropies.std()),
        "max_sector_probability_mean": float(max_prob.mean()),
        "max_sector_probability_std": float(max_prob.std()),
        "dominant_sector_label_agreement": _dominant_sector_label_agreement(dominant, y),
        "class_conditional_sector_centroids": {
            "positive": centroid_pos.tolist(),
            "negative": centroid_neg.tolist(),
        },
        "sector_centroid_distance": sector_centroid_distance,
        "kernel_alignment": summary.kernel_target_alignment,
        "delta_K": summary.class_separation,
        "same_class_mean": summary.same_class_mean,
        "opposite_class_mean": summary.opposite_class_mean,
        "offdiag_mean": summary.off_diag_mean,
        "offdiag_std": summary.off_diag_std,
        "min_eigenvalue": summary.min_eigenvalue,
        "effective_rank": summary.effective_rank,
    }
