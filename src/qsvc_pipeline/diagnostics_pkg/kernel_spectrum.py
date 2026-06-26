"""Kernel spectral diagnostics using dense kernels or matrix-vector products.

For M up to roughly 8000, exact eigendecomposition is sometimes still possible
but costly. Stochastic Lanczos Quadrature (SLQ) gives cheaper estimates of
spectral density and trace moments from K @ v products.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

Matvec = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class SLQConfig:
    probes: int = 48
    steps: int = 96
    random_state: int = 17
    reorthogonalize: bool = False


def lanczos_tridiagonal(matvec: Matvec, n: int, steps: int, rng: np.random.Generator, reorthogonalize: bool = False):
    q = rng.normal(size=n)
    q = q / np.linalg.norm(q)
    Q = []
    alphas = []
    betas = []
    q_prev = np.zeros_like(q)
    beta_prev = 0.0

    for k in range(steps):
        z = matvec(q)
        alpha = float(np.dot(q, z))
        z = z - alpha * q - beta_prev * q_prev
        if reorthogonalize:
            for q_old in Q:
                z -= np.dot(q_old, z) * q_old
        beta = float(np.linalg.norm(z))
        alphas.append(alpha)
        if k < steps - 1:
            betas.append(beta)
        Q.append(q.copy())
        if beta < 1e-14:
            break
        q_prev = q
        q = z / beta
        beta_prev = beta

    m = len(alphas)
    T = np.diag(alphas)
    if m > 1:
        b = np.asarray(betas[: m - 1])
        T += np.diag(b, k=1) + np.diag(b, k=-1)
    return T


def slq_spectrum(matvec: Matvec, n: int, config: SLQConfig = SLQConfig()) -> dict:
    rng = np.random.default_rng(config.random_state)
    all_eigs = []
    all_weights = []

    for _ in range(config.probes):
        T = lanczos_tridiagonal(matvec, n=n, steps=config.steps, rng=rng, reorthogonalize=config.reorthogonalize)
        eigvals, eigvecs = np.linalg.eigh(T)
        weights = eigvecs[0, :] ** 2
        all_eigs.append(eigvals)
        all_weights.append(weights)

    eigs = np.concatenate(all_eigs)
    weights = np.concatenate(all_weights)
    weights = weights / weights.sum()

    # Trace estimates for normalized Hutchinson/Lanczos weights: E[v^T f(K)v] * n.
    trace_est = float(n * np.sum(weights * eigs))
    trace2_est = float(n * np.sum(weights * eigs**2))
    positive = np.maximum(eigs, 0)
    positive_mass = float(np.sum(weights[eigs > 0]))

    # Effective rank proxy from weighted spectrum.
    lam = np.maximum(eigs, 0)
    mass = np.sum(weights * lam)
    if mass > 0:
        p = weights * lam / mass
        p = p[p > 0]
        effective_rank_est = float(np.exp(-np.sum(p * np.log(p))))
    else:
        effective_rank_est = 0.0

    return {
        "eigenvalue_samples": eigs,
        "weights": weights,
        "trace_estimate": trace_est,
        "trace2_estimate": trace2_est,
        "effective_rank_estimate": effective_rank_est,
        "min_ritz": float(eigs.min()),
        "max_ritz": float(eigs.max()),
        "positive_mass": positive_mass,
        "near_zero_mass_1e-6": float(np.sum(weights[np.abs(eigs) < 1e-6])),
        "near_zero_mass_1e-4": float(np.sum(weights[np.abs(eigs) < 1e-4])),
    }


def dense_matvec(K: np.ndarray) -> Matvec:
    K = np.asarray(K, dtype=np.float64)
    return lambda v: K @ v


def exact_spectrum_diagnostics(K: np.ndarray) -> dict:
    K = np.asarray(K, dtype=np.float64)
    S = (K + K.T) / 2.0
    eigvals = np.linalg.eigvalsh(S)
    eig_pos = np.maximum(eigvals, 0)
    total = eig_pos.sum()
    if total > 0:
        p = eig_pos / total
        p = p[p > 0]
        effective_rank = float(np.exp(-np.sum(p * np.log(p))))
    else:
        effective_rank = 0.0
    return {
        "min_eigenvalue": float(eigvals.min()),
        "max_eigenvalue": float(eigvals.max()),
        "trace": float(np.trace(K)),
        "trace2": float(np.sum(S * S)),
        "condition_proxy": float(eigvals.max() / max(eig_pos[eig_pos > 1e-12].min(), 1e-12)) if eigvals.size else float("nan"),
        "effective_rank": effective_rank,
        "near_zero_count_1e-8": int(np.sum(np.abs(eigvals) < 1e-8)),
        "negative_count_1e-8": int(np.sum(eigvals < -1e-8)),
    }
