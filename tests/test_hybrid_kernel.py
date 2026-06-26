"""Tests for the hybrid kernel module.

A. Normalised diagonal: normalize_kernel_pair(K)[0] has all-ones diagonal.
B. Convex combination is PSD for lambda in {0, 0.25, 0.5, 0.75, 1}.
C. Endpoint sanity: lambda=0 -> K_classical_norm; lambda=1 -> K_quantum_norm.
D. Symmetry preserved.
E. Cross-kernel normalisation uses train diagonals only.
"""
from __future__ import annotations

import numpy as np
import pytest

from qsvc_pipeline.quantum.hybrid_kernel import (
    build_hybrid_kernel,
    normalize_kernel_pair,
    verify_psd,
)


def _random_psd(rng, m, dim):
    """Build a random PSD m x m kernel by inner product of random feature vectors."""
    X = rng.standard_normal(size=(m, dim))
    K = X @ X.T
    return K, X


def test_normalize_kernel_pair_diagonal_is_one():
    rng = np.random.default_rng(7)
    K, _ = _random_psd(rng, 12, 16)
    K_norm, _ = normalize_kernel_pair(K)
    assert np.max(np.abs(np.diag(K_norm) - 1.0)) < 1e-10


def test_normalize_kernel_pair_symmetric_and_psd():
    rng = np.random.default_rng(8)
    K, _ = _random_psd(rng, 12, 8)
    K_norm, _ = normalize_kernel_pair(K)
    assert np.max(np.abs(K_norm - K_norm.T)) < 1e-12
    eigs = np.linalg.eigvalsh((K_norm + K_norm.T) * 0.5)
    assert eigs.min() >= -1e-10


@pytest.mark.parametrize("lam", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_convex_combo_is_psd(lam):
    rng = np.random.default_rng(int(100 * lam) + 11)
    K1, _ = _random_psd(rng, 16, 12)
    K2, _ = _random_psd(rng, 16, 8)
    K1n, _ = normalize_kernel_pair(K1)
    K2n, _ = normalize_kernel_pair(K2)
    Kh = build_hybrid_kernel(K1n, K2n, lambda_weight=lam)
    eigs = np.linalg.eigvalsh((Kh + Kh.T) * 0.5)
    assert eigs.min() >= -1e-9


def test_endpoint_lambda_zero_returns_classical():
    rng = np.random.default_rng(13)
    K1, _ = _random_psd(rng, 10, 6)
    K2, _ = _random_psd(rng, 10, 6)
    K1n, _ = normalize_kernel_pair(K1)
    K2n, _ = normalize_kernel_pair(K2)
    Kh = build_hybrid_kernel(K1n, K2n, lambda_weight=0.0)
    np.testing.assert_allclose(Kh, K2n)
    Kh1 = build_hybrid_kernel(K1n, K2n, lambda_weight=1.0)
    np.testing.assert_allclose(Kh1, K1n)


def test_hybrid_preserves_symmetry():
    rng = np.random.default_rng(15)
    K1, _ = _random_psd(rng, 10, 6)
    K2, _ = _random_psd(rng, 10, 6)
    K1n, _ = normalize_kernel_pair(K1)
    K2n, _ = normalize_kernel_pair(K2)
    Kh = build_hybrid_kernel(K1n, K2n, lambda_weight=0.42)
    assert np.max(np.abs(Kh - Kh.T)) < 1e-12


def test_cross_kernel_normalised_with_train_diag():
    rng = np.random.default_rng(17)
    train, _ = _random_psd(rng, 12, 8)
    cross = rng.standard_normal(size=(5, 12))
    cross = cross @ cross.T  # not actually a cross — just for shape; use proper cross below
    # Build proper cross: feature inner product between 5 query rows and 12 train rows
    X_q = rng.standard_normal(size=(5, 8))
    X_t = rng.standard_normal(size=(12, 8))
    K_train_proper = X_t @ X_t.T
    K_cross_proper = X_q @ X_t.T
    K_train_norm, K_cross_norm = normalize_kernel_pair(K_train_proper, K_cross_proper)
    # Column factor is d_train[j] = sqrt(K_train_diag[j]); row scale is 1.
    d_train = np.sqrt(np.diag(K_train_proper))
    expected = K_cross_proper / d_train[None, :]
    np.testing.assert_allclose(K_cross_norm, expected, atol=1e-12)


def test_verify_psd_flags_negative_eigenvalue():
    K = np.array([[1.0, 2.0], [2.0, 1.0]])  # eigenvalues 3, -1
    is_psd, min_eig = verify_psd(K, tolerance=1e-8)
    assert not is_psd
    assert min_eig < -0.5
