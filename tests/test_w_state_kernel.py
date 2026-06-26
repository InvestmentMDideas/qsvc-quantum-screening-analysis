"""Tests for the W state control kernels.

A. W phase feature norm: each psi(x) has unit Euclidean norm.
B. CSS probability normalisation: p_K sums to 1.
C. PSD sanity: kernels are symmetric, phase-diagonal == 1, eigenvalues >= -1e-8.
D. Synthetic cyclic sector recovery: known-K signals at n=16 recover the dominant sector.
E. Kernel separation synthetic: class-0 in K in {0,1} vs class-1 in K in {8,9} gives
   same-class mean > opposite-class mean for the CSS probability kernel.
"""
from __future__ import annotations

import numpy as np
import pytest

from qsvc_pipeline.quantum.w_state_kernel import (
    WStateKernelConfig,
    build_w_state_kernel,
    bounded_q,
    css_sector_probabilities,
    theta_w_state,
    w_phase_features,
)


def _random_features(rng, m, n, lo=-np.pi, hi=np.pi):
    return rng.uniform(lo, hi, size=(m, n)).astype(np.float64)


# ---------------------------------------------------------------- A: W phase feature norm

def test_w_phase_features_unit_norm():
    rng = np.random.default_rng(1)
    n = 12
    cfg = WStateKernelConfig(n_components=n, beta=0.5, gamma=0.3, kernel_type="phase")
    X = _random_features(rng, 20, n)
    psi = w_phase_features(X, cfg)
    norms = np.linalg.norm(psi, axis=-1)
    assert np.max(np.abs(norms - 1.0)) < 1e-10


def test_w_phase_features_complex_phase_only():
    """Each per-site amplitude has magnitude 1/sqrt(n)."""
    rng = np.random.default_rng(2)
    n = 10
    cfg = WStateKernelConfig(n_components=n, beta=0.25, gamma=0.4, kernel_type="phase")
    X = _random_features(rng, 6, n)
    psi = w_phase_features(X, cfg)
    mags = np.abs(psi)
    expected = 1.0 / np.sqrt(n)
    assert np.max(np.abs(mags - expected)) < 1e-12


# ---------------------------------------------------------------- B: CSS normalisation

def test_css_probabilities_sum_to_one():
    rng = np.random.default_rng(3)
    n = 16
    cfg = WStateKernelConfig(n_components=n, beta=0.5, gamma=0.3, kernel_type="css_probability")
    X = _random_features(rng, 30, n)
    p = css_sector_probabilities(X, cfg)
    sums = p.sum(axis=-1)
    assert p.min() >= -1e-15
    assert np.max(np.abs(sums - 1.0)) < 1e-10


def test_bounded_q_finite_lambda_changes_features():
    rng = np.random.default_rng(4)
    n = 8
    X = _random_features(rng, 10, n)
    q_unbounded = bounded_q(X, None)
    q_bounded = bounded_q(X, lambda_bound=1.0)
    np.testing.assert_allclose(q_unbounded, X)
    assert np.max(np.abs(q_bounded - X)) > 1e-3


def test_theta_w_state_uses_ring_indexing():
    n = 6
    cfg = WStateKernelConfig(n_components=n, beta=0.0, gamma=1.0, kernel_type="phase")
    x = np.arange(n, dtype=np.float64)[None, :]  # shape (1, n)
    theta = theta_w_state(x, cfg)[0]
    # gamma * q_i * q_{(i+1) mod n}, beta = 0
    expected = np.array([0 * 1, 1 * 2, 2 * 3, 3 * 4, 4 * 5, 5 * 0], dtype=np.float64)
    np.testing.assert_allclose(theta, expected)


# ---------------------------------------------------------------- C: PSD sanity

def test_kernels_psd_sanity():
    rng = np.random.default_rng(5)
    n = 8
    X = _random_features(rng, 30, n)

    cfg_phase = WStateKernelConfig(n_components=n, beta=0.5, gamma=0.3, kernel_type="phase")
    cfg_css = WStateKernelConfig(n_components=n, beta=0.5, gamma=0.3, kernel_type="css_probability")

    K_phase = build_w_state_kernel(X, X, cfg_phase)
    K_css = build_w_state_kernel(X, X, cfg_css)

    # Symmetry
    assert np.max(np.abs(K_phase - K_phase.T)) < 1e-12
    assert np.max(np.abs(K_css - K_css.T)) < 1e-12

    # Phase kernel: diagonal exactly 1
    assert np.max(np.abs(np.diag(K_phase) - 1.0)) < 1e-12

    # CSS kernel: diagonal positive, between 1/n (uniform) and 1 (delta sector)
    diag_css = np.diag(K_css)
    assert diag_css.min() >= 0.0
    assert diag_css.max() <= 1.0 + 1e-12

    # Eigenvalues should be (numerically) non-negative
    for K in (K_phase, K_css):
        eigs = np.linalg.eigvalsh((K + K.T) * 0.5)
        assert eigs.min() >= -1e-8, f"min eig = {eigs.min():.3e}"


# ---------------------------------------------------------------- D: synthetic CSS recovery

@pytest.mark.parametrize(
    "noise_level,min_accuracy",
    [(0.0, 0.99), (0.05, 0.90)],
)
def test_synthetic_css_sector_recovery(noise_level, min_accuracy):
    """Generate phase vectors with known sector K and verify dominant-sector recovery."""
    rng = np.random.default_rng(int(noise_level * 1e6) + 7)
    n = 16
    cfg = WStateKernelConfig(
        n_components=n,
        beta=1.0,
        gamma=0.0,
        lambda_bound=float("inf"),
        kernel_type="css_probability",
    )

    samples_per_k = 20
    X_rows = []
    K_true = []
    i_indices = np.arange(n, dtype=np.float64)
    for K in range(n):
        for _ in range(samples_per_k):
            phase = 2 * np.pi * K * i_indices / n
            x = phase + rng.standard_normal(n) * noise_level
            X_rows.append(x)
            K_true.append(K)
    X = np.asarray(X_rows)
    K_true = np.asarray(K_true)

    p = css_sector_probabilities(X, cfg)
    dominant = np.argmax(p, axis=-1)
    accuracy = float(np.mean(dominant == K_true))
    assert accuracy >= min_accuracy, (
        f"CSS recovery accuracy {accuracy:.3f} below threshold {min_accuracy} "
        f"at noise={noise_level}"
    )


# ---------------------------------------------------------------- E: class separation synthetic

def test_css_kernel_class_separation_two_clusters():
    rng = np.random.default_rng(9)
    n = 16
    cfg = WStateKernelConfig(
        n_components=n,
        beta=1.0,
        gamma=0.0,
        lambda_bound=float("inf"),
        kernel_type="css_probability",
    )

    samples_per_class = 60
    noise_level = 0.05
    i_indices = np.arange(n, dtype=np.float64)

    X_rows = []
    y_rows = []
    class0_ks = [0, 1]
    class1_ks = [8, 9]
    for cls, ks in [(0, class0_ks), (1, class1_ks)]:
        for _ in range(samples_per_class):
            K = rng.choice(ks)
            phase = 2 * np.pi * K * i_indices / n
            x = phase + rng.standard_normal(n) * noise_level
            X_rows.append(x)
            y_rows.append(cls)
    X = np.asarray(X_rows)
    y = np.asarray(y_rows)

    K = build_w_state_kernel(X, X, cfg)
    n_total = len(y)
    same_mask = np.equal.outer(y, y) & ~np.eye(n_total, dtype=bool)
    diff_mask = ~np.equal.outer(y, y)
    same_mean = float(K[same_mask].mean())
    diff_mean = float(K[diff_mask].mean())
    assert same_mean > diff_mean + 0.1, (
        f"same-class mean {same_mean:.3f} not meaningfully greater than "
        f"opposite-class mean {diff_mean:.3f}"
    )


# ---------------------------------------------------------------- diagnostics smoke

def test_compute_css_diagnostics_returns_required_keys():
    from qsvc_pipeline.quantum.w_state_kernel import compute_css_diagnostics
    rng = np.random.default_rng(11)
    n = 10
    cfg = WStateKernelConfig(n_components=n, beta=0.5, gamma=0.3, kernel_type="phase")
    X = _random_features(rng, 24, n)
    y = rng.integers(0, 2, size=24)
    d = compute_css_diagnostics(X, y, cfg)
    required = {
        "sector_entropy_mean",
        "sector_entropy_std",
        "max_sector_probability_mean",
        "max_sector_probability_std",
        "dominant_sector_label_agreement",
        "class_conditional_sector_centroids",
        "sector_centroid_distance",
        "kernel_alignment",
        "delta_K",
        "same_class_mean",
        "opposite_class_mean",
        "offdiag_mean",
        "offdiag_std",
    }
    missing = required - set(d.keys())
    assert not missing, f"compute_css_diagnostics missing keys: {missing}"
    # The centroid distance is nonnegative and finite
    assert np.isfinite(d["sector_centroid_distance"])
    assert d["sector_centroid_distance"] >= 0.0
