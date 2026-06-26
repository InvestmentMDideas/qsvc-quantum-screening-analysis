"""Tests for the projected quantum kernel.

A. Closed-form vs partial-trace correctness for n in [4, 6, 8, 10].
B. Diagonal = 1 (any RBF on the same point is 1).
C. PSD: random kernel has min eigenvalue >= -1e-10.
D. bounded_centered_product with lambda=inf == centered_product.
E. Projected kernel alignment >= fidelity (transfer-kernel) alignment on
   a planted-structure synthetic dataset at n=16.
"""
from __future__ import annotations

import numpy as np
import pytest

from qsvc_pipeline.diagnostics import kernel_summary
from qsvc_pipeline.quantum.projected_kernel import (
    ProjectedKernelConfig,
    build_projected_kernel,
    compute_c_vector,
    local_phase_theta,
    pair_phase_phi,
    partial_trace_reference,
)
from qsvc_pipeline.quantum.transfer_kernel import (
    TransferKernelConfig,
    build_train_transfer_kernel,
)


def _random_features(rng, m, n, lo=-np.pi, hi=np.pi):
    return rng.uniform(lo, hi, size=(m, n)).astype(np.float64)


# ---------------------------------------------------------------- A: closed-form vs partial-trace

@pytest.mark.parametrize("n_qubits", [4, 6, 8, 10])
def test_closed_form_matches_partial_trace(n_qubits):
    rng = np.random.default_rng(100 + n_qubits)
    cfg = ProjectedKernelConfig(
        n_qubits=n_qubits,
        alpha=0.30,
        interaction="centered_product",
        gamma=1.0,
        single_phase_source="x",
        pair_phase_source="x",  # centered: q == x anyway
    )
    X = _random_features(rng, 30, n_qubits)
    c_closed = compute_c_vector(X, cfg)
    for row, x in enumerate(X):
        rhos = partial_trace_reference(x, cfg)
        # rho_i[0, 1] in z-basis == c_i(x). diagonals should be 1/2.
        for i in range(n_qubits):
            assert abs(rhos[i, 0, 0] - 0.5) < 1e-10, f"row={row} qubit={i}: rho[0,0]={rhos[i,0,0]}"
            assert abs(rhos[i, 1, 1] - 0.5) < 1e-10
            assert abs(rhos[i, 1, 0] - rhos[i, 0, 1].conjugate()) < 1e-12
            err = abs(rhos[i, 0, 1] - c_closed[row, i])
            assert err <= 1e-10, (
                f"row={row} qubit={i}: |rho[0,1] - c|={err:.3e} "
                f"rho={rhos[i, 0, 1]}, c={c_closed[row, i]}"
            )


# ---------------------------------------------------------------- B: diagonal == 1

@pytest.mark.parametrize("n", [8, 16])
def test_projected_kernel_diagonal_is_one(n):
    rng = np.random.default_rng(7)
    cfg = ProjectedKernelConfig(n_qubits=n, alpha=0.30, gamma=2.0)
    X = _random_features(rng, 20, n)
    K = build_projected_kernel(X, X, cfg, block_size=8)
    assert np.max(np.abs(np.diag(K) - 1.0)) < 1e-12


# ---------------------------------------------------------------- C: PSD

def test_projected_kernel_psd():
    rng = np.random.default_rng(11)
    n = 16
    cfg = ProjectedKernelConfig(n_qubits=n, alpha=0.30, gamma=1.0)
    X = _random_features(rng, 20, n)
    K = build_projected_kernel(X, X, cfg, block_size=8)
    K = (K + K.T) * 0.5
    eigs = np.linalg.eigvalsh(K)
    assert eigs.min() >= -1e-10, f"min eigenvalue = {eigs.min():.3e}"


def test_projected_kernel_symmetry():
    rng = np.random.default_rng(12)
    n = 8
    cfg = ProjectedKernelConfig(n_qubits=n, alpha=0.30, gamma=1.0)
    X = _random_features(rng, 16, n)
    K = build_projected_kernel(X, X, cfg, block_size=8)
    assert np.max(np.abs(K - K.T)) < 1e-12


# ---------------------------------------------------------------- D: bounded == centered at Lambda=inf

def test_bounded_infinity_equals_centered():
    rng = np.random.default_rng(13)
    n = 12
    cfg_centered = ProjectedKernelConfig(
        n_qubits=n,
        alpha=0.30,
        interaction="centered_product",
        gamma=1.0,
        single_phase_source="x",
        pair_phase_source="x",
    )
    cfg_bounded = ProjectedKernelConfig(
        n_qubits=n,
        alpha=0.30,
        interaction="bounded_centered_product",
        lambda_bound=float("inf"),
        gamma=1.0,
        single_phase_source="x",
        pair_phase_source="q",  # with Lambda=inf, q == x, so this also yields centered
    )
    X = _random_features(rng, 16, n)
    K1 = build_projected_kernel(X, X, cfg_centered, block_size=8)
    K2 = build_projected_kernel(X, X, cfg_bounded, block_size=8)
    err = np.max(np.abs(K1 - K2))
    assert err < 1e-12, f"max |K_centered - K_bounded(inf)| = {err:.3e}"


# ---------------------------------------------------------------- E: alignment improvement vs fidelity at n=16

def test_projected_alignment_geq_fidelity_on_planted_data():
    """Synthetic two-class dataset with clearly separated centroids in PCA-like space.

    On structured data, the projected kernel's alignment should be >= the fidelity
    (transfer) kernel's alignment.
    """
    rng = np.random.default_rng(2026)
    n = 16
    m_per_class = 100
    # Generate two-class data: class 0 centred near -1, class 1 near +1 in all dims, with noise.
    X0 = rng.normal(loc=-1.0, scale=0.3, size=(m_per_class, n))
    X1 = rng.normal(loc=+1.0, scale=0.3, size=(m_per_class, n))
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(m_per_class, dtype=int), np.ones(m_per_class, dtype=int)])
    # Scale to [-pi, pi]
    lo, hi = X.min(), X.max()
    X = (X - lo) / (hi - lo)  # -> [0, 1]
    X = X * (2 * np.pi) - np.pi  # -> [-pi, pi]

    # Projected
    proj_cfg = ProjectedKernelConfig(n_qubits=n, alpha=0.30, gamma=1.0)
    K_proj = build_projected_kernel(X, X, proj_cfg, block_size=64)
    proj_alignment = kernel_summary(K_proj, y).kernel_target_alignment

    # Fidelity (transfer kernel) at matching alpha
    fid_cfg = TransferKernelConfig(
        n_qubits=n,
        alpha=0.30,
        interaction="centered_product",
        topology="linear",
        reps=1,
    )
    K_fid = build_train_transfer_kernel(X, fid_cfg, block_size=64)
    fid_alignment = kernel_summary(K_fid, y).kernel_target_alignment

    assert proj_alignment >= fid_alignment - 1e-6, (
        f"projected alignment {proj_alignment:.4f} not >= fidelity alignment {fid_alignment:.4f}"
    )
    # Also assert a meaningful margin: the projected kernel should clearly exploit the planted geometry.
    assert proj_alignment > 0.20, (
        f"projected alignment {proj_alignment:.4f} surprisingly low on planted-structure data"
    )


# ---------------------------------------------------------------- diagnostics smoke

def test_compute_projected_kernel_diagnostics_returns_required_keys():
    from qsvc_pipeline.quantum.projected_kernel import compute_projected_kernel_diagnostics
    rng = np.random.default_rng(31)
    n = 10
    cfg = ProjectedKernelConfig(n_qubits=n, alpha=0.30, gamma=1.0)
    X = _random_features(rng, 24, n)
    y = rng.integers(0, 2, size=24)
    K = build_projected_kernel(X, X, cfg, block_size=8)
    d = compute_projected_kernel_diagnostics(K, y)
    for key in ("kernel_target_alignment", "class_separation", "off_diag_mean"):
        assert key in d


def test_theta_phi_shapes():
    rng = np.random.default_rng(41)
    n = 8
    cfg = ProjectedKernelConfig(n_qubits=n, alpha=0.30, gamma=1.0)
    X = _random_features(rng, 5, n)
    theta = local_phase_theta(X, cfg)
    phi = pair_phase_phi(X, cfg)
    assert theta.shape == (5, n)
    assert phi.shape == (5, n - 1)
