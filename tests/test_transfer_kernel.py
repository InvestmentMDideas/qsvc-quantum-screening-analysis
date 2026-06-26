"""Tests for the exact transfer-matrix kernel.

A. Diagonal:                K(x, x) == 1 within 1e-10 for complex128.
B. Symmetry:                K(x, y) == K(y, x) within 1e-10.
C. Bounded == centered:     bounded_centered_product with lambda_bound=inf == centered_product.
D. Dense equivalence:       matches PennyLane state-vector overlap for n in {4, 8, 10, 12}, 50 pairs each.
E. Small-kernel equivalence:full kernel agrees with dense for X.shape=(32, 10).
"""
from __future__ import annotations

import numpy as np
import pytest

from qsvc_pipeline.quantum.transfer_kernel import (
    TransferKernelConfig,
    _batch_overlaps,
    build_train_transfer_kernel,
    build_transfer_kernel,
    transfer_kernel_value,
    transfer_overlap,
)


def _quantum_config_for_transfer(tcfg: TransferKernelConfig):
    """Build the matching dense PennyLane config."""
    from qsvc_pipeline.config import QuantumConfig
    return QuantumConfig(
        n_qubits=tcfg.n_qubits,
        reps=tcfg.reps,
        entanglement="linear",
        backend="default.qubit",
        state_dtype="complex128",
        kernel_method="statevector",
        block_size=64,
        correction="none",
        jitter_floor=1e-8,
        clip_kernel_values=False,
        interaction=tcfg.interaction if tcfg.interaction != "bounded_centered_product" else "centered_product",
        interaction_alpha=tcfg.alpha,
    )


def _random_features(rng, n_rows: int, n_qubits: int) -> np.ndarray:
    """Random features uniformly drawn from [-pi, pi]^n."""
    return rng.uniform(-np.pi, np.pi, size=(n_rows, n_qubits)).astype(np.float64)


# ---------------------------------------------------------------- Test A: diagonal

def test_diagonal_equals_one_complex128():
    rng = np.random.default_rng(1)
    n = 8
    X = _random_features(rng, 20, n)
    cfg = TransferKernelConfig(n_qubits=n, alpha=0.30, interaction="centered_product")
    for i in range(X.shape[0]):
        k = transfer_kernel_value(X[i], X[i], cfg)
        assert abs(k - 1.0) < 1e-10, f"row {i}: K(x,x) = {k}"


def test_diagonal_shifted_product():
    rng = np.random.default_rng(2)
    n = 6
    X = _random_features(rng, 10, n)
    cfg = TransferKernelConfig(n_qubits=n, alpha=1.0, interaction="shifted_product")
    for i in range(X.shape[0]):
        assert abs(transfer_kernel_value(X[i], X[i], cfg) - 1.0) < 1e-10


# ---------------------------------------------------------------- Test B: symmetry

def test_symmetry_kxy_equals_kyx():
    rng = np.random.default_rng(3)
    n = 10
    cfg = TransferKernelConfig(n_qubits=n, alpha=0.30, interaction="centered_product")
    for _ in range(25):
        x = _random_features(rng, 1, n)[0]
        y = _random_features(rng, 1, n)[0]
        kxy = transfer_kernel_value(x, y, cfg)
        kyx = transfer_kernel_value(y, x, cfg)
        assert abs(kxy - kyx) < 1e-10


def test_symmetry_overlap_conjugation():
    """<psi(y)|psi(x)> = conj(<psi(x)|psi(y)>) exactly."""
    rng = np.random.default_rng(4)
    n = 8
    cfg = TransferKernelConfig(n_qubits=n, alpha=0.25, interaction="centered_product")
    x = _random_features(rng, 1, n)[0]
    y = _random_features(rng, 1, n)[0]
    o_xy = transfer_overlap(x, y, cfg)
    o_yx = transfer_overlap(y, x, cfg)
    assert abs(o_xy - np.conjugate(o_yx)) < 1e-12


# ---------------------------------------------------------------- Test C: bounded == centered (Λ = inf)

def test_bounded_infinity_equals_centered():
    rng = np.random.default_rng(5)
    n = 10
    alpha = 0.35
    cfg_c = TransferKernelConfig(
        n_qubits=n, alpha=alpha, interaction="centered_product"
    )
    cfg_b = TransferKernelConfig(
        n_qubits=n,
        alpha=alpha,
        interaction="bounded_centered_product",
        lambda_bound=np.inf,
        single_phase_source="q",
        pair_phase_source="q",
    )
    X = _random_features(rng, 24, n)
    K_c = build_train_transfer_kernel(X, cfg_c, block_size=8)
    K_b = build_train_transfer_kernel(X, cfg_b, block_size=8)
    assert np.max(np.abs(K_c - K_b)) < 1e-12, f"max diff = {np.max(np.abs(K_c - K_b))}"


def test_bounded_finite_lambda_changes_kernel():
    """Sanity check: a finite lambda should produce a *different* kernel from centered."""
    rng = np.random.default_rng(6)
    n = 6
    alpha = 0.30
    cfg_c = TransferKernelConfig(n_qubits=n, alpha=alpha, interaction="centered_product")
    cfg_b = TransferKernelConfig(
        n_qubits=n,
        alpha=alpha,
        interaction="bounded_centered_product",
        lambda_bound=1.0,
        single_phase_source="q",
        pair_phase_source="q",
    )
    X = _random_features(rng, 12, n)
    K_c = build_train_transfer_kernel(X, cfg_c, block_size=4)
    K_b = build_train_transfer_kernel(X, cfg_b, block_size=4)
    assert np.max(np.abs(K_c - K_b)) > 1e-4


# ---------------------------------------------------------------- Test D: dense equivalence

@pytest.mark.parametrize("n_qubits", [4, 8, 10, 12])
def test_dense_equivalence_centered_product(n_qubits: int):
    pytest.importorskip("pennylane", reason="Dense state-vector equivalence tests require PennyLane")
    from qsvc_pipeline.quantum.feature_map import generate_states
    """Compare transfer overlap-modulus-squared against the dense PennyLane state-vector kernel
    on 50 random pairs at alpha=0.30, [-pi, pi] scaling, linear topology, reps=1.
    """
    rng = np.random.default_rng(100 + n_qubits)
    alpha = 0.30
    tcfg = TransferKernelConfig(n_qubits=n_qubits, alpha=alpha, interaction="centered_product")
    qcfg = _quantum_config_for_transfer(tcfg)

    # Build a pool of unique rows so the dense path is one batched state-gen call.
    n_pairs = 50
    X_left = _random_features(rng, n_pairs, n_qubits)
    X_right = _random_features(rng, n_pairs, n_qubits)
    pool = np.vstack([X_left, X_right])  # (2 * n_pairs, n_qubits)
    states = generate_states(pool, qcfg)
    left_states = states[:n_pairs]
    right_states = states[n_pairs:]

    transfer_vals = np.empty(n_pairs, dtype=np.float64)
    dense_vals = np.empty(n_pairs, dtype=np.float64)
    for i in range(n_pairs):
        transfer_vals[i] = transfer_kernel_value(X_left[i], X_right[i], tcfg)
        overlap = np.vdot(right_states[i], left_states[i])  # <right|left>
        dense_vals[i] = float(np.abs(overlap) ** 2)

    max_abs_err = float(np.max(np.abs(transfer_vals - dense_vals)))
    assert max_abs_err <= 1e-8, f"max |transfer - dense| = {max_abs_err:.3e}"


@pytest.mark.parametrize("n_qubits", [4, 8])
def test_dense_equivalence_shifted_product(n_qubits: int):
    pytest.importorskip("pennylane", reason="Dense state-vector equivalence tests require PennyLane")
    from qsvc_pipeline.quantum.feature_map import generate_states
    """Verify the shifted_product convention also matches the repo's dense path."""
    rng = np.random.default_rng(200 + n_qubits)
    tcfg = TransferKernelConfig(n_qubits=n_qubits, alpha=1.0, interaction="shifted_product")
    qcfg = _quantum_config_for_transfer(tcfg)

    n_pairs = 30
    X_left = _random_features(rng, n_pairs, n_qubits)
    X_right = _random_features(rng, n_pairs, n_qubits)
    pool = np.vstack([X_left, X_right])
    states = generate_states(pool, qcfg)
    left_states = states[:n_pairs]
    right_states = states[n_pairs:]

    transfer_vals = np.empty(n_pairs, dtype=np.float64)
    dense_vals = np.empty(n_pairs, dtype=np.float64)
    for i in range(n_pairs):
        transfer_vals[i] = transfer_kernel_value(X_left[i], X_right[i], tcfg)
        dense_vals[i] = float(np.abs(np.vdot(right_states[i], left_states[i])) ** 2)
    max_abs_err = float(np.max(np.abs(transfer_vals - dense_vals)))
    assert max_abs_err <= 1e-8, f"max |transfer - dense| = {max_abs_err:.3e} for shifted_product n={n_qubits}"


# ---------------------------------------------------------------- Test E: small full kernel

def test_small_full_kernel_matches_dense():
    pytest.importorskip("pennylane", reason="Dense state-vector equivalence tests require PennyLane")
    from qsvc_pipeline.quantum.feature_map import generate_states
    from qsvc_pipeline.quantum.kernel import gram_from_states
    rng = np.random.default_rng(303)
    n = 10
    alpha = 0.30
    tcfg = TransferKernelConfig(n_qubits=n, alpha=alpha, interaction="centered_product")
    qcfg = _quantum_config_for_transfer(tcfg)

    X = _random_features(rng, 32, n)
    states = generate_states(X, qcfg)

    K_dense = gram_from_states(states, block_size=16, clip_values=False)
    K_transfer = build_train_transfer_kernel(X, tcfg, block_size=8, clip_values=False)

    max_abs_err = float(np.max(np.abs(K_dense - K_transfer)))
    assert max_abs_err <= 1e-8, f"max |K_dense - K_transfer| = {max_abs_err:.3e}"


# ---------------------------------------------------------------- Sanity

def test_complex64_path_still_close_to_complex128():
    rng = np.random.default_rng(7)
    n = 10
    tcfg_c128 = TransferKernelConfig(n_qubits=n, alpha=0.30, interaction="centered_product", dtype="complex128")
    tcfg_c64 = TransferKernelConfig(n_qubits=n, alpha=0.30, interaction="centered_product", dtype="complex64")
    X = _random_features(rng, 8, n).astype(np.float32)
    K128 = build_train_transfer_kernel(X, tcfg_c128, block_size=4)
    K64 = build_train_transfer_kernel(X, tcfg_c64, block_size=4)
    assert np.max(np.abs(K128 - K64)) <= 1e-4


def test_batch_overlaps_shapes():
    rng = np.random.default_rng(8)
    n = 6
    cfg = TransferKernelConfig(n_qubits=n, alpha=0.3)
    A = _random_features(rng, 5, n)
    B = _random_features(rng, 7, n)
    O = _batch_overlaps(A, B, cfg)
    assert O.shape == (5, 7)
    assert O.dtype == np.complex128


def test_off_diagonal_kernel_is_clipped_to_unit_interval():
    rng = np.random.default_rng(9)
    n = 8
    cfg = TransferKernelConfig(n_qubits=n, alpha=0.3, interaction="centered_product")
    X = _random_features(rng, 16, n)
    K = build_train_transfer_kernel(X, cfg, block_size=4, clip_values=True)
    assert K.min() >= 0.0
    assert K.max() <= 1.0 + 1e-12
