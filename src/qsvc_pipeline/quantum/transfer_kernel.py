"""Exact transfer-matrix quantum kernel for diagonal Rz/ZZ feature maps.

For the winning circuit family (linear topology, reps=1, diagonal Rz + nearest-neighbor
ZZ), the overlap <psi(y)|psi(x)> reduces to a 1D Ising-type partition function over
spins s in {+1, -1}^n. The transfer-matrix recursion evaluates it in O(n) per pair
instead of constructing dense 2^n state vectors.

The unitary on |0>^n is:

    1. H on every qubit
    2. Rz(theta_i) on qubit i, with Rz(theta) = exp(-i theta/2 Z)
    3. CNOT(i,i+1); Rz(phi_{i,i+1}) on qubit i+1; CNOT(i,i+1)

After step 1 the register is in the equal superposition. Steps 2 and 3 are diagonal in
the computational basis. Substituting s_i = 1 - 2 z_i so that s_i in {+1, -1}:

    |psi(x)> = 2^{-n/2} sum_s exp[-i/2 (sum_i theta_i(x) s_i + sum_i phi_i(x) s_i s_{i+1})] |s>

and:

    <psi(y)|psi(x)> = 2^{-n} sum_s exp[-i/2 (sum_i d_theta_i s_i + sum_i d_phi_i s_i s_{i+1})]

with d_theta_i = theta_i(x) - theta_i(y) and d_phi_i = phi_i(x) - phi_i(y).

Defining a_i = -i d_theta_i / 2 and b_i = -i d_phi_i / 2 turns the sum into a chain
partition function evaluated by an open-chain transfer matrix:

    v_0[s_0] = exp(a_0 s_0)
    v_{i+1}[s_{i+1}] = sum_{s_i} v_i[s_i] exp(b_i s_i s_{i+1} + a_{i+1} s_{i+1})
    Z = sum_s v_{n-1}[s]
    overlap = Z / 2^n
    kernel = |overlap|^2

This is exact (no truncation). The implementation is fully vectorized across the
(M1, M2) pair grid so each block is one numpy expression per chain step.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TransferKernelConfig:
    n_qubits: int
    alpha: float = 1.0
    interaction: Literal[
        "centered_product",
        "bounded_centered_product",
        "bounded_sin_product",
        "bounded_tanh_product",
        "shifted_product",
    ] = "centered_product"
    lambda_bound: float | None = None
    single_phase_source: Literal["x", "q"] = "x"
    pair_phase_source: Literal["x", "q"] = "x"
    dtype: Literal["complex64", "complex128"] = "complex128"
    topology: Literal["linear"] = "linear"
    reps: int = 1

    def __post_init__(self) -> None:
        if self.topology != "linear":
            raise ValueError(f"Transfer kernel only supports linear topology, got {self.topology!r}")
        if self.reps != 1:
            raise ValueError(f"Transfer kernel only supports reps=1, got reps={self.reps}")
        if self.n_qubits < 2:
            raise ValueError(f"n_qubits must be >= 2, got {self.n_qubits}")
        if self.dtype not in {"complex64", "complex128"}:
            raise ValueError(f"dtype must be complex64 or complex128, got {self.dtype!r}")
        if self.interaction in ("bounded_centered_product", "bounded_sin_product", "bounded_tanh_product"):
            if self.lambda_bound is None:
                raise ValueError(
                    f"{self.interaction} requires lambda_bound (use np.inf to reduce to centered)"
                )


def _complex_dtype(config: TransferKernelConfig):
    return np.complex128 if config.dtype == "complex128" else np.complex64


def _real_dtype(config: TransferKernelConfig):
    return np.float64 if config.dtype == "complex128" else np.float32


def _q_of(x: np.ndarray, config: TransferKernelConfig) -> np.ndarray:
    """Per-qubit transformed feature q(x). Acts elementwise along the last axis."""
    if config.interaction == "centered_product":
        return x
    if config.interaction == "shifted_product":
        return np.pi - x
    if config.interaction in ("bounded_centered_product", "bounded_sin_product"):
        L = config.lambda_bound
        assert L is not None  # checked in __post_init__
        if not np.isfinite(L):
            # Lambda -> infinity reduces to centered_product exactly:  L sin(x/L) -> x
            return x
        return L * np.sin(x / L)
    if config.interaction == "bounded_tanh_product":
        L = config.lambda_bound
        assert L is not None
        if not np.isfinite(L):
            return x  # L * tanh(x / L) -> x as L -> inf
        return L * np.tanh(x / L)
    raise ValueError(f"Unsupported interaction: {config.interaction!r}")


def _theta(x: np.ndarray, config: TransferKernelConfig) -> np.ndarray:
    """Single-qubit phase angle theta_i. Shape matches x (..., n)."""
    if config.single_phase_source == "x":
        return x
    return _q_of(x, config)


def _phi(x: np.ndarray, config: TransferKernelConfig) -> np.ndarray:
    """Pairwise phases phi_{i, i+1} for the n-1 linear edges. Shape (..., n-1).

    shifted_product hardcodes phi = (pi - x_i)(pi - x_{i+1}) (no alpha) to match
    the existing repo convention. For centered_product and bounded_centered_product
    the source is selected by pair_phase_source.
    """
    if config.interaction == "shifted_product":
        q = np.pi - x
        return q[..., :-1] * q[..., 1:]
    if config.pair_phase_source == "x":
        source = x
    else:
        source = _q_of(x, config)
    return config.alpha * source[..., :-1] * source[..., 1:]


def _batch_overlaps(X_left: np.ndarray, X_right: np.ndarray, config: TransferKernelConfig) -> np.ndarray:
    """Vectorized overlap matrix for a (M1, M2) pair grid."""
    n = config.n_qubits
    if X_left.shape[-1] != n or X_right.shape[-1] != n:
        raise ValueError(
            f"Feature dim {X_left.shape[-1]} / {X_right.shape[-1]} != n_qubits={n}"
        )
    cdt = _complex_dtype(config)
    rdt = _real_dtype(config)

    X_left = np.ascontiguousarray(X_left, dtype=rdt)
    X_right = np.ascontiguousarray(X_right, dtype=rdt)

    theta_L = _theta(X_left, config).astype(rdt, copy=False)
    theta_R = _theta(X_right, config).astype(rdt, copy=False)
    phi_L = _phi(X_left, config).astype(rdt, copy=False)
    phi_R = _phi(X_right, config).astype(rdt, copy=False)

    # a[i] = -i (theta_L[i] - theta_R[i]) / 2
    # b[i] = -i (phi_L[i]   - phi_R[i])   / 2
    delta_theta = theta_L[:, None, :] - theta_R[None, :, :]  # (M1, M2, n)
    delta_phi = phi_L[:, None, :] - phi_R[None, :, :]        # (M1, M2, n-1)

    half_neg_j = np.asarray(-0.5j, dtype=cdt)
    a = (half_neg_j * delta_theta).astype(cdt, copy=False)
    b = (half_neg_j * delta_phi).astype(cdt, copy=False)

    # Initial site weight at qubit 0.
    v_plus = np.exp(a[..., 0])
    v_minus = np.exp(-a[..., 0])

    # Walk along the chain. For edge i (between qubits i and i+1):
    #   T[s_i, s_{i+1}] = exp(b_i s_i s_{i+1} + a_{i+1} s_{i+1})
    # Enumerating s_i, s_{i+1} in {+1, -1}:
    #   T[+,+] = exp( b_i + a_{i+1})
    #   T[+,-] = exp(-b_i - a_{i+1})
    #   T[-,+] = exp(-b_i + a_{i+1})
    #   T[-,-] = exp( b_i - a_{i+1})
    for i in range(n - 1):
        bi = b[..., i]
        a_next = a[..., i + 1]
        T_pp = np.exp(bi + a_next)
        T_pm = np.exp(-bi - a_next)
        T_mp = np.exp(-bi + a_next)
        T_mm = np.exp(bi - a_next)

        v_plus_new = v_plus * T_pp + v_minus * T_mp
        v_minus_new = v_plus * T_pm + v_minus * T_mm
        v_plus = v_plus_new
        v_minus = v_minus_new

    Z = v_plus + v_minus
    overlap = Z / np.asarray(2.0 ** n, dtype=cdt)
    return overlap


def transfer_overlap(x: np.ndarray, y: np.ndarray, config: TransferKernelConfig) -> complex:
    """Single-pair overlap <psi(y)|psi(x)>."""
    x_arr = np.asarray(x).reshape(1, -1)
    y_arr = np.asarray(y).reshape(1, -1)
    return complex(_batch_overlaps(x_arr, y_arr, config)[0, 0])


def transfer_kernel_value(x: np.ndarray, y: np.ndarray, config: TransferKernelConfig) -> float:
    """Single-pair kernel value |<psi(y)|psi(x)>|^2."""
    return float(np.abs(transfer_overlap(x, y, config)) ** 2)


def build_transfer_kernel(
    X_left: np.ndarray,
    X_right: np.ndarray,
    config: TransferKernelConfig,
    symmetric: bool = False,
    block_size: int = 256,
    n_jobs: int = -1,
    clip_values: bool = True,
) -> np.ndarray:
    """Build a (M1, M2) kernel matrix in blocks.

    n_jobs is accepted for API compatibility but is unused: the inner loop is fully
    vectorized via numpy/BLAS, which is already multi-threaded.
    """
    del n_jobs  # numpy/BLAS handles thread parallelism
    X_left = np.asarray(X_left)
    X_right = np.asarray(X_right)
    M1, M2 = X_left.shape[0], X_right.shape[0]
    if symmetric and (M1 != M2):
        raise ValueError(f"symmetric=True requires square (M1=={M1}, M2=={M2})")
    K = np.empty((M1, M2), dtype=np.float64)

    block_size = max(1, int(block_size))

    if symmetric:
        # Upper triangle including diagonal blocks, mirror to lower.
        for i0 in range(0, M1, block_size):
            i1 = min(i0 + block_size, M1)
            for j0 in range(i0, M2, block_size):
                j1 = min(j0 + block_size, M2)
                overlaps = _batch_overlaps(X_left[i0:i1], X_right[j0:j1], config)
                block = np.abs(overlaps) ** 2
                K[i0:i1, j0:j1] = block
                if j0 != i0:
                    K[j0:j1, i0:i1] = block.T
        np.fill_diagonal(K, 1.0)
        K = (K + K.T) * 0.5
    else:
        for i0 in range(0, M1, block_size):
            i1 = min(i0 + block_size, M1)
            for j0 in range(0, M2, block_size):
                j1 = min(j0 + block_size, M2)
                overlaps = _batch_overlaps(X_left[i0:i1], X_right[j0:j1], config)
                K[i0:i1, j0:j1] = np.abs(overlaps) ** 2

    if clip_values:
        np.clip(K, 0.0, 1.0, out=K)
    return K


def build_train_transfer_kernel(
    X_train: np.ndarray,
    config: TransferKernelConfig,
    block_size: int = 256,
    n_jobs: int = -1,
    clip_values: bool = True,
) -> np.ndarray:
    """Convenience wrapper for the symmetric train kernel."""
    return build_transfer_kernel(
        X_train,
        X_train,
        config,
        symmetric=True,
        block_size=block_size,
        n_jobs=n_jobs,
        clip_values=clip_values,
    )


def compute_transfer_kernel_diagnostics(K_train: np.ndarray, y_train: np.ndarray) -> dict:
    """Wraps the standard diagnostic suite for a square training kernel."""
    from qsvc_pipeline.diagnostics import kernel_summary

    summary = kernel_summary(K_train, y_train)
    return summary.to_dict()
