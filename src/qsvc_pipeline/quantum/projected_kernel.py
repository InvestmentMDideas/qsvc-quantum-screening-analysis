"""Projected quantum kernel (Huang et al. 2021) for the diagonal Rz / linear ZZ family.

The feature map is the same one the transfer-matrix kernel evaluates:

    |psi(x)> = 2^{-n/2} sum_s exp(-i/2 [sum_i theta_i s_i + sum_{(j,k) in E} phi_{jk} s_j s_k]) |s>

with s_i in {+1, -1}, linear-chain nearest-neighbour entanglement, reps=1.

For this circuit family the single-qubit reduced density matrix has the closed form

    rho_i(x) = [[1/2,           c_i(x)],
                [conj(c_i(x)),  1/2  ]]

with

    c_i(x) = (1/2) exp(-i theta_i(x)) * prod_{k ~ i} cos(phi_{ik}(x))

(derived in the spec; verified by partial trace in tests). Neighbours `k ~ i` are the
qubits adjacent to i in the linear chain — interior qubits get two cosine factors,
endpoints get one, an isolated qubit gets none.

The projected kernel of Huang, Broughton, Mohseni et al. is

    K_proj(x, y) = exp(-2 gamma sum_i |c_i(x) - c_i(y)|^2)

i.e. an RBF on the n-dim complex c-features. Requires zero quantum simulation in the
production path — c(x) is two-line vectorised numpy.

A `partial_trace_reference` helper rebuilds the dense state vector and explicitly
partial-traces to rho_i for verification; it is intentionally O(2^n) and used only by
tests at small n.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class ProjectedKernelConfig:
    n_qubits: int
    alpha: float = 0.30
    interaction: Literal["centered_product", "bounded_centered_product"] = "centered_product"
    lambda_bound: float | None = None
    topology: Literal["linear"] = "linear"
    gamma: float = 1.0
    single_phase_source: Literal["x", "q"] = "x"
    pair_phase_source: Literal["x", "q"] = "q"
    dtype: Literal["complex64", "complex128"] = "complex128"

    def __post_init__(self) -> None:
        if self.topology != "linear":
            raise ValueError(f"only linear topology supported, got {self.topology!r}")
        if self.n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1 (got {self.n_qubits})")
        if self.interaction == "bounded_centered_product" and self.lambda_bound is None:
            raise ValueError(
                "bounded_centered_product requires lambda_bound (use np.inf to reduce to centered)"
            )
        if self.gamma <= 0:
            raise ValueError(f"gamma must be > 0, got {self.gamma}")


def _complex_dtype(cfg: ProjectedKernelConfig):
    return np.complex128 if cfg.dtype == "complex128" else np.complex64


def _real_dtype(cfg: ProjectedKernelConfig):
    return np.float64 if cfg.dtype == "complex128" else np.float32


def bounded_q(X: np.ndarray, lambda_bound: float | None) -> np.ndarray:
    """Same convention as the W-state module: identity for Lambda=None or inf."""
    X = np.asarray(X)
    if lambda_bound is None or not np.isfinite(lambda_bound):
        return X
    L = float(lambda_bound)
    if L == 0:
        raise ValueError("lambda_bound = 0 is undefined")
    return L * np.sin(X / L)


def local_phase_theta(X: np.ndarray, config: ProjectedKernelConfig) -> np.ndarray:
    """theta_i(x) per sample, shape matching X."""
    X = np.asarray(X)
    if X.shape[-1] != config.n_qubits:
        raise ValueError(
            f"feature dim {X.shape[-1]} != n_qubits={config.n_qubits}"
        )
    if config.single_phase_source == "x":
        return X
    return bounded_q(X, config.lambda_bound)


def pair_phase_phi(X: np.ndarray, config: ProjectedKernelConfig) -> np.ndarray:
    """phi_{i, i+1}(x) per sample, shape (..., n-1).

    For centered_product / bounded_centered_product:
        phi_{ik}(x) = alpha * source_i(x) * source_k(x)
    where source is x (`pair_phase_source="x"`) or q (otherwise).
    """
    X = np.asarray(X)
    if X.shape[-1] != config.n_qubits:
        raise ValueError(
            f"feature dim {X.shape[-1]} != n_qubits={config.n_qubits}"
        )
    if config.pair_phase_source == "x":
        source = X
    else:
        source = bounded_q(X, config.lambda_bound)
    return config.alpha * source[..., :-1] * source[..., 1:]


def compute_c_vector(X: np.ndarray, config: ProjectedKernelConfig) -> np.ndarray:
    """c_i(x) for each qubit i and each row of X.

    Returns a (..., n) complex array. For linear topology:
        c_0      = (1/2) e^{-i theta_0}   cos(phi_{0,1})
        c_i      = (1/2) e^{-i theta_i}   cos(phi_{i-1,i}) cos(phi_{i,i+1})
        c_{n-1}  = (1/2) e^{-i theta_{n-1}} cos(phi_{n-2,n-1})
    """
    X = np.asarray(X)
    theta = local_phase_theta(X, config)
    phi = pair_phase_phi(X, config)
    cos_phi = np.cos(phi)  # shape (..., n-1)

    n = config.n_qubits
    shape = X.shape
    rdt = _real_dtype(config)
    left = np.ones(shape, dtype=rdt)
    right = np.ones(shape, dtype=rdt)
    left[..., 1:] = cos_phi  # left[i] = cos(phi_{i-1, i}) for i >= 1, =1 for i=0
    right[..., :-1] = cos_phi  # right[i] = cos(phi_{i, i+1}) for i <= n-2, =1 for i=n-1
    neighbour_product = (left * right).astype(rdt, copy=False)

    cdt = _complex_dtype(config)
    factor = np.exp(-1j * theta.astype(rdt))
    c = (0.5 * factor * neighbour_product).astype(cdt)
    return c


def build_projected_kernel(
    X_left: np.ndarray,
    X_right: np.ndarray,
    config: ProjectedKernelConfig,
    *,
    block_size: int = 256,
) -> np.ndarray:
    """Compute K(x, y) = exp(-2 gamma sum_i |c_i(x) - c_i(y)|^2) in blocks."""
    c_left = compute_c_vector(np.asarray(X_left), config)
    c_right = compute_c_vector(np.asarray(X_right), config)
    return build_projected_kernel_from_c(c_left, c_right, config.gamma, block_size=block_size)


def build_projected_kernel_from_c(
    c_left: np.ndarray,
    c_right: np.ndarray,
    gamma: float,
    *,
    block_size: int = 256,
) -> np.ndarray:
    """Compute the projected RBF kernel from precomputed complex c-features."""
    c_left = np.asarray(c_left)
    c_right = np.asarray(c_right)
    M1 = c_left.shape[0]
    M2 = c_right.shape[0]
    K = np.empty((M1, M2), dtype=np.float64)
    minus_two_gamma = -2.0 * float(gamma)

    for i0 in range(0, M1, block_size):
        i1 = min(i0 + block_size, M1)
        left = c_left[i0:i1]
        sq_left = np.sum(np.abs(left) ** 2, axis=1, keepdims=True)
        for j0 in range(0, M2, block_size):
            j1 = min(j0 + block_size, M2)
            right = c_right[j0:j1]
            sq_right = np.sum(np.abs(right) ** 2, axis=1, keepdims=True).T
            cross = left @ right.conj().T
            sqdist = sq_left + sq_right - 2.0 * cross.real
            sqdist = np.clip(sqdist, 0.0, None)
            np.exp(minus_two_gamma * sqdist, out=K[i0:i1, j0:j1])
    return K


def partial_trace_reference(x: np.ndarray, config: ProjectedKernelConfig) -> np.ndarray:
    """Build the dense state vector and partial-trace to rho_i for VERIFICATION ONLY.

    Returns array of shape (n, 2, 2) — one 2x2 reduced density matrix per qubit, in the
    z-basis convention z=0 (s=+1) for index 0 and z=1 (s=-1) for index 1.
    Cost is O(2^n); the caller is responsible for keeping n small.
    """
    n = config.n_qubits
    if n > 14:
        raise ValueError(f"partial_trace_reference is O(2^n); refuse n>{14}, got n={n}")
    x = np.asarray(x).reshape(1, -1)
    theta = local_phase_theta(x, config)[0]
    phi = pair_phase_phi(x, config)[0]

    dim = 2 ** n
    psi = np.empty(dim, dtype=np.complex128)
    # Pre-build bit table: bit i of z. We index z_i as (z >> i) & 1, with s_i = 1 - 2*z_i.
    z_indices = np.arange(dim)
    # Build s matrix of shape (dim, n)
    s = 1 - 2 * ((z_indices[:, None] >> np.arange(n)[None, :]) & 1)
    s = s.astype(np.float64)
    # Compute energy per basis state
    site_term = s @ theta  # (dim,)
    pair_term = np.sum(phi * s[:, :-1] * s[:, 1:], axis=-1)  # (dim,)
    E = site_term + pair_term
    psi[:] = np.exp(-1j * E / 2.0) / np.sqrt(dim)

    rhos = np.empty((n, 2, 2), dtype=np.complex128)
    for i in range(n):
        bit_i = (z_indices >> i) & 1  # 0 or 1
        idx0 = np.where(bit_i == 0)[0]
        idx1 = np.where(bit_i == 1)[0]
        # For idx0 and idx1 to align by the "other bits", we need them in matching order.
        # Both are sorted ascending by z, and the other-bits pattern matches once we strip bit i.
        # idx0[k] and idx1[k] have the same other bits iff idx1[k] = idx0[k] | (1 << i).
        psi0 = psi[idx0]
        psi1 = psi[idx1]
        rhos[i, 0, 0] = np.sum(psi0 * psi0.conj())
        rhos[i, 1, 1] = np.sum(psi1 * psi1.conj())
        rhos[i, 0, 1] = np.sum(psi0 * psi1.conj())
        rhos[i, 1, 0] = np.sum(psi1 * psi0.conj())
    return rhos


def compute_projected_kernel_diagnostics(K_train: np.ndarray, y_train: np.ndarray) -> dict:
    """Wraps the standard diagnostic suite for a projected training kernel."""
    from qsvc_pipeline.diagnostics import kernel_summary

    summary = kernel_summary(K_train, y_train)
    return summary.to_dict()
