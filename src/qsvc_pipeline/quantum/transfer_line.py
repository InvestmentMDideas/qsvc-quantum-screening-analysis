"""Exact transfer-matrix kernels for one-layer line-topology diagonal feature maps.

This module is designed for the TITAN QSVC experiments where the circuit is:
    |0>^n -> H^n -> Rz local phases -> nearest-neighbor ZZ-style phases
with reps=1 and linear topology.

For this restricted but currently winning circuit family, the fidelity kernel can
be evaluated exactly as a 1D complex Ising partition function. This avoids
constructing 2**n state vectors.

The exact sign convention should be validated against the repository's dense
PennyLane/state-vector implementation. If the existing feature_map.py uses a
half-angle convention that differs from this file, change `phase_scale` in the
config rather than silently changing tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Optional, Tuple

import numpy as np

InteractionKind = Literal[
    "centered_product",
    "bounded_sin_product",
    "bounded_tanh_product",
    "shifted_product",
]


@dataclass(frozen=True)
class TransferLineConfig:
    n_qubits: int
    alpha: float = 0.30
    interaction: InteractionKind = "centered_product"
    lambda_bound: Optional[float] = None
    dtype: Literal["complex64", "complex128"] = "complex128"
    topology: Literal["linear"] = "linear"
    reps: int = 1
    # phase_scale exists to match repo conventions after dense validation.
    # If the dense circuit implements exp(-i angle Z / 2), use 0.5.
    # If it implements the Ising amplitude as exp(i angle * spin), use 1.0.
    phase_scale: float = 0.5
    local_phase: Literal["raw", "bounded"] = "raw"

    def __post_init__(self) -> None:
        if self.reps != 1:
            raise ValueError("TransferLineConfig only supports reps=1.")
        if self.topology != "linear":
            raise ValueError("TransferLineConfig only supports linear topology.")
        if self.n_qubits < 2:
            raise ValueError("n_qubits must be >= 2.")
        if self.lambda_bound is not None and self.lambda_bound <= 0 and not np.isinf(self.lambda_bound):
            raise ValueError("lambda_bound must be positive, np.inf, or None.")


def _complex_dtype(config: TransferLineConfig):
    return np.complex64 if config.dtype == "complex64" else np.complex128


def bounded_transform(x: np.ndarray, interaction: InteractionKind, lambda_bound: Optional[float]) -> np.ndarray:
    """Return q(x) for the selected bounded interaction.

    `centered_product` and lambda=None/inf return the identity.
    """
    x = np.asarray(x, dtype=np.float64)
    if interaction == "centered_product":
        return x
    if interaction == "shifted_product":
        # Kept for compatibility. The edge phase for shifted_product is handled
        # separately because it uses (pi - x_i)(pi - x_j), not q_i q_j.
        return x
    if lambda_bound is None or np.isinf(lambda_bound):
        return x
    lam = float(lambda_bound)
    if interaction == "bounded_sin_product":
        return lam * np.sin(x / lam)
    if interaction == "bounded_tanh_product":
        return lam * np.tanh(x / lam)
    raise ValueError(f"Unknown interaction: {interaction}")


def local_phases(x: np.ndarray, config: TransferLineConfig) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] != config.n_qubits:
        raise ValueError(f"Expected {config.n_qubits} features, got {x.shape[-1]}")
    if config.local_phase == "bounded":
        return bounded_transform(x, config.interaction, config.lambda_bound)
    return x


def edge_phases(x: np.ndarray, config: TransferLineConfig) -> np.ndarray:
    """Nearest-neighbor edge phases for one sample."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] != config.n_qubits:
        raise ValueError(f"Expected {config.n_qubits} features, got {x.shape[-1]}")

    if config.interaction == "shifted_product":
        left = np.pi - x[:-1]
        right = np.pi - x[1:]
        return config.alpha * left * right

    q = bounded_transform(x, config.interaction, config.lambda_bound)
    return config.alpha * q[:-1] * q[1:]


def overlap_from_deltas(delta_theta: np.ndarray, delta_edge: np.ndarray, *, phase_scale: float = 0.5, dtype=np.complex128) -> complex:
    """Exact line transfer overlap from local and edge phase differences.

    Computes:
        A = 2^-n sum_s exp(i * phase_scale * (sum theta_i s_i + sum edge_i s_i s_{i+1}))

    Some quantum libraries use Rz(angle)=exp(-i angle Z/2), so the sign and
    phase_scale must be validated against the dense implementation. The fidelity
    kernel often removes global conjugation differences, but not all convention
    mismatches.
    """
    delta_theta = np.asarray(delta_theta, dtype=np.float64)
    delta_edge = np.asarray(delta_edge, dtype=np.float64)
    n = delta_theta.shape[0]
    if delta_edge.shape[0] != n - 1:
        raise ValueError("delta_edge must have length n-1")

    # Two spin states: +1, -1.
    spins = np.array([1.0, -1.0], dtype=np.float64)
    v = np.exp(1j * phase_scale * delta_theta[0] * spins).astype(dtype, copy=False)

    for j in range(n - 1):
        th = delta_theta[j + 1]
        g = delta_edge[j]
        # T[prev_spin_index, next_spin_index]
        T = np.empty((2, 2), dtype=dtype)
        for a, s_prev in enumerate(spins):
            for b, s_next in enumerate(spins):
                exponent = 1j * phase_scale * (g * s_prev * s_next + th * s_next)
                T[a, b] = np.exp(exponent)
        v = v @ T

    return complex(v.sum() / (2.0 ** n))


def overlap_line_transfer(x: np.ndarray, y: np.ndarray, config: TransferLineConfig) -> complex:
    theta_x = local_phases(x, config)
    theta_y = local_phases(y, config)
    edge_x = edge_phases(x, config)
    edge_y = edge_phases(y, config)
    dtype = _complex_dtype(config)
    return overlap_from_deltas(theta_x - theta_y, edge_x - edge_y, phase_scale=config.phase_scale, dtype=dtype)


def kernel_value(x: np.ndarray, y: np.ndarray, config: TransferLineConfig) -> float:
    amp = overlap_line_transfer(x, y, config)
    value = (amp.conjugate() * amp).real
    # Do not aggressively clip here; let diagnostics catch raw numerical issues.
    return float(value)


def build_kernel_block(X_left: np.ndarray, X_right: np.ndarray, config: TransferLineConfig) -> np.ndarray:
    X_left = np.asarray(X_left, dtype=np.float64)
    X_right = np.asarray(X_right, dtype=np.float64)
    out = np.empty((X_left.shape[0], X_right.shape[0]), dtype=np.float64)
    for i in range(X_left.shape[0]):
        for j in range(X_right.shape[0]):
            out[i, j] = kernel_value(X_left[i], X_right[j], config)
    return out


def _iter_blocks(n_left: int, n_right: int, block_size: int) -> Iterable[Tuple[slice, slice]]:
    for i0 in range(0, n_left, block_size):
        i1 = min(i0 + block_size, n_left)
        for j0 in range(0, n_right, block_size):
            j1 = min(j0 + block_size, n_right)
            yield slice(i0, i1), slice(j0, j1)


def build_kernel_matrix(
    X_left: np.ndarray,
    X_right: np.ndarray,
    config: TransferLineConfig,
    *,
    block_size: int = 128,
    symmetric: bool = False,
    memmap_path: Optional[str | Path] = None,
    clip: bool = True,
) -> np.ndarray:
    """Build a dense or memmapped kernel matrix blockwise.

    If symmetric=True, X_left and X_right must be the same training matrix; only
    upper-triangular blocks are evaluated and mirrored.
    """
    X_left = np.asarray(X_left, dtype=np.float64)
    X_right = np.asarray(X_right, dtype=np.float64)
    n_left, n_right = X_left.shape[0], X_right.shape[0]

    if symmetric and (n_left != n_right or not np.array_equal(X_left, X_right)):
        # np.array_equal is strict but catches accidental misuse. In production,
        # callers can pass the same object or set symmetric=False.
        raise ValueError("symmetric=True requires identical square inputs")

    if memmap_path is None:
        K = np.empty((n_left, n_right), dtype=np.float64)
    else:
        memmap_path = Path(memmap_path)
        memmap_path.parent.mkdir(parents=True, exist_ok=True)
        K = np.memmap(memmap_path, dtype=np.float64, mode="w+", shape=(n_left, n_right))

    if symmetric:
        for i0 in range(0, n_left, block_size):
            i1 = min(i0 + block_size, n_left)
            for j0 in range(i0, n_right, block_size):
                j1 = min(j0 + block_size, n_right)
                block = build_kernel_block(X_left[i0:i1], X_right[j0:j1], config)
                K[i0:i1, j0:j1] = block
                if j0 != i0:
                    K[j0:j1, i0:i1] = block.T
        K[:] = (K + K.T) / 2.0
        np.fill_diagonal(K, 1.0)
    else:
        for rs, cs in _iter_blocks(n_left, n_right, block_size):
            K[rs, cs] = build_kernel_block(X_left[rs], X_right[cs], config)

    if clip:
        np.clip(K, 0.0, 1.0, out=K)
        if symmetric:
            np.fill_diagonal(K, 1.0)

    if isinstance(K, np.memmap):
        K.flush()
    return K


def class_conditional_kernel_stats(K: np.ndarray, y: np.ndarray) -> dict:
    y = np.asarray(y)
    K = np.asarray(K, dtype=np.float64)
    n = K.shape[0]
    if K.shape != (n, n):
        raise ValueError("K must be square")
    if y.shape[0] != n:
        raise ValueError("y length mismatch")

    mask = ~np.eye(n, dtype=bool)
    same = (y[:, None] == y[None, :]) & mask
    opp = (y[:, None] != y[None, :]) & mask
    offdiag = K[mask]
    same_vals = K[same]
    opp_vals = K[opp]

    # Centered kernel target alignment with y in {-1, +1}.
    yy = np.where(y > 0, 1.0, -1.0)
    Y = np.outer(yy, yy)
    centered_K = K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True) + K.mean()
    centered_Y = Y - Y.mean(axis=0, keepdims=True) - Y.mean(axis=1, keepdims=True) + Y.mean()
    denom = np.linalg.norm(centered_K, "fro") * np.linalg.norm(centered_Y, "fro")
    alignment = float(np.sum(centered_K * centered_Y) / denom) if denom > 0 else float("nan")

    eigvals = np.linalg.eigvalsh((K + K.T) / 2.0)
    eigvals_pos = np.maximum(eigvals, 0.0)
    total = eigvals_pos.sum()
    if total > 0:
        p = eigvals_pos / total
        entropy = -np.sum(p[p > 0] * np.log(p[p > 0]))
        effective_rank = float(np.exp(entropy))
    else:
        effective_rank = 0.0

    return {
        "offdiag_mean": float(offdiag.mean()),
        "offdiag_std": float(offdiag.std()),
        "same_class_mean": float(same_vals.mean()) if same_vals.size else float("nan"),
        "opposite_class_mean": float(opp_vals.mean()) if opp_vals.size else float("nan"),
        "delta_K": float(same_vals.mean() - opp_vals.mean()) if same_vals.size and opp_vals.size else float("nan"),
        "kernel_alignment": alignment,
        "min_eigenvalue": float(eigvals.min()),
        "max_eigenvalue": float(eigvals.max()),
        "effective_rank": effective_rank,
        "trace": float(np.trace(K)),
    }
