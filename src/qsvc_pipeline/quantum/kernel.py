from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from qsvc_pipeline.config import QuantumConfig
from qsvc_pipeline.quantum.feature_map import generate_states, iter_adjoint_kernel_entries

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class KernelDiagnostics:
    shape: tuple[int, int]
    min_value: float
    max_value: float
    symmetry_error: float | None
    diagonal_error: float | None
    min_eigenvalue: float | None
    correction_applied: str


def gram_from_states(
    states_a: np.ndarray,
    states_b: np.ndarray | None = None,
    block_size: int = 64,
    clip_values: bool = True,
) -> np.ndarray:
    """Compute |A Bᴴ|² in blocks to reduce peak memory use."""
    states_a = np.asarray(states_a)
    states_b = states_a if states_b is None else np.asarray(states_b)

    n_a = states_a.shape[0]
    n_b = states_b.shape[0]
    kernel = np.empty((n_a, n_b), dtype=np.float64)

    for row_start in range(0, n_a, block_size):
        row_end = min(row_start + block_size, n_a)
        a_block = states_a[row_start:row_end]
        for col_start in range(0, n_b, block_size):
            col_end = min(col_start + block_size, n_b)
            b_block = states_b[col_start:col_end]
            overlaps = a_block @ b_block.conj().T
            values = np.abs(overlaps) ** 2
            kernel[row_start:row_end, col_start:col_end] = values.real

    if states_b is states_a and kernel.shape[0] == kernel.shape[1]:
        kernel = symmetrize_training_kernel(kernel)
        np.fill_diagonal(kernel, 1.0)

    if clip_values:
        kernel = np.clip(kernel, 0.0, 1.0)
    return kernel


def build_kernel(
    features_a: np.ndarray,
    config: QuantumConfig,
    features_b: np.ndarray | None = None,
) -> np.ndarray:
    """Build a quantum kernel matrix by state-vector caching or adjoint circuits."""
    if config.kernel_method == "statevector":
        states_a = generate_states(features_a, config)
        states_b = None if features_b is None else generate_states(features_b, config)
        return gram_from_states(
            states_a,
            states_b,
            block_size=config.block_size,
            clip_values=config.clip_kernel_values,
        )

    if config.kernel_method == "adjoint":
        if features_b is None:
            features_b = features_a
        kernel = np.empty((features_a.shape[0], features_b.shape[0]), dtype=np.float64)
        for i, j, value in iter_adjoint_kernel_entries(features_a, features_b, config):
            kernel[i, j] = value
        if features_b is features_a or np.array_equal(features_a, features_b):
            kernel = symmetrize_training_kernel(kernel)
            np.fill_diagonal(kernel, 1.0)
        if config.clip_kernel_values:
            kernel = np.clip(kernel, 0.0, 1.0)
        return kernel

    raise ValueError(f"Unsupported kernel method: {config.kernel_method}")


def build_cross_kernel_from_cached_states(
    query_features: np.ndarray,
    support_states: np.ndarray,
    config: QuantumConfig,
) -> np.ndarray:
    """Build K(query, support) when support quantum states have already been persisted."""
    query_states = generate_states(query_features, config)
    return gram_from_states(
        query_states,
        support_states,
        block_size=config.block_size,
        clip_values=config.clip_kernel_values,
    )


def symmetrize_training_kernel(kernel: np.ndarray) -> np.ndarray:
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1]:
        raise ValueError(f"Expected a square kernel matrix, got shape={kernel.shape}")
    return (kernel + kernel.T) / 2.0


def correct_kernel(kernel: np.ndarray, config: QuantumConfig) -> tuple[np.ndarray, KernelDiagnostics]:
    """Apply a positive semidefinite correction policy to a training kernel."""
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1]:
        raise ValueError("PSD correction is only valid for square training kernels.")

    corrected = symmetrize_training_kernel(np.asarray(kernel, dtype=np.float64))
    np.fill_diagonal(corrected, 1.0)

    eigenvalues = np.linalg.eigvalsh(corrected)
    min_eigenvalue = float(np.min(eigenvalues))
    applied = "none"

    if config.correction == "jitter" and min_eigenvalue < 0.0:
        epsilon = max(config.jitter_floor, -min_eigenvalue + config.jitter_floor)
        corrected = corrected + epsilon * np.eye(corrected.shape[0], dtype=corrected.dtype)
        applied = f"jitter:{epsilon:.3e}"
    elif config.correction == "clip" and min_eigenvalue < 0.0:
        vals, vecs = np.linalg.eigh(corrected)
        vals = np.maximum(vals, config.jitter_floor)
        corrected = (vecs * vals) @ vecs.T
        corrected = symmetrize_training_kernel(corrected)
        applied = f"eigenvalue_clip:{config.jitter_floor:.3e}"
    elif config.correction == "none":
        applied = "none"
    elif config.correction not in {"jitter", "clip", "none"}:
        raise ValueError(f"Unsupported kernel correction: {config.correction}")

    if config.clip_kernel_values:
        corrected = np.clip(corrected, 0.0, None)

    diag_error = float(np.max(np.abs(np.diag(corrected) - 1.0)))
    symmetry_error = float(np.max(np.abs(corrected - corrected.T)))
    final_min_eigenvalue = float(np.min(np.linalg.eigvalsh(corrected)))
    diagnostics = KernelDiagnostics(
        shape=tuple(corrected.shape),
        min_value=float(np.min(corrected)),
        max_value=float(np.max(corrected)),
        symmetry_error=symmetry_error,
        diagonal_error=diag_error,
        min_eigenvalue=final_min_eigenvalue,
        correction_applied=applied,
    )
    LOGGER.info("Kernel diagnostics: %s", diagnostics)
    return corrected, diagnostics


def kernel_diagnostics(kernel: np.ndarray, is_training: bool) -> KernelDiagnostics:
    symmetry_error = None
    diagonal_error = None
    min_eigenvalue = None
    if is_training:
        symmetry_error = float(np.max(np.abs(kernel - kernel.T)))
        diagonal_error = float(np.max(np.abs(np.diag(kernel) - 1.0)))
        min_eigenvalue = float(np.min(np.linalg.eigvalsh(symmetrize_training_kernel(kernel))))
    return KernelDiagnostics(
        shape=tuple(kernel.shape),
        min_value=float(np.min(kernel)),
        max_value=float(np.max(kernel)),
        symmetry_error=symmetry_error,
        diagonal_error=diagonal_error,
        min_eigenvalue=min_eigenvalue,
        correction_applied="none",
    )
