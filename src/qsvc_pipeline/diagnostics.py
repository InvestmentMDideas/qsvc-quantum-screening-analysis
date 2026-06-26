"""Extended kernel diagnostics for QSVC ablation studies.

Computes geometry-aware metrics that predict whether a quantum kernel can be
exploited by an SVM at a recall-constrained operating point, before the SVM is fit.

Reference: Tyler's staged ablation directive (2026-05-16). Key metrics are
class-conditional separation (Δ_K), kernel target alignment, and 1-NN label
agreement.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class KernelSummary:
    n_rows: int
    n_cols: int
    is_square: bool

    # Distribution
    off_diag_mean: float
    off_diag_std: float
    off_diag_min: float
    off_diag_max: float
    diagonal_mean: float | None

    # Spectrum (square kernels only)
    min_eigenvalue: float | None
    effective_rank: float | None
    spectral_decay: float | None

    # Label-aware (require labels)
    same_class_mean: float | None
    opposite_class_mean: float | None
    class_separation: float | None
    kernel_target_alignment: float | None
    nn_label_agreement: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def _off_diagonal_values(kernel: np.ndarray) -> np.ndarray:
    if kernel.shape[0] != kernel.shape[1]:
        return kernel.ravel()
    n = kernel.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return kernel[mask]


def effective_rank(eigenvalues: np.ndarray, tol: float = 1e-12) -> float:
    """Information-theoretic effective rank: exp(H(λ_normalized)).

    Returns a real number in [1, n] roughly indicating how many directions carry signal.
    A near-uniform kernel has effective rank near 1; a highly informative kernel approaches n.
    """
    eigenvalues = np.maximum(np.asarray(eigenvalues, dtype=np.float64), 0.0)
    total = float(np.sum(eigenvalues))
    if total <= tol:
        return 1.0
    p = eigenvalues / total
    nonzero = p[p > tol]
    entropy = float(-np.sum(nonzero * np.log(nonzero)))
    return float(np.exp(entropy))


def kernel_target_alignment(kernel: np.ndarray, labels: np.ndarray) -> float:
    """Uncentered kernel-target alignment: <K, yy^T>_F / (||K||_F * ||yy^T||_F).

    Labels in {0, 1} are mapped to {-1, +1}. Range is [-1, 1]; higher means K better
    matches the binary class indicator outer product.
    """
    y = np.where(np.asarray(labels) == 1, 1.0, -1.0)
    Y = np.outer(y, y)
    num = float(np.sum(kernel * Y))
    den = float(np.linalg.norm(kernel) * np.linalg.norm(Y))
    if den == 0.0:
        return 0.0
    return num / den


def nearest_neighbor_label_agreement(kernel: np.ndarray, labels: np.ndarray) -> float:
    """For each row, find the off-diagonal column with max kernel value; return fraction
    of rows where that nearest neighbor's label matches the row's label.
    """
    n = kernel.shape[0]
    if n != kernel.shape[1] or n != len(labels):
        raise ValueError("nn_label_agreement requires a square kernel matched to labels.")
    masked = kernel.copy()
    np.fill_diagonal(masked, -np.inf)
    nn_idx = np.argmax(masked, axis=1)
    return float(np.mean(np.asarray(labels)[nn_idx] == np.asarray(labels)))


def class_conditional_stats(kernel: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    """Return (same_class_mean, opposite_class_mean, separation Δ_K).

    Means are over off-diagonal entries. Δ_K = same - opposite.
    """
    labels = np.asarray(labels)
    n = kernel.shape[0]
    same_mask = np.equal.outer(labels, labels) & ~np.eye(n, dtype=bool)
    diff_mask = ~np.equal.outer(labels, labels)
    same_vals = kernel[same_mask]
    diff_vals = kernel[diff_mask]
    same_mean = float(np.mean(same_vals)) if same_vals.size else float("nan")
    diff_mean = float(np.mean(diff_vals)) if diff_vals.size else float("nan")
    return same_mean, diff_mean, same_mean - diff_mean


def kernel_summary(
    kernel: np.ndarray,
    labels: np.ndarray | None = None,
    compute_spectrum: bool = True,
) -> KernelSummary:
    """Compute the extended diagnostic suite on a kernel matrix."""
    kernel = np.asarray(kernel, dtype=np.float64)
    n_rows, n_cols = kernel.shape
    is_square = n_rows == n_cols
    off_diag = _off_diagonal_values(kernel)

    min_eig = None
    eff_rank = None
    spectral_decay = None
    if is_square and compute_spectrum:
        sym = (kernel + kernel.T) / 2.0
        eigvals = np.linalg.eigvalsh(sym)
        min_eig = float(np.min(eigvals))
        eff_rank = effective_rank(np.maximum(eigvals, 0.0))
        positive = np.maximum(eigvals, 0.0)
        positive_sorted = np.sort(positive)[::-1]
        if positive_sorted[0] > 0:
            spectral_decay = float(positive_sorted[-1] / positive_sorted[0])

    same_mean = diff_mean = sep = align = nn_agree = None
    if labels is not None and is_square:
        same_mean, diff_mean, sep = class_conditional_stats(kernel, labels)
        align = kernel_target_alignment(kernel, labels)
        nn_agree = nearest_neighbor_label_agreement(kernel, labels)

    return KernelSummary(
        n_rows=n_rows,
        n_cols=n_cols,
        is_square=is_square,
        off_diag_mean=float(np.mean(off_diag)),
        off_diag_std=float(np.std(off_diag)),
        off_diag_min=float(np.min(off_diag)),
        off_diag_max=float(np.max(off_diag)),
        diagonal_mean=float(np.mean(np.diag(kernel))) if is_square else None,
        min_eigenvalue=min_eig,
        effective_rank=eff_rank,
        spectral_decay=spectral_decay,
        same_class_mean=same_mean,
        opposite_class_mean=diff_mean,
        class_separation=sep,
        kernel_target_alignment=align,
        nn_label_agreement=nn_agree,
    )
