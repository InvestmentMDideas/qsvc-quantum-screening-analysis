"""Hybrid kernel: convex combination of a quantum kernel and a classical RBF kernel.

A sum of positive semidefinite kernels is PSD. Therefore

    K_hybrid(x, y) = lambda * K_quantum(x, y) + (1 - lambda) * K_classical(x, y)

is a valid kernel for any lambda in [0, 1]. SVC(kernel="precomputed") accepts it
directly.

Because the two kernels have very different natural scales (the fidelity quantum
kernel has off-diagonal mean ~0.02 at n=24, vs ~0.6 for an RBF kernel at the same
feature dimensionality), we normalise both with the cosine / diagonal-centred trick:

    K'(x, y) = K(x, y) / sqrt(K(x, x) * K(y, y))

After normalisation both have unit diagonal and comparable scale.
"""
from __future__ import annotations

import numpy as np


def normalize_kernel(
    K: np.ndarray,
    K_train: np.ndarray | None = None,
) -> np.ndarray:
    """Divide each entry by sqrt(K_train_diag[i] * K_train_diag[j]).

    For a square training kernel pass K_train=None (or the kernel itself); the diagonal
    is taken from K directly. For a cross-kernel (K_left_train) pass the corresponding
    square training kernel as K_train.

    After normalisation a square training kernel has all-ones diagonal.
    """
    K = np.asarray(K, dtype=np.float64)
    if K_train is None:
        if K.shape[0] != K.shape[1]:
            raise ValueError(
                "K_train must be supplied for non-square kernels so the normaliser "
                "references training diagonals only"
            )
        d_left = np.sqrt(np.clip(np.diag(K), 1e-300, None))
        d_right = d_left
    else:
        K_train = np.asarray(K_train, dtype=np.float64)
        if K.shape[1] != K_train.shape[0]:
            raise ValueError(
                f"K cols {K.shape[1]} != K_train rows {K_train.shape[0]}; column normaliser "
                "must use training diagonals"
            )
        d_right = np.sqrt(np.clip(np.diag(K_train), 1e-300, None))
        if K.shape[0] == K_train.shape[0] and np.allclose(K, K.T, atol=1e-10) and np.allclose(K, K_train):
            d_left = d_right
        else:
            # For cross kernels the left-diagonal is unknown; this normalisation uses the
            # training diagonals on the right side and a *consistent* per-row factor by
            # taking the L2 norm of each cross-row over the training set as a proxy is not
            # the same recipe. We instead require the caller to use the standard recipe
            # (train-train normalisation references its own diagonal, cross kernels use
            # train-diag on both sides):
            d_left = d_right[: K.shape[0]] if K.shape[0] <= K_train.shape[0] else None
            if d_left is None:
                raise ValueError(
                    "for cross kernels with rows > train rows you must provide a square left "
                    "training kernel; this helper assumes K_left_train where left rows = train rows"
                )

    out = K / np.outer(d_left, d_right)
    return out


def normalize_kernel_pair(
    K_train: np.ndarray,
    K_cross: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Normalise a train kernel and (optionally) a cross kernel using the train diagonal.

    K_train (m, m): square positive kernel. Diagonal d = sqrt(diag(K_train)).
    K_cross (m_query, m_train): cross kernel. Each entry K_cross[i, j] is divided by
        d_query[i] * d_train[j], where d_query[i] is taken from the diagonal of the
        train kernel evaluated at the query sample's own feature point. Because we do
        not have access to that diagonal directly for arbitrary feature maps, we use
        the standard recipe: assume the kernel itself has unit self-similarity for
        query rows (true for fidelity kernels by construction, and for RBF kernels) so
        the row factor is 1 and only the column factor d_train[j] applies.

        Specifically: K_cross_norm[i, j] = K_cross[i, j] / d_train[j].

    Returns (K_train_norm, K_cross_norm). K_cross_norm is None if K_cross is None.
    """
    K_train = np.asarray(K_train, dtype=np.float64)
    if K_train.shape[0] != K_train.shape[1]:
        raise ValueError(f"K_train must be square, got {K_train.shape}")
    d_train = np.sqrt(np.clip(np.diag(K_train), 1e-300, None))
    K_train_norm = K_train / np.outer(d_train, d_train)
    K_cross_norm = None
    if K_cross is not None:
        K_cross = np.asarray(K_cross, dtype=np.float64)
        if K_cross.shape[1] != K_train.shape[0]:
            raise ValueError(
                f"K_cross cols {K_cross.shape[1]} != K_train rows {K_train.shape[0]}"
            )
        K_cross_norm = K_cross / d_train[None, :]
    return K_train_norm, K_cross_norm


def build_hybrid_kernel(
    K_quantum: np.ndarray,
    K_classical: np.ndarray,
    lambda_weight: float,
) -> np.ndarray:
    """Convex combination K_hybrid = lambda * K_quantum + (1 - lambda) * K_classical.

    Both kernels are expected to have already been normalised (diagonals ~ 1 for
    training kernels). Shapes must match.
    """
    if K_quantum.shape != K_classical.shape:
        raise ValueError(
            f"shape mismatch: K_quantum {K_quantum.shape} vs K_classical {K_classical.shape}"
        )
    if not 0.0 <= lambda_weight <= 1.0:
        raise ValueError(f"lambda must be in [0, 1], got {lambda_weight}")
    return lambda_weight * K_quantum + (1.0 - lambda_weight) * K_classical


def verify_psd(K: np.ndarray, tolerance: float = 1e-8) -> tuple[bool, float]:
    """Return (is_psd, min_eigenvalue) for a symmetric kernel.

    Computes the minimum eigenvalue via eigvalsh on the symmetrised kernel. A kernel is
    declared PSD when min eigenvalue >= -tolerance.
    """
    K = np.asarray(K, dtype=np.float64)
    if K.shape[0] != K.shape[1]:
        raise ValueError("verify_psd requires a square matrix")
    sym = (K + K.T) * 0.5
    min_eig = float(np.linalg.eigvalsh(sym).min())
    return bool(min_eig >= -float(tolerance)), min_eig
