"""GPU port of the transfer-matrix quantum kernel.

Mirrors `transfer_kernel.py` exactly — same TransferKernelConfig, same numerics,
same blocked driver — but the inner overlap is computed with PyTorch on CUDA.

Drop-in: returns numpy.float64 (M1, M2) Gram matrix, accepted by sklearn SVC
with kernel='precomputed'.

Numerical notes:
  - config.dtype controls precision: complex128 (default) vs complex64. On RTX
    Blackwell consumer GPUs, complex64 is ~64x faster than complex128. complex64
    matches complex128 to ~1e-5 absolute on |K| values for the feature ranges
    used in this project (-pi <= x <= pi), well below noise floor for SVC scores.
  - Block size default is 1024 for GPU (vs 256 on CPU): larger blocks amortize
    kernel launch latency and increase tensor core utilization.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch

from qsvc_pipeline.quantum.transfer_kernel import TransferKernelConfig

LOGGER = logging.getLogger(__name__)


def _torch_complex_dtype(config: TransferKernelConfig):
    return torch.complex128 if config.dtype == "complex128" else torch.complex64


def _torch_real_dtype(config: TransferKernelConfig):
    return torch.float64 if config.dtype == "complex128" else torch.float32


def _q_of_t(x: torch.Tensor, config: TransferKernelConfig) -> torch.Tensor:
    if config.interaction == "centered_product":
        return x
    if config.interaction == "shifted_product":
        return torch.pi - x
    if config.interaction in ("bounded_centered_product", "bounded_sin_product"):
        L = config.lambda_bound
        if L is None or not np.isfinite(L):
            return x
        return L * torch.sin(x / L)
    if config.interaction == "bounded_tanh_product":
        L = config.lambda_bound
        if L is None or not np.isfinite(L):
            return x
        return L * torch.tanh(x / L)
    raise ValueError(f"Unsupported interaction: {config.interaction!r}")


def _theta_t(x: torch.Tensor, config: TransferKernelConfig) -> torch.Tensor:
    if config.single_phase_source == "x":
        return x
    return _q_of_t(x, config)


def _phi_t(x: torch.Tensor, config: TransferKernelConfig) -> torch.Tensor:
    if config.interaction == "shifted_product":
        q = torch.pi - x
        return q[..., :-1] * q[..., 1:]
    source = x if config.pair_phase_source == "x" else _q_of_t(x, config)
    return config.alpha * source[..., :-1] * source[..., 1:]


def _batch_kernel_t(X_left: torch.Tensor, X_right: torch.Tensor,
                    config: TransferKernelConfig) -> torch.Tensor:
    """Compute |<psi(y)|psi(x)>|^2 directly via scaled transfer-matrix recursion.

    At each step, v+ and v- are rescaled so max(|v+|, |v-|) = 1. The discarded
    magnitude is accumulated as log_scale (real). Final kernel:

        log_kernel = 2*log|v+_scaled + v-_scaled| + 2*log_scale - n*log(4)

    This keeps complex64 numerically stable even for n=256+, where unscaled
    intermediate magnitudes would overflow float32 (~3.4e38 ceiling).
    """
    n = config.n_qubits
    if X_left.shape[-1] != n or X_right.shape[-1] != n:
        raise ValueError(
            f"Feature dim {X_left.shape[-1]} / {X_right.shape[-1]} != n_qubits={n}"
        )
    cdt = _torch_complex_dtype(config)
    rdt = _torch_real_dtype(config)

    theta_L = _theta_t(X_left, config)
    theta_R = _theta_t(X_right, config)
    phi_L = _phi_t(X_left, config)
    phi_R = _phi_t(X_right, config)

    delta_theta = theta_L.unsqueeze(1) - theta_R.unsqueeze(0)  # (M1, M2, n)
    delta_phi = phi_L.unsqueeze(1) - phi_R.unsqueeze(0)        # (M1, M2, n-1)

    half_neg_j = torch.tensor(-0.5j, dtype=cdt, device=X_left.device)
    a = delta_theta.to(cdt) * half_neg_j
    b = delta_phi.to(cdt) * half_neg_j

    v_plus = torch.exp(a[..., 0])
    v_minus = torch.exp(-a[..., 0])

    # Per-step normalization keeps |v+|, |v-| <= 1. Track discarded magnitude in
    # log_scale (real). Divide complex tensors by a real positive tensor (torch
    # promotes the real scalar to complex during the broadcast).
    max_mag = torch.maximum(v_plus.abs(), v_minus.abs()).clamp(min=1e-30)
    log_scale = torch.log(max_mag)
    v_plus = v_plus / max_mag
    v_minus = v_minus / max_mag

    for i in range(n - 1):
        bi = b[..., i]
        a_next = a[..., i + 1]
        T_pp = torch.exp(bi + a_next)
        T_pm = torch.exp(-bi - a_next)
        T_mp = torch.exp(-bi + a_next)
        T_mm = torch.exp(bi - a_next)
        v_plus_new = v_plus * T_pp + v_minus * T_mp
        v_minus_new = v_plus * T_pm + v_minus * T_mm
        max_mag = torch.maximum(v_plus_new.abs(), v_minus_new.abs()).clamp(min=1e-30)
        v_plus = v_plus_new / max_mag
        v_minus = v_minus_new / max_mag
        log_scale = log_scale + torch.log(max_mag)

    Z = (v_plus + v_minus).abs().clamp(min=1e-30)  # real, magnitude of scaled sum
    log_kernel = 2.0 * torch.log(Z) + 2.0 * log_scale - n * float(np.log(4.0))
    return torch.exp(log_kernel)


def _batch_overlaps_t(X_left: torch.Tensor, X_right: torch.Tensor,
                      config: TransferKernelConfig) -> torch.Tensor:
    """Unscaled overlap (complex). Used only for small n where overflow is impossible.

    For n_qubits > 60 in complex64 or n_qubits > 500 in complex128, prefer
    _batch_kernel_t which returns |overlap|^2 directly via scaled recursion.
    """
    n = config.n_qubits
    if X_left.shape[-1] != n or X_right.shape[-1] != n:
        raise ValueError(
            f"Feature dim {X_left.shape[-1]} / {X_right.shape[-1]} != n_qubits={n}"
        )
    cdt = _torch_complex_dtype(config)

    theta_L = _theta_t(X_left, config)
    theta_R = _theta_t(X_right, config)
    phi_L = _phi_t(X_left, config)
    phi_R = _phi_t(X_right, config)

    delta_theta = theta_L.unsqueeze(1) - theta_R.unsqueeze(0)
    delta_phi = phi_L.unsqueeze(1) - phi_R.unsqueeze(0)

    half_neg_j = torch.tensor(-0.5j, dtype=cdt, device=X_left.device)
    a = delta_theta.to(cdt) * half_neg_j
    b = delta_phi.to(cdt) * half_neg_j

    v_plus = torch.exp(a[..., 0])
    v_minus = torch.exp(-a[..., 0])

    for i in range(n - 1):
        bi = b[..., i]
        a_next = a[..., i + 1]
        T_pp = torch.exp(bi + a_next)
        T_pm = torch.exp(-bi - a_next)
        T_mp = torch.exp(-bi + a_next)
        T_mm = torch.exp(bi - a_next)
        v_plus_new = v_plus * T_pp + v_minus * T_mp
        v_minus_new = v_plus * T_pm + v_minus * T_mm
        v_plus, v_minus = v_plus_new, v_minus_new

    Z = v_plus + v_minus
    return Z / (2.0 ** n)


def build_transfer_kernel_gpu(
    X_left: np.ndarray,
    X_right: np.ndarray,
    config: TransferKernelConfig,
    symmetric: bool = False,
    block_size: int = 1024,
    device: str = "cuda",
    clip_values: bool = True,
    return_torch: bool = False,
) -> np.ndarray:
    """Build a (M1, M2) Gram matrix on GPU and return as numpy float64.

    Args:
        X_left, X_right: (M, n_qubits) feature arrays.
        config: TransferKernelConfig (same as CPU version).
        symmetric: if True, X_left must equal X_right; computes upper triangle
                   only and mirrors.
        block_size: pair-grid block size on GPU. Default 1024.
        device: torch device string. Default "cuda".
        clip_values: clamp to [0, 1] (defends against round-off in |z|^2 of a
                     unit-modulus quantity).
        return_torch: if True, return torch.Tensor on `device` instead of numpy.
    """
    rdt = _torch_real_dtype(config)

    X_left_t = torch.as_tensor(np.ascontiguousarray(X_left), dtype=rdt, device=device)
    X_right_t = torch.as_tensor(np.ascontiguousarray(X_right), dtype=rdt, device=device)

    M1, M2 = X_left_t.shape[0], X_right_t.shape[0]
    if symmetric and M1 != M2:
        raise ValueError(f"symmetric=True requires square (M1=={M1}, M2=={M2})")

    K = torch.empty((M1, M2), dtype=torch.float64, device=device)

    block_size = max(1, int(block_size))

    if symmetric:
        for i0 in range(0, M1, block_size):
            i1 = min(i0 + block_size, M1)
            for j0 in range(i0, M2, block_size):
                j1 = min(j0 + block_size, M2)
                block = _batch_kernel_t(X_left_t[i0:i1], X_right_t[j0:j1], config).to(torch.float64)
                K[i0:i1, j0:j1] = block
                if j0 != i0:
                    K[j0:j1, i0:i1] = block.T
        K.diagonal().fill_(1.0)
        K = (K + K.T) * 0.5
    else:
        for i0 in range(0, M1, block_size):
            i1 = min(i0 + block_size, M1)
            for j0 in range(0, M2, block_size):
                j1 = min(j0 + block_size, M2)
                K[i0:i1, j0:j1] = _batch_kernel_t(X_left_t[i0:i1], X_right_t[j0:j1], config).to(torch.float64)

    if clip_values:
        K.clamp_(0.0, 1.0)

    if return_torch:
        return K
    return K.cpu().numpy()


def build_train_transfer_kernel_gpu(
    X_train: np.ndarray,
    config: TransferKernelConfig,
    block_size: int = 1024,
    device: str = "cuda",
    clip_values: bool = True,
    return_torch: bool = False,
) -> np.ndarray:
    return build_transfer_kernel_gpu(
        X_train, X_train, config,
        symmetric=True, block_size=block_size, device=device,
        clip_values=clip_values, return_torch=return_torch,
    )
