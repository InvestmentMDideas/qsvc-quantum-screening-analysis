from __future__ import annotations

import numpy as np

from qsvc_pipeline.quantum.feature_map import entangling_pairs, estimate_state_memory_bytes
from qsvc_pipeline.quantum.kernel import correct_kernel, gram_from_states
from qsvc_pipeline.config import QuantumConfig


def test_gram_from_states_sets_unit_diagonal() -> None:
    states = np.eye(4, dtype=np.complex128)[:3]
    kernel = gram_from_states(states, block_size=2)
    assert kernel.shape == (3, 3)
    assert np.allclose(np.diag(kernel), 1.0)
    assert np.allclose(kernel, kernel.T)


def test_cross_kernel_shape() -> None:
    states_a = np.eye(4, dtype=np.complex128)[:2]
    states_b = np.eye(4, dtype=np.complex128)[1:4]
    kernel = gram_from_states(states_a, states_b, block_size=2)
    assert kernel.shape == (2, 3)


def test_kernel_jitter_correction() -> None:
    config = QuantumConfig(n_qubits=2, correction="jitter", jitter_floor=1e-8)
    bad = np.array([[1.0, 1.2], [1.2, 1.0]])
    corrected, diagnostics = correct_kernel(bad, config)
    assert diagnostics.min_eigenvalue >= -1e-10
    assert corrected.shape == bad.shape


def test_entangling_pairs() -> None:
    assert entangling_pairs(4, "linear") == [(0, 1), (1, 2), (2, 3)]
    assert entangling_pairs(4, "ring") == [(0, 1), (1, 2), (2, 3), (3, 0)]


def test_state_memory_estimate() -> None:
    assert estimate_state_memory_bytes(10, "complex128") == 16 * 2**10
