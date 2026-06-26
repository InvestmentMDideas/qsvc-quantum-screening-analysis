from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np

from qsvc_pipeline.config import QuantumConfig

LOGGER = logging.getLogger(__name__)


def entangling_pairs(n_qubits: int, topology: str) -> list[tuple[int, int]]:
    if n_qubits < 2:
        return []
    pairs = [(i, i + 1) for i in range(n_qubits - 1)]
    if topology == "ring" and n_qubits > 2:
        pairs.append((n_qubits - 1, 0))
    elif topology != "linear":
        raise ValueError(f"Unsupported entanglement topology: {topology}")
    return pairs


def validate_feature_vector(x: np.ndarray, n_qubits: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"Expected a one dimensional feature vector, got shape={x.shape}")
    if len(x) != n_qubits:
        raise ValueError(f"Feature dimension {len(x)} does not match n_qubits={n_qubits}")
    return x


def _pairwise_phase(
    x_control: float,
    x_target: float,
    interaction: str,
    alpha: float,
) -> float:
    if interaction == "shifted_product":
        return float((np.pi - x_control) * (np.pi - x_target))
    if interaction == "centered_product":
        return float(alpha * x_control * x_target)
    raise ValueError(f"Unsupported interaction: {interaction}")


def apply_zz_feature_map(
    x: np.ndarray,
    n_qubits: int,
    reps: int,
    entanglement: str,
    interaction: str = "shifted_product",
    interaction_alpha: float = 1.0,
) -> None:
    """Apply a ZZ-style feature map to the active PennyLane tape.

    The function intentionally imports PennyLane lazily so non-quantum tests and baseline
    experiments do not require PennyLane to import at module load time.
    """
    import pennylane as qml

    x = validate_feature_vector(x, n_qubits)
    pairs = entangling_pairs(n_qubits, entanglement)

    for _ in range(reps):
        for wire in range(n_qubits):
            qml.Hadamard(wires=wire)
        for wire, angle in enumerate(x):
            qml.RZ(float(angle), wires=wire)
        for control, target in pairs:
            phi = _pairwise_phase(float(x[control]), float(x[target]), interaction, interaction_alpha)
            qml.CNOT(wires=[control, target])
            qml.RZ(phi, wires=target)
            qml.CNOT(wires=[control, target])


def make_state_qnode(config: QuantumConfig):
    """Create a PennyLane QNode returning the state vector for one feature vector."""
    import pennylane as qml

    dev = qml.device(config.backend, wires=config.n_qubits, shots=None)

    @qml.qnode(dev, interface="numpy")
    def circuit(x: np.ndarray):
        apply_zz_feature_map(
            x, config.n_qubits, config.reps, config.entanglement,
            interaction=config.interaction, interaction_alpha=config.interaction_alpha,
        )
        return qml.state()

    return circuit


def make_adjoint_overlap_qnode(config: QuantumConfig):
    """Create a QNode that returns K(x, y) via feature_map(x) followed by adjoint(feature_map)(y)."""
    import pennylane as qml

    dev = qml.device(config.backend, wires=config.n_qubits, shots=None)

    def feature_map(y: np.ndarray) -> None:
        apply_zz_feature_map(
            y, config.n_qubits, config.reps, config.entanglement,
            interaction=config.interaction, interaction_alpha=config.interaction_alpha,
        )

    @qml.qnode(dev, interface="numpy")
    def circuit(x: np.ndarray, y: np.ndarray):
        feature_map(x)
        qml.adjoint(feature_map)(y)
        return qml.probs(wires=list(range(config.n_qubits)))

    return circuit


def estimate_state_memory_bytes(n_qubits: int, dtype: str = "complex128") -> int:
    bytes_per_complex = np.dtype(dtype).itemsize
    return int((2**n_qubits) * bytes_per_complex)


def generate_states(features: np.ndarray, config: QuantumConfig) -> np.ndarray:
    """Generate one state vector per input feature vector."""
    features = np.asarray(features, dtype=float)
    if features.ndim != 2:
        raise ValueError(f"Expected a two dimensional feature matrix, got shape={features.shape}")
    if features.shape[1] != config.n_qubits:
        raise ValueError(
            f"Feature dimension {features.shape[1]} does not match n_qubits={config.n_qubits}"
        )

    qnode = make_state_qnode(config)
    dtype = np.complex64 if config.state_dtype == "complex64" else np.complex128
    states = np.empty((features.shape[0], 2**config.n_qubits), dtype=dtype)

    for row_index, row in enumerate(features):
        state = np.asarray(qnode(row), dtype=dtype)
        norm = np.linalg.norm(state)
        if not np.isclose(norm, 1.0, atol=1e-5):
            LOGGER.warning("Renormalizing state row=%d norm=%.8f", row_index, norm)
            state = state / max(norm, 1e-12)
        states[row_index] = state
    return states


def iter_adjoint_kernel_entries(
    features_a: np.ndarray,
    features_b: np.ndarray,
    config: QuantumConfig,
) -> Iterable[tuple[int, int, float]]:
    """Yield kernel entries computed by the adjoint-circuit method."""
    features_a = np.asarray(features_a, dtype=float)
    features_b = np.asarray(features_b, dtype=float)
    qnode = make_adjoint_overlap_qnode(config)
    for i, x in enumerate(features_a):
        for j, y in enumerate(features_b):
            probs = np.asarray(qnode(x, y))
            yield i, j, float(probs[0])
