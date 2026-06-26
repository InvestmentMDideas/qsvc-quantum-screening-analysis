from __future__ import annotations

from pathlib import Path

from qsvc_pipeline.config import load_config


def test_load_toy_config() -> None:
    config = load_config(Path("configs/toy.yaml"))
    assert config.quantum.n_qubits == config.compression.n_components
    assert config.data.text_column == "abstract"
