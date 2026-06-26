from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    name: str = "hybrid_qsvc"
    seed: int = 42
    artifact_dir: Path = Path("artifacts/default_run")


@dataclass(frozen=True)
class DataConfig:
    csv_path: Path
    text_column: str = "abstract"
    label_column: str = "label"
    id_column: str | None = "id"
    positive_label: int = 1
    test_size: float = 0.20
    validation_size: float = 0.20
    stratify: bool = True


@dataclass(frozen=True)
class TransformerConfig:
    model_name_or_path: str
    tokenizer_name_or_path: str | None = None
    max_length: int = 256
    batch_size: int = 16
    device: str = "auto"
    pooling: Literal["cls", "mean"] = "cls"
    output_dtype: Literal["float32", "float64"] = "float32"


@dataclass(frozen=True)
class AutoencoderConfig:
    hidden_dims: list[int] = field(default_factory=lambda: [256, 64])
    epochs: int = 75
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-6
    patience: int = 10


@dataclass(frozen=True)
class CompressionConfig:
    method: Literal["pca", "autoencoder"] = "pca"
    n_components: int = 12
    scaler_range: tuple[float, float] = (0.0, 3.141592653589793)
    autoencoder: AutoencoderConfig = field(default_factory=AutoencoderConfig)


@dataclass(frozen=True)
class QuantumConfig:
    n_qubits: int = 12
    reps: int = 2
    entanglement: Literal["linear", "ring"] = "linear"
    backend: str = "lightning.qubit"
    state_dtype: Literal["complex64", "complex128"] = "complex128"
    kernel_method: Literal["statevector", "adjoint"] = "statevector"
    block_size: int = 64
    correction: Literal["none", "jitter", "clip"] = "jitter"
    jitter_floor: float = 1e-8
    clip_kernel_values: bool = True
    # Pairwise entangling phase formula:
    #   "shifted_product":  phi = (pi - x_i)(pi - x_j)   (default; matches [0, pi] scaling)
    #   "centered_product": phi = alpha * x_i * x_j      (use with [-pi, pi] scaling)
    interaction: Literal["shifted_product", "centered_product"] = "shifted_product"
    interaction_alpha: float = 1.0


@dataclass(frozen=True)
class SVMConfig:
    C: float = 1.0
    class_weight: str | None = "balanced"
    cache_size_mb: int = 2048
    probability: bool = False


@dataclass(frozen=True)
class ThresholdConfig:
    target_recall: float = 0.99
    positive_label: int = 1


@dataclass(frozen=True)
class BaselineConfig:
    enabled: bool = True
    models: list[str] = field(default_factory=lambda: ["logistic_regression", "linear_svm", "rbf_svm"])


@dataclass(frozen=True)
class RuntimeConfig:
    num_workers: int = 1
    omp_num_threads: int | None = None
    overwrite: bool = False
    verbose: bool = True


@dataclass(frozen=True)
class AppConfig:
    project: ProjectConfig
    data: DataConfig
    transformer: TransformerConfig
    compression: CompressionConfig
    quantum: QuantumConfig
    svm: SVMConfig
    threshold: ThresholdConfig
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


def _as_path(value: str | Path) -> Path:
    return value if isinstance(value, Path) else Path(value)


def _build_dataclass(cls: type, raw: dict[str, Any]) -> Any:
    return cls(**raw)


def load_config(path: str | Path) -> AppConfig:
    """Load a YAML configuration into strongly typed dataclasses."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    project_raw = raw.get("project", {})
    if "artifact_dir" in project_raw:
        project_raw["artifact_dir"] = _as_path(project_raw["artifact_dir"])

    data_raw = raw.get("data", {})
    if "csv_path" in data_raw:
        data_raw["csv_path"] = _as_path(data_raw["csv_path"])

    compression_raw = raw.get("compression", {})
    autoencoder_raw = compression_raw.get("autoencoder", {})
    compression_raw["autoencoder"] = AutoencoderConfig(**autoencoder_raw)
    if "scaler_range" in compression_raw:
        compression_raw["scaler_range"] = tuple(compression_raw["scaler_range"])

    return AppConfig(
        project=ProjectConfig(**project_raw),
        data=DataConfig(**data_raw),
        transformer=TransformerConfig(**raw.get("transformer", {})),
        compression=CompressionConfig(**compression_raw),
        quantum=QuantumConfig(**raw.get("quantum", {})),
        svm=SVMConfig(**raw.get("svm", {})),
        threshold=ThresholdConfig(**raw.get("threshold", {})),
        baselines=BaselineConfig(**raw.get("baselines", {})),
        runtime=RuntimeConfig(**raw.get("runtime", {})),
    )


def config_to_dict(config: AppConfig) -> dict[str, Any]:
    """Convert an AppConfig into a JSON/YAML safe dictionary."""
    def convert(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if hasattr(value, "__dataclass_fields__"):
            return {key: convert(getattr(value, key)) for key in value.__dataclass_fields__}
        if isinstance(value, tuple):
            return [convert(item) for item in value]
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        return value

    return convert(config)
