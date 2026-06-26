from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

from qsvc_pipeline.config import CompressionConfig

LOGGER = logging.getLogger(__name__)


class TransformerLike(Protocol):
    def transform(self, x: np.ndarray) -> np.ndarray: ...


@dataclass
class CompressionArtifacts:
    reducer: object
    scaler: MinMaxScaler
    method: str
    n_components: int

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        reduced = self.reducer.transform(embeddings)
        return self.scaler.transform(reduced).astype(np.float64, copy=False)

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "CompressionArtifacts":
        return joblib.load(path)


def fit_compressor(train_embeddings: np.ndarray, config: CompressionConfig, seed: int) -> CompressionArtifacts:
    if config.method == "pca":
        reducer = PCA(n_components=config.n_components, random_state=seed)
        reduced_train = reducer.fit_transform(train_embeddings)
        explained = float(np.sum(reducer.explained_variance_ratio_))
        LOGGER.info("PCA retained variance ratio sum: %.4f", explained)
    elif config.method == "autoencoder":
        reducer = fit_autoencoder_reducer(train_embeddings, config, seed)
        reduced_train = reducer.transform(train_embeddings)
    else:
        raise ValueError(f"Unsupported compression method: {config.method}")

    scaler = MinMaxScaler(feature_range=config.scaler_range)
    scaler.fit(reduced_train)
    return CompressionArtifacts(
        reducer=reducer,
        scaler=scaler,
        method=config.method,
        n_components=config.n_components,
    )


def transform_splits(
    artifacts: CompressionArtifacts,
    train_embeddings: np.ndarray,
    validation_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        artifacts.transform(train_embeddings),
        artifacts.transform(validation_embeddings),
        artifacts.transform(test_embeddings),
    )


class _AutoencoderModelProtocol(Protocol):
    def transform(self, embeddings: np.ndarray) -> np.ndarray: ...


class TorchAutoencoderReducer:
    """Small PyTorch autoencoder wrapper with a scikit-learn-like transform method."""

    def __init__(self, encoder_state: dict, input_dim: int, latent_dim: int, hidden_dims: list[int]):
        self.encoder_state = encoder_state
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims

    def _build_encoder(self):
        import torch.nn as nn

        layers: list[nn.Module] = []
        last_dim = self.input_dim
        for hidden_dim in self.hidden_dims:
            layers.extend([nn.Linear(last_dim, hidden_dim), nn.ReLU()])
            last_dim = hidden_dim
        layers.append(nn.Linear(last_dim, self.latent_dim))
        encoder = nn.Sequential(*layers)
        encoder.load_state_dict(self.encoder_state)
        encoder.eval()
        return encoder

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        import torch

        encoder = self._build_encoder()
        with torch.no_grad():
            tensor = torch.as_tensor(embeddings, dtype=torch.float32)
            return encoder(tensor).cpu().numpy()


def fit_autoencoder_reducer(
    train_embeddings: np.ndarray,
    config: CompressionConfig,
    seed: int,
) -> TorchAutoencoderReducer:
    """Fit a compact autoencoder for nonlinear dimensionality reduction.

    This is intentionally conservative. For serious model selection, keep an internal
    training-only early stopping split outside the external validation set used for thresholding.
    """
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset, random_split
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError("Install torch to use autoencoder compression.") from exc

    torch.manual_seed(seed)
    input_dim = int(train_embeddings.shape[1])
    latent_dim = config.n_components
    hidden_dims = config.autoencoder.hidden_dims

    encoder_layers: list[nn.Module] = []
    last_dim = input_dim
    for hidden_dim in hidden_dims:
        encoder_layers.extend([nn.Linear(last_dim, hidden_dim), nn.ReLU()])
        last_dim = hidden_dim
    encoder_layers.append(nn.Linear(last_dim, latent_dim))
    encoder = nn.Sequential(*encoder_layers)

    decoder_layers: list[nn.Module] = []
    last_dim = latent_dim
    for hidden_dim in reversed(hidden_dims):
        decoder_layers.extend([nn.Linear(last_dim, hidden_dim), nn.ReLU()])
        last_dim = hidden_dim
    decoder_layers.append(nn.Linear(last_dim, input_dim))
    decoder = nn.Sequential(*decoder_layers)

    model = nn.Sequential(encoder, decoder)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.autoencoder.learning_rate,
        weight_decay=config.autoencoder.weight_decay,
    )
    loss_fn = nn.MSELoss()

    dataset = TensorDataset(torch.as_tensor(train_embeddings, dtype=torch.float32))
    validation_count = max(1, int(0.10 * len(dataset)))
    training_count = len(dataset) - validation_count
    generator = torch.Generator().manual_seed(seed)
    train_ds, validation_ds = random_split(dataset, [training_count, validation_count], generator=generator)
    train_loader = DataLoader(train_ds, batch_size=config.autoencoder.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_ds, batch_size=config.autoencoder.batch_size, shuffle=False)

    best_loss = float("inf")
    best_encoder_state = None
    patience_left = config.autoencoder.patience

    for epoch in range(config.autoencoder.epochs):
        model.train()
        for (batch,) in train_loader:
            optimizer.zero_grad(set_to_none=True)
            reconstructed = model(batch)
            loss = loss_fn(reconstructed, batch)
            loss.backward()
            optimizer.step()

        model.eval()
        validation_losses: list[float] = []
        with torch.no_grad():
            for (batch,) in validation_loader:
                validation_losses.append(float(loss_fn(model(batch), batch).item()))
        validation_loss = float(np.mean(validation_losses))
        LOGGER.info("Autoencoder epoch=%d validation_mse=%.6f", epoch + 1, validation_loss)

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_encoder_state = {key: value.detach().cpu().clone() for key, value in encoder.state_dict().items()}
            patience_left = config.autoencoder.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                LOGGER.info("Autoencoder early stopping at epoch=%d", epoch + 1)
                break

    if best_encoder_state is None:
        best_encoder_state = {key: value.detach().cpu().clone() for key, value in encoder.state_dict().items()}

    return TorchAutoencoderReducer(best_encoder_state, input_dim, latent_dim, hidden_dims)
