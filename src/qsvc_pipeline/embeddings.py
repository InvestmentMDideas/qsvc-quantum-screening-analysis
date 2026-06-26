from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from tqdm.auto import tqdm

from qsvc_pipeline.config import TransformerConfig

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmbeddingResult:
    embeddings: np.ndarray
    model_name_or_path: str
    pooling: str
    max_length: int


def resolve_torch_device(configured: str) -> torch.device:
    if configured != "auto":
        return torch.device(configured)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    masked = last_hidden_state * mask
    denom = mask.sum(dim=1).clamp(min=1e-9)
    return masked.sum(dim=1) / denom


def extract_transformer_embeddings(texts: list[str], config: TransformerConfig) -> EmbeddingResult:
    """Extract deterministic transformer embeddings from raw text.

    The function uses AutoModel rather than AutoModelForSequenceClassification, so it returns
    base-model hidden states rather than classification-head logits.
    """
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError("Install transformers and torch to extract embeddings.") from exc

    tokenizer_name = config.tokenizer_name_or_path or config.model_name_or_path
    device = resolve_torch_device(config.device)
    LOGGER.info("Loading tokenizer=%s model=%s on device=%s", tokenizer_name, config.model_name_or_path, device)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model = AutoModel.from_pretrained(config.model_name_or_path)
    model.to(device)
    model.eval()

    dtype = np.float32 if config.output_dtype == "float32" else np.float64
    batches: list[np.ndarray] = []

    with torch.no_grad():
        for start in tqdm(range(0, len(texts), config.batch_size), desc="embedding batches"):
            batch_texts = texts[start : start + config.batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=config.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            outputs = model(**encoded)
            last_hidden_state = outputs.last_hidden_state
            if config.pooling == "cls":
                pooled = last_hidden_state[:, 0, :]
            elif config.pooling == "mean":
                pooled = _mean_pool(last_hidden_state, encoded["attention_mask"])
            else:
                raise ValueError(f"Unsupported pooling method: {config.pooling}")
            batches.append(pooled.detach().cpu().numpy().astype(dtype, copy=False))

    embeddings = np.vstack(batches)
    return EmbeddingResult(
        embeddings=embeddings,
        model_name_or_path=config.model_name_or_path,
        pooling=config.pooling,
        max_length=config.max_length,
    )
