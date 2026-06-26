from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qsvc_pipeline.baselines import fit_baselines
from qsvc_pipeline.compression import fit_compressor, transform_splits
from qsvc_pipeline.config import AppConfig, config_to_dict
from qsvc_pipeline.data import SplitBundle, load_labeled_abstracts, split_dataset
from qsvc_pipeline.embeddings import extract_transformer_embeddings
from qsvc_pipeline.io import ensure_dir, load_array, save_array, save_joblib, save_json
from qsvc_pipeline.logging_utils import configure_logging
from qsvc_pipeline.metrics import classification_metrics_at_threshold, summarize_scores
from qsvc_pipeline.models.svm import fit_precomputed_svc
from qsvc_pipeline.quantum.feature_map import generate_states
from qsvc_pipeline.quantum.kernel import correct_kernel, gram_from_states, kernel_diagnostics
from qsvc_pipeline.threshold import find_threshold_for_target_recall
from qsvc_pipeline.utils import configure_runtime_threads, set_global_seed

LOGGER = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    pass


def _artifact(config: AppConfig, *parts: str) -> Path:
    return config.project.artifact_dir.joinpath(*parts)


def _save_split_frames(config: AppConfig, splits: SplitBundle) -> None:
    split_dir = ensure_dir(_artifact(config, "splits"))
    splits.train.frame.to_csv(split_dir / "train.csv", index=False)
    splits.validation.frame.to_csv(split_dir / "validation.csv", index=False)
    splits.test.frame.to_csv(split_dir / "test.csv", index=False)


def _extract_or_load_embeddings(
    config: AppConfig,
    split_name: str,
    texts: list[str],
) -> np.ndarray:
    path = _artifact(config, "embeddings", f"{split_name}.npy")
    if path.exists() and not config.runtime.overwrite:
        LOGGER.info("Loading cached %s embeddings from %s", split_name, path)
        return load_array(path, mmap_mode="r")
    result = extract_transformer_embeddings(texts, config.transformer)
    save_array(result.embeddings, path)
    return result.embeddings


def _build_or_load_kernels(
    config: AppConfig,
    train_x: np.ndarray,
    validation_x: np.ndarray,
    test_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kernel_dir = ensure_dir(_artifact(config, "kernels"))
    state_dir = ensure_dir(_artifact(config, "quantum_states"))
    train_kernel_path = kernel_dir / "K_train.npy"
    validation_kernel_path = kernel_dir / "K_validation_vs_train.npy"
    test_kernel_path = kernel_dir / "K_test_vs_train.npy"

    if (
        train_kernel_path.exists()
        and validation_kernel_path.exists()
        and test_kernel_path.exists()
        and not config.runtime.overwrite
    ):
        LOGGER.info("Loading cached kernel matrices from %s", kernel_dir)
        return (
            load_array(train_kernel_path, mmap_mode="r"),
            load_array(validation_kernel_path, mmap_mode="r"),
            load_array(test_kernel_path, mmap_mode="r"),
        )

    if train_x.shape[1] != config.quantum.n_qubits:
        raise PipelineError(
            f"Compressed feature dimension {train_x.shape[1]} must equal n_qubits={config.quantum.n_qubits}."
        )

    LOGGER.info("Generating quantum states for training split")
    train_states = generate_states(train_x, config.quantum)
    save_array(train_states, state_dir / "train_states.npy")

    LOGGER.info("Building training quantum kernel")
    k_train = gram_from_states(
        train_states,
        block_size=config.quantum.block_size,
        clip_values=config.quantum.clip_kernel_values,
    )
    k_train, train_diag = correct_kernel(k_train, config.quantum)
    save_json(train_diag.__dict__, kernel_dir / "K_train_diagnostics.json")
    save_array(k_train, train_kernel_path)

    LOGGER.info("Generating quantum states for validation split")
    validation_states = generate_states(validation_x, config.quantum)
    save_array(validation_states, state_dir / "validation_states.npy")
    k_validation = gram_from_states(
        validation_states,
        train_states,
        block_size=config.quantum.block_size,
        clip_values=config.quantum.clip_kernel_values,
    )
    save_json(
        kernel_diagnostics(k_validation, is_training=False).__dict__,
        kernel_dir / "K_validation_diagnostics.json",
    )
    save_array(k_validation, validation_kernel_path)

    LOGGER.info("Generating quantum states for test split")
    test_states = generate_states(test_x, config.quantum)
    save_array(test_states, state_dir / "test_states.npy")
    k_test = gram_from_states(
        test_states,
        train_states,
        block_size=config.quantum.block_size,
        clip_values=config.quantum.clip_kernel_values,
    )
    save_json(kernel_diagnostics(k_test, is_training=False).__dict__, kernel_dir / "K_test_diagnostics.json")
    save_array(k_test, test_kernel_path)
    return k_train, k_validation, k_test


def train_pipeline(config: AppConfig) -> dict[str, Any]:
    """Run the end-to-end training and evaluation pipeline."""
    configure_runtime_threads(config.runtime.omp_num_threads)
    set_global_seed(config.project.seed)
    ensure_dir(config.project.artifact_dir)
    configure_logging(config.project.artifact_dir, config.runtime.verbose)
    save_json(config_to_dict(config), _artifact(config, "resolved_config.json"))

    LOGGER.info("Loading data from %s", config.data.csv_path)
    frame = load_labeled_abstracts(config.data)
    splits = split_dataset(frame, config.data, seed=config.project.seed)
    _save_split_frames(config, splits)

    LOGGER.info("Extracting or loading transformer embeddings")
    train_embeddings = _extract_or_load_embeddings(config, "train", splits.train.texts)
    validation_embeddings = _extract_or_load_embeddings(config, "validation", splits.validation.texts)
    test_embeddings = _extract_or_load_embeddings(config, "test", splits.test.texts)

    LOGGER.info("Fitting or loading compressor")
    compressor_path = _artifact(config, "preprocessing", "compressor.joblib")
    if compressor_path.exists() and not config.runtime.overwrite:
        from qsvc_pipeline.io import load_joblib

        compressor = load_joblib(compressor_path)
    else:
        compressor = fit_compressor(train_embeddings, config.compression, seed=config.project.seed)
        save_joblib(compressor, compressor_path)

    train_x, validation_x, test_x = transform_splits(
        compressor,
        train_embeddings,
        validation_embeddings,
        test_embeddings,
    )
    feature_dir = ensure_dir(_artifact(config, "features"))
    save_array(train_x, feature_dir / "train_reduced_scaled.npy")
    save_array(validation_x, feature_dir / "validation_reduced_scaled.npy")
    save_array(test_x, feature_dir / "test_reduced_scaled.npy")

    LOGGER.info("Building or loading quantum kernels")
    k_train, k_validation, k_test = _build_or_load_kernels(config, train_x, validation_x, test_x)

    LOGGER.info("Fitting precomputed-kernel SVC")
    fitted = fit_precomputed_svc(k_train, splits.train.labels, config.svm)
    save_joblib(fitted, _artifact(config, "model", "qsvc.joblib"))

    validation_scores = fitted.decision_function(k_validation)
    test_scores = fitted.decision_function(k_test)
    save_array(validation_scores, _artifact(config, "scores", "validation_scores.npy"))
    save_array(test_scores, _artifact(config, "scores", "test_scores.npy"))

    threshold = find_threshold_for_target_recall(
        splits.validation.labels,
        validation_scores,
        target_recall=config.threshold.target_recall,
    )
    validation_metrics = classification_metrics_at_threshold(
        splits.validation.labels,
        validation_scores,
        threshold.threshold,
    )
    test_metrics = classification_metrics_at_threshold(
        splits.test.labels,
        test_scores,
        threshold.threshold,
    )

    report: dict[str, Any] = {
        "project": config.project.name,
        "threshold": threshold.__dict__,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "validation_score_summary": summarize_scores(splits.validation.labels, validation_scores),
        "test_score_summary": summarize_scores(splits.test.labels, test_scores),
        "n_train": int(len(splits.train.labels)),
        "n_validation": int(len(splits.validation.labels)),
        "n_test": int(len(splits.test.labels)),
        "support_vector_count": int(len(fitted.support_indices)),
    }

    if config.baselines.enabled:
        LOGGER.info("Fitting classical baselines on compressed features")
        baseline_results = fit_baselines(
            train_x,
            splits.train.labels,
            validation_x,
            splits.validation.labels,
            test_x,
            splits.test.labels,
            model_names=config.baselines.models,
            target_recall=config.threshold.target_recall,
        )
        report["baselines"] = [
            {
                "name": result.name,
                "threshold": result.threshold,
                "validation": result.validation,
                "test": result.test,
            }
            for result in baseline_results
        ]

    save_json(report, _artifact(config, "metrics", "report.json"))
    LOGGER.info("Training complete. Test specificity at target recall threshold: %.4f", test_metrics["specificity"])
    return report


def infer_texts(config: AppConfig, texts: list[str]) -> pd.DataFrame:
    """Run inference for raw abstracts using a completed training artifact directory."""
    from qsvc_pipeline.io import load_joblib, load_json
    from qsvc_pipeline.quantum.kernel import build_cross_kernel_from_cached_states

    configure_runtime_threads(config.runtime.omp_num_threads)
    configure_logging(config.project.artifact_dir, config.runtime.verbose)

    fitted = load_joblib(_artifact(config, "model", "qsvc.joblib"))
    compressor = load_joblib(_artifact(config, "preprocessing", "compressor.joblib"))
    threshold_info = load_json(_artifact(config, "metrics", "report.json"))["threshold"]
    train_states = load_array(_artifact(config, "quantum_states", "train_states.npy"), mmap_mode="r")

    embedding_result = extract_transformer_embeddings(texts, config.transformer)
    features = compressor.transform(embedding_result.embeddings)
    kernel = build_cross_kernel_from_cached_states(features, train_states, config.quantum)
    scores = fitted.decision_function(kernel)
    predictions = (scores >= threshold_info["threshold"]).astype(int)
    return pd.DataFrame(
        {
            "text": texts,
            "score": scores,
            "threshold": threshold_info["threshold"],
            "prediction": predictions,
        }
    )
