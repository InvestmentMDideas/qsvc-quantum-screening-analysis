from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from qsvc_pipeline.config import DataConfig


@dataclass(frozen=True)
class DatasetSplit:
    frame: pd.DataFrame
    texts: list[str]
    labels: np.ndarray
    ids: np.ndarray


@dataclass(frozen=True)
class SplitBundle:
    train: DatasetSplit
    validation: DatasetSplit
    test: DatasetSplit


def load_labeled_abstracts(config: DataConfig) -> pd.DataFrame:
    path = Path(config.csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    frame = pd.read_csv(path)
    required = [config.text_column, config.label_column]
    if config.id_column is not None:
        required.append(config.id_column)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")

    frame = frame.dropna(subset=[config.text_column, config.label_column]).copy()
    frame[config.text_column] = frame[config.text_column].astype(str)
    frame[config.label_column] = frame[config.label_column].astype(int)

    if config.id_column is None:
        frame["_row_id"] = np.arange(len(frame)).astype(str)
    return frame.reset_index(drop=True)


def _make_split(frame: pd.DataFrame, config: DataConfig) -> DatasetSplit:
    id_column = config.id_column if config.id_column is not None else "_row_id"
    return DatasetSplit(
        frame=frame.reset_index(drop=True),
        texts=frame[config.text_column].astype(str).tolist(),
        labels=frame[config.label_column].to_numpy(dtype=int),
        ids=frame[id_column].to_numpy(),
    )


def split_dataset(frame: pd.DataFrame, config: DataConfig, seed: int) -> SplitBundle:
    """Create train, validation, and test splits with optional stratification."""
    stratify = frame[config.label_column] if config.stratify else None
    train_val, test = train_test_split(
        frame,
        test_size=config.test_size,
        random_state=seed,
        stratify=stratify,
    )

    validation_fraction_of_train_val = config.validation_size / (1.0 - config.test_size)
    stratify_train_val = train_val[config.label_column] if config.stratify else None
    train, validation = train_test_split(
        train_val,
        test_size=validation_fraction_of_train_val,
        random_state=seed,
        stratify=stratify_train_val,
    )

    return SplitBundle(
        train=_make_split(train, config),
        validation=_make_split(validation, config),
        test=_make_split(test, config),
    )
