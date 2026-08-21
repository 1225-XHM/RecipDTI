from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.model_selection import train_test_split

from data import Sample


class EvaluationSetting(str, Enum):
    E1 = "E1"
    E2 = "E2"
    E3 = "E3"
    E4 = "E4"


def validate_split(split: dict[str, list[int]], number_of_samples: int) -> dict[str, list[int]]:
    normalized: dict[str, list[int]] = {}
    for key in ("train", "validation", "test"):
        values = split.get(key)
        if values is None and key == "validation":
            values = split.get("val")
        if values is None:
            raise ValueError(f"Missing split key: {key}")
        normalized[key] = [int(index) for index in values]
    all_indices = normalized["train"] + normalized["validation"] + normalized["test"]
    if len(all_indices) != len(set(all_indices)):
        raise ValueError("The split contains duplicate sample indices across subsets")
    if any(index < 0 or index >= number_of_samples for index in all_indices):
        raise ValueError("The split contains an out-of-range sample index")
    if not normalized["train"] or not normalized["validation"] or not normalized["test"]:
        raise ValueError("Train, validation and test subsets must be non-empty")
    return normalized


def load_split(path: str | Path, samples: Sequence[Sample]) -> dict[str, list[int]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Split file must contain a JSON object")
    return validate_split(raw, len(samples))


def _random_split(samples: Sequence[Sample], seed: int, train_ratio: float, val_ratio: float) -> dict[str, list[int]]:
    indices = np.arange(len(samples))
    labels = np.asarray([sample.label for sample in samples])
    train_idx, remain_idx = train_test_split(
        indices,
        train_size=train_ratio,
        random_state=seed,
        stratify=labels,
    )
    remain_labels = labels[remain_idx]
    val_fraction = val_ratio / (1.0 - train_ratio)
    val_idx, test_idx = train_test_split(
        remain_idx,
        train_size=val_fraction,
        random_state=seed + 1,
        stratify=remain_labels,
    )
    return {
        "train": sorted(train_idx.tolist()),
        "validation": sorted(val_idx.tolist()),
        "test": sorted(test_idx.tolist()),
    }


def _entity_partition(values: Sequence[str], seed: int, train_ratio: float, val_ratio: float) -> tuple[set[str], set[str], set[str]]:
    unique = np.asarray(sorted(set(values)), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n = len(unique)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    train = set(unique[:n_train].tolist())
    validation = set(unique[n_train:n_train + n_val].tolist())
    test = set(unique[n_train + n_val:].tolist())
    return train, validation, test


def _single_entity_split(
    samples: Sequence[Sample],
    field: str,
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> dict[str, list[int]]:
    values = [getattr(sample, field) for sample in samples]
    train_entities, val_entities, test_entities = _entity_partition(values, seed, train_ratio, val_ratio)
    split = {"train": [], "validation": [], "test": []}
    for index, sample in enumerate(samples):
        value = getattr(sample, field)
        if value in train_entities:
            split["train"].append(index)
        elif value in val_entities:
            split["validation"].append(index)
        elif value in test_entities:
            split["test"].append(index)
    return split


def _double_entity_split(
    samples: Sequence[Sample],
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> dict[str, list[int]]:
    drugs = [sample.smiles for sample in samples]
    proteins = [sample.protein for sample in samples]
    d_train, d_val, d_test = _entity_partition(drugs, seed, train_ratio, val_ratio)
    p_train, p_val, p_test = _entity_partition(proteins, seed + 17, train_ratio, val_ratio)
    split = {"train": [], "validation": [], "test": []}
    for index, sample in enumerate(samples):
        if sample.smiles in d_train and sample.protein in p_train:
            split["train"].append(index)
        elif sample.smiles in d_val and sample.protein in p_val:
            split["validation"].append(index)
        elif sample.smiles in d_test and sample.protein in p_test:
            split["test"].append(index)
    return split


def create_split(
    samples: Sequence[Sample],
    setting: EvaluationSetting | str,
    seed: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
) -> dict[str, list[int]]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    value = setting.value if isinstance(setting, EvaluationSetting) else str(setting)
    if value == "E1":
        split = _random_split(samples, seed, train_ratio, val_ratio)
    elif value == "E2":
        split = _single_entity_split(samples, "smiles", seed, train_ratio, val_ratio)
    elif value == "E3":
        split = _single_entity_split(samples, "protein", seed, train_ratio, val_ratio)
    elif value == "E4":
        split = _double_entity_split(samples, seed, train_ratio, val_ratio)
    else:
        raise ValueError(f"Unknown evaluation setting: {value}")
    return validate_split(split, len(samples))


def load_or_create_split(
    path: str | Path | None,
    samples: Sequence[Sample],
    setting: EvaluationSetting | str,
    seed: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
) -> dict[str, list[int]]:
    if path is not None and Path(path).exists():
        return load_split(path, samples)
    return create_split(samples, setting, seed, train_ratio, val_ratio, test_ratio)


def default_split_path(
    project_dir: str | Path,
    dataset: str,
    setting: EvaluationSetting | str,
    seed: int,
) -> Path:
    value = setting.value if isinstance(setting, EvaluationSetting) else str(setting)
    return Path(project_dir) / "splits" / dataset / value / f"seed_{seed}.json"
