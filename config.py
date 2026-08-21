from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SplitConfig:
    train: float = 0.70
    validation: float = 0.10
    test: float = 0.20


@dataclass(frozen=True)
class EncoderConfig:
    molecule_model: str = "ibm-research/MoLFormer-XL-both-10pct"
    protein_model: str = "facebook/esm2_t33_650M_UR50D"
    max_fragment_tokens: int = 128
    max_protein_residues: int = 1000
    fragment_batch_size: int = 64
    protein_batch_size: int = 1
    cache_dtype: str = "float16"


@dataclass(frozen=True)
class ModelConfig:
    hidden_dim: int = 256
    dropout: float = 0.10
    selected_pairs: int = 16


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 1e-4
    optimizer: str = "AdamW"
    num_workers: int = 0
    seeds: tuple[int, ...] = (3407, 3408, 3409, 3410, 3411)


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str = "BindingDB"
    setting: str = "E1"
    project_dir: Path = Path(".")
    split: SplitConfig = SplitConfig()
    encoder: EncoderConfig = EncoderConfig()
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return value


def default_config(
    dataset: str = "BindingDB",
    setting: str = "E1",
    project_dir: str | Path | None = None,
) -> ExperimentConfig:
    root = Path(project_dir) if project_dir is not None else Path(__file__).resolve().parent
    return ExperimentConfig(dataset=dataset, setting=setting, project_dir=root.resolve())


def load_config(
    path: str | Path | None = None,
    dataset: str | None = None,
    setting: str | None = None,
) -> ExperimentConfig:
    if path is None:
        return default_config(dataset or "BindingDB", setting or "E1")
    path = Path(path).expanduser().resolve()
    if not path.exists():
        return default_config(dataset or "BindingDB", setting or "E1", path.parent)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("The configuration root must be a mapping")
    split_raw = _mapping(raw.get("split"), "split")
    encoder_raw = _mapping(raw.get("encoder"), "encoder")
    model_raw = _mapping(raw.get("model"), "model")
    train_raw = _mapping(raw.get("training"), "training")
    split = SplitConfig(
        train=float(split_raw.get("train", 0.70)),
        validation=float(split_raw.get("validation", 0.10)),
        test=float(split_raw.get("test", 0.20)),
    )
    if abs(split.train + split.validation + split.test - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    encoder = EncoderConfig(
        molecule_model=str(encoder_raw.get("molecule", EncoderConfig.molecule_model)),
        protein_model=str(encoder_raw.get("protein", EncoderConfig.protein_model)),
        max_fragment_tokens=int(encoder_raw.get("max_fragment_tokens", 128)),
        max_protein_residues=int(encoder_raw.get("max_protein_residues", 1000)),
        fragment_batch_size=int(encoder_raw.get("fragment_batch_size", 64)),
        protein_batch_size=int(encoder_raw.get("protein_batch_size", 1)),
        cache_dtype=str(encoder_raw.get("cache_dtype", "float16")),
    )
    model = ModelConfig(
        hidden_dim=int(model_raw.get("hidden_dim", 256)),
        dropout=float(model_raw.get("dropout", 0.10)),
        selected_pairs=int(model_raw.get("selected_pairs", 16)),
    )
    train = TrainConfig(
        batch_size=int(train_raw.get("batch_size", 32)),
        epochs=int(train_raw.get("epochs", 100)),
        learning_rate=float(train_raw.get("learning_rate", 1e-4)),
        optimizer=str(train_raw.get("optimizer", "AdamW")),
        num_workers=int(train_raw.get("num_workers", 0)),
        seeds=tuple(int(x) for x in train_raw.get("seeds", [3407, 3408, 3409, 3410, 3411])),
    )
    project_dir = path.parent
    if project_dir.name == "configs":
        project_dir = project_dir.parent
    return ExperimentConfig(
        dataset=str(dataset or raw.get("dataset", "BindingDB")),
        setting=str(setting or raw.get("setting", "E1")),
        project_dir=project_dir,
        split=split,
        encoder=encoder,
        model=model,
        train=train,
    )


def merge_overrides(config: ExperimentConfig, values: dict[str, Any]) -> ExperimentConfig:
    result = config
    for key, value in values.items():
        if value is None:
            continue
        if key == "dataset":
            result = replace(result, dataset=str(value))
        elif key == "setting":
            result = replace(result, setting=str(value))
        elif key.startswith("model."):
            field = key.split(".", 1)[1]
            if not hasattr(result.model, field):
                raise KeyError(key)
            result = replace(result, model=replace(result.model, **{field: value}))
        elif key.startswith("training."):
            field = key.split(".", 1)[1]
            if not hasattr(result.train, field):
                raise KeyError(key)
            result = replace(result, train=replace(result.train, **{field: value}))
        elif key.startswith("encoder."):
            field = key.split(".", 1)[1]
            if not hasattr(result.encoder, field):
                raise KeyError(key)
            result = replace(result, encoder=replace(result.encoder, **{field: value}))
        else:
            raise KeyError(f"Unsupported configuration override: {key}")
    return result
