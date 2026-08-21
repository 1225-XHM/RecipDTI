from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from fragmentation import canonicalize_smiles, stable_key


@dataclass(frozen=True)
class Sample:
    smiles: str
    protein: str
    label: int


def normalize_protein(sequence: str) -> str:
    value = "".join(sequence.split()).upper()
    if not value:
        raise ValueError("Empty protein sequence.")
    return value


def sample_cache_key(sample: Sample) -> str:
    value = canonicalize_smiles(sample.smiles) + "\n" + normalize_protein(sample.protein)
    return stable_key(value)


def _detect_delimiter(path: Path) -> str:
    if path.suffix.lower() == ".csv":
        return ","
    return "\t"


def read_samples(path: str | Path) -> list[Sample]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=_detect_delimiter(path))
        if not reader.fieldnames:
            raise ValueError("Dataset file does not contain a header.")
        names = {name.strip().lower(): name for name in reader.fieldnames}
        required = {"smiles", "protein", "label"}
        if not required.issubset(names):
            raise ValueError("Dataset must contain columns: smiles, protein, label.")
        samples: list[Sample] = []
        for row_number, row in enumerate(reader, start=2):
            smiles = str(row[names["smiles"]]).strip()
            protein = normalize_protein(str(row[names["protein"]]))
            try:
                label = int(float(str(row[names["label"]]).strip()))
            except ValueError as exc:
                raise ValueError(f"Invalid label on row {row_number}.") from exc
            if label not in (0, 1):
                raise ValueError(f"Label must be 0 or 1 on row {row_number}.")
            samples.append(Sample(smiles=smiles, protein=protein, label=label))
    if not samples:
        raise ValueError("No samples were found.")
    return samples


class RecipDTIDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Sample],
        cache_dir: str | Path,
        indices: Sequence[int] | None = None,
    ) -> None:
        self.samples = tuple(samples)
        self.cache_dir = Path(cache_dir)
        self.indices = tuple(range(len(self.samples))) if indices is None else tuple(int(i) for i in indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample_index = self.indices[index]
        sample = self.samples[sample_index]
        cache_path = self.cache_dir / f"{sample_cache_key(sample)}.pt"
        if not cache_path.exists():
            raise FileNotFoundError(f"Feature cache not found: {cache_path}")
        item = torch.load(cache_path, map_location="cpu")
        if not isinstance(item, dict):
            raise ValueError(f"Invalid cache record: {cache_path}")
        fragment_features = item.get("fragment_features")
        residue_features = item.get("residue_features")
        if not isinstance(fragment_features, torch.Tensor) or fragment_features.ndim != 2:
            raise ValueError(f"Invalid fragment features in {cache_path}")
        if not isinstance(residue_features, torch.Tensor) or residue_features.ndim != 2:
            raise ValueError(f"Invalid residue features in {cache_path}")
        return {
            "fragment_features": fragment_features.float(),
            "residue_features": residue_features.float(),
            "label": torch.tensor(float(sample.label), dtype=torch.float32),
            "index": torch.tensor(sample_index, dtype=torch.long),
        }


def collate_batch(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if not batch:
        raise ValueError("Empty batch.")
    fragment_dim = int(batch[0]["fragment_features"].shape[1])
    residue_dim = int(batch[0]["residue_features"].shape[1])
    max_fragments = max(int(item["fragment_features"].shape[0]) for item in batch)
    max_residues = max(int(item["residue_features"].shape[0]) for item in batch)

    fragment_features = torch.zeros(len(batch), max_fragments, fragment_dim, dtype=torch.float32)
    residue_features = torch.zeros(len(batch), max_residues, residue_dim, dtype=torch.float32)
    fragment_mask = torch.zeros(len(batch), max_fragments, dtype=torch.bool)
    residue_mask = torch.zeros(len(batch), max_residues, dtype=torch.bool)
    labels = torch.empty(len(batch), dtype=torch.float32)
    indices = torch.empty(len(batch), dtype=torch.long)

    for i, item in enumerate(batch):
        f = item["fragment_features"]
        r = item["residue_features"]
        if f.shape[1] != fragment_dim or r.shape[1] != residue_dim:
            raise ValueError("Feature dimensions are inconsistent within the batch.")
        fragment_features[i, : f.shape[0]] = f
        residue_features[i, : r.shape[0]] = r
        fragment_mask[i, : f.shape[0]] = True
        residue_mask[i, : r.shape[0]] = True
        labels[i] = item["label"]
        indices[i] = item["index"]

    return {
        "fragment_features": fragment_features,
        "residue_features": residue_features,
        "fragment_mask": fragment_mask,
        "residue_mask": residue_mask,
        "label": labels,
        "index": indices,
    }


def build_loaders(
    samples: Sequence[Sample],
    split: dict[str, list[int]],
    cache_dir: str | Path,
    batch_size: int,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_set = RecipDTIDataset(samples, cache_dir, split["train"])
    val_set = RecipDTIDataset(samples, cache_dir, split["validation"])
    test_set = RecipDTIDataset(samples, cache_dir, split["test"])
    common = dict(batch_size=batch_size, num_workers=num_workers, collate_fn=collate_batch)
    train_loader = DataLoader(train_set, shuffle=True, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)
    return train_loader, val_loader, test_loader
