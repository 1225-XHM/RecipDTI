from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import torch
from rdkit import Chem
from rdkit.Chem import BRICS
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm


def stable_key(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonicalize_smiles(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


@lru_cache(maxsize=200000)
def brics_fragments(smiles: str) -> tuple[str, ...]:
    canonical = canonicalize_smiles(smiles)
    molecule = Chem.MolFromSmiles(canonical)
    fragments = sorted(BRICS.BRICSDecompose(molecule, returnMols=False))
    if not fragments:
        return (canonical,)
    clean = []
    for fragment in fragments:
        mol = Chem.MolFromSmiles(fragment)
        if mol is None:
            continue
        clean.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
    return tuple(clean) if clean else (canonical,)


def _transformers():
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ImportError("transformers is required for pretrained feature extraction") from exc
    return AutoTokenizer, AutoModel


def _model_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _cache_dtype(name: str) -> torch.dtype:
    value = name.lower()
    if value in {"float16", "fp16", "half"}:
        return torch.float16
    if value in {"float32", "fp32", "float"}:
        return torch.float32
    if value in {"bfloat16", "bf16"}:
        return torch.bfloat16
    raise ValueError(f"unsupported cache dtype: {name}")


def _mean_pool_tokens(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    weights = attention_mask.unsqueeze(-1).to(hidden.dtype)
    numerator = (hidden * weights).sum(dim=1)
    denominator = weights.sum(dim=1).clamp_min(1.0)
    return numerator / denominator


def _remove_special_tokens(
    hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    special_tokens_mask: torch.Tensor,
) -> list[torch.Tensor]:
    outputs = []
    valid = attention_mask.bool() & ~special_tokens_mask.bool()
    for index in range(hidden.shape[0]):
        outputs.append(hidden[index][valid[index]])
    return outputs


@dataclass(frozen=True)
class EncoderSettings:
    molecule_model: str = "ibm-research/MoLFormer-XL-both-10pct"
    protein_model: str = "facebook/esm2_t33_650M_UR50D"
    max_fragment_tokens: int = 128
    max_protein_residues: int = 1000
    fragment_batch_size: int = 64
    protein_batch_size: int = 1
    cache_dtype: str = "float16"


class MoLFormerFragmentEncoder:
    def __init__(
        self,
        model_name: str,
        device: str | torch.device | None = None,
        max_tokens: int = 128,
        batch_size: int = 64,
    ) -> None:
        AutoTokenizer, AutoModel = _transformers()
        self.model_name = model_name
        self.device = _resolve_device(device)
        self.max_tokens = int(max_tokens)
        self.batch_size = int(batch_size)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()

    @property
    def output_dim(self) -> int:
        for name in ("hidden_size", "d_model", "n_embd"):
            if hasattr(self.model.config, name):
                return int(getattr(self.model.config, name))
        raise AttributeError("unable to infer molecular encoder output dimension")

    @torch.inference_mode()
    def encode_fragments(self, fragments: Sequence[str]) -> torch.Tensor:
        if not fragments:
            raise ValueError("at least one fragment is required")
        outputs = []
        for start in range(0, len(fragments), self.batch_size):
            batch = list(fragments[start : start + self.batch_size])
            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_tokens,
                return_tensors="pt",
            )
            tokens = {key: value.to(self.device) for key, value in tokens.items()}
            encoded = self.model(**tokens)
            hidden = encoded.last_hidden_state
            pooled = _mean_pool_tokens(hidden, tokens["attention_mask"])
            outputs.append(pooled.detach().cpu())
        return torch.cat(outputs, dim=0)

    def encode_smiles(self, smiles: str) -> tuple[torch.Tensor, tuple[str, ...]]:
        fragments = brics_fragments(smiles)
        return self.encode_fragments(fragments), fragments


class ESM2ResidueEncoder:
    def __init__(
        self,
        model_name: str,
        device: str | torch.device | None = None,
        max_residues: int = 1000,
        batch_size: int = 1,
    ) -> None:
        AutoTokenizer, AutoModel = _transformers()
        self.model_name = model_name
        self.device = _resolve_device(device)
        self.max_residues = int(max_residues)
        self.batch_size = int(batch_size)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    @property
    def output_dim(self) -> int:
        for name in ("hidden_size", "d_model", "n_embd"):
            if hasattr(self.model.config, name):
                return int(getattr(self.model.config, name))
        raise AttributeError("unable to infer protein encoder output dimension")

    @torch.inference_mode()
    def encode_sequences(self, sequences: Sequence[str]) -> list[torch.Tensor]:
        if not sequences:
            return []
        outputs = []
        for start in range(0, len(sequences), self.batch_size):
            batch = [sequence.strip().upper() for sequence in sequences[start : start + self.batch_size]]
            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_residues + 2,
                return_special_tokens_mask=True,
                return_tensors="pt",
            )
            special_tokens_mask = tokens.pop("special_tokens_mask")
            attention_mask = tokens["attention_mask"]
            model_tokens = {key: value.to(self.device) for key, value in tokens.items()}
            encoded = self.model(**model_tokens)
            hidden = encoded.last_hidden_state.detach().cpu()
            residue_states = _remove_special_tokens(hidden, attention_mask.cpu(), special_tokens_mask)
            outputs.extend(residue_states)
        return outputs

    def encode_sequence(self, sequence: str) -> torch.Tensor:
        values = self.encode_sequences([sequence])
        if not values:
            raise ValueError("empty protein sequence")
        return values[0]


class FeatureCache:
    def __init__(self, root: str | Path, dtype: str = "float16") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.dtype_name = dtype
        self.dtype = _cache_dtype(dtype)

    def path(self, sample_key: str) -> Path:
        return self.root / f"{sample_key}.pt"

    def exists(self, sample_key: str) -> bool:
        return self.path(sample_key).exists()

    def save(
        self,
        sample_key: str,
        fragment_features: torch.Tensor,
        residue_features: torch.Tensor,
        metadata: dict,
    ) -> Path:
        path = self.path(sample_key)
        payload = {
            "fragment_features": fragment_features.detach().cpu().to(self.dtype),
            "residue_features": residue_features.detach().cpu().to(self.dtype),
            "metadata": metadata,
        }
        torch.save(payload, path)
        return path

    def load(self, sample_key: str) -> dict:
        path = self.path(sample_key)
        if not path.exists():
            raise FileNotFoundError(path)
        payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, dict):
            raise ValueError(f"invalid feature cache: {path}")
        if "fragment_features" not in payload or "residue_features" not in payload:
            raise ValueError(f"invalid feature cache: {path}")
        return payload


class RecipDTIFeatureExtractor:
    def __init__(
        self,
        settings: EncoderSettings,
        cache_dir: str | Path,
        device: str | torch.device | None = None,
    ) -> None:
        self.settings = settings
        self.device = _resolve_device(device)
        self.cache = FeatureCache(cache_dir, settings.cache_dtype)
        self._drug_encoder = None
        self._protein_encoder = None

    @property
    def drug_encoder(self) -> MoLFormerFragmentEncoder:
        if self._drug_encoder is None:
            self._drug_encoder = MoLFormerFragmentEncoder(
                self.settings.molecule_model,
                self.device,
                self.settings.max_fragment_tokens,
                self.settings.fragment_batch_size,
            )
        return self._drug_encoder

    @property
    def protein_encoder(self) -> ESM2ResidueEncoder:
        if self._protein_encoder is None:
            self._protein_encoder = ESM2ResidueEncoder(
                self.settings.protein_model,
                self.device,
                self.settings.max_protein_residues,
                self.settings.protein_batch_size,
            )
        return self._protein_encoder

    def sample_key(self, smiles: str, sequence: str) -> str:
        return stable_key(canonicalize_smiles(smiles) + "\n" + "".join(sequence.split()).upper())

    def encode_pair(
        self,
        smiles: str,
        sequence: str,
        sample_id: str = "",
        overwrite: bool = False,
    ) -> Path:
        key = self.sample_key(smiles, sequence)
        if self.cache.exists(key) and not overwrite:
            return self.cache.path(key)
        canonical = canonicalize_smiles(smiles)
        fragment_features, fragments = self.drug_encoder.encode_smiles(canonical)
        residue_features = self.protein_encoder.encode_sequence(sequence)
        metadata = {
            "sample_id": sample_id,
            "sample_key": key,
            "smiles": canonical,
            "sequence_length": len(sequence.strip()),
            "fragments": list(fragments),
            "fragment_count": int(fragment_features.shape[0]),
            "residue_count": int(residue_features.shape[0]),
            "fragment_dim": int(fragment_features.shape[1]),
            "residue_dim": int(residue_features.shape[1]),
            "molecule_model": self.settings.molecule_model,
            "protein_model": self.settings.protein_model,
        }
        return self.cache.save(key, fragment_features, residue_features, metadata)

    def encode_samples(self, samples: Iterable, overwrite: bool = False) -> dict[str, Path]:
        outputs = {}
        rows = list(samples)
        for index, sample in enumerate(tqdm(rows, desc="feature extraction")):
            sample_id = str(getattr(sample, "sample_id", index))
            smiles = str(getattr(sample, "smiles"))
            sequence = str(getattr(sample, "sequence", getattr(sample, "protein")))
            outputs[sample_id] = self.encode_pair(smiles, sequence, sample_id, overwrite)
        return outputs


def infer_cache_dimensions(cache_dir: str | Path) -> tuple[int, int]:
    root = Path(cache_dir)
    files = sorted(root.glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"no cached features found in {root}")
    payload = torch.load(files[0], map_location="cpu")
    fragment_features = payload["fragment_features"]
    residue_features = payload["residue_features"]
    return int(fragment_features.shape[-1]), int(residue_features.shape[-1])


def read_cached_metadata(cache_dir: str | Path) -> list[dict]:
    root = Path(cache_dir)
    values = []
    for path in sorted(root.glob("*.pt")):
        payload = torch.load(path, map_location="cpu")
        metadata = dict(payload.get("metadata", {}))
        metadata["cache_file"] = path.name
        values.append(metadata)
    return values


def write_cache_index(cache_dir: str | Path, path: str | Path | None = None) -> Path:
    root = Path(cache_dir)
    output = Path(path) if path is not None else root / "index.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(read_cached_metadata(root), indent=2), encoding="utf-8")
    return output


def pad_feature_list(features: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    if not features:
        raise ValueError("at least one feature tensor is required")
    lengths = torch.tensor([value.shape[0] for value in features], dtype=torch.long)
    padded = pad_sequence(features, batch_first=True, padding_value=0.0)
    positions = torch.arange(padded.shape[1]).unsqueeze(0)
    mask = positions < lengths.unsqueeze(1)
    return padded, mask
