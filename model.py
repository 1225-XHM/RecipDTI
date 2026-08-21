from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = mask.unsqueeze(-1).to(x.dtype)
    return (x * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)


def _pair_mask(fragment_mask: torch.Tensor, residue_mask: torch.Tensor) -> torch.Tensor:
    return fragment_mask.bool().unsqueeze(2) & residue_mask.bool().unsqueeze(1)


def _masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    masked = scores.masked_fill(~mask, -1e4)
    weights = torch.softmax(masked, dim=dim)
    weights = weights * mask.to(weights.dtype)
    return weights / weights.sum(dim=dim, keepdim=True).clamp_min(1e-12)


def _validate_inputs(
    fragments: torch.Tensor,
    residues: torch.Tensor,
    fragment_mask: torch.Tensor,
    residue_mask: torch.Tensor,
) -> None:
    if fragments.ndim != 3:
        raise ValueError("fragment features must have shape [batch, fragments, channels]")
    if residues.ndim != 3:
        raise ValueError("residue features must have shape [batch, residues, channels]")
    if fragment_mask.shape != fragments.shape[:2]:
        raise ValueError("fragment mask does not match fragment features")
    if residue_mask.shape != residues.shape[:2]:
        raise ValueError("residue mask does not match residue features")
    if fragments.shape[0] != residues.shape[0]:
        raise ValueError("fragment and residue batch sizes are different")
    if fragments.shape[-1] != residues.shape[-1]:
        raise ValueError("fragment and residue hidden dimensions are different")


class ContextGate(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.fragment_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.residue_gate = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(
        self,
        fragment_context: torch.Tensor,
        residue_context: torch.Tensor,
        fragment_mask: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cf = _masked_mean(fragment_context, fragment_mask)
        cr = _masked_mean(residue_context, residue_mask)
        gf = torch.sigmoid(self.fragment_gate(torch.cat([cf, cr], dim=-1))).unsqueeze(1)
        gr = torch.sigmoid(self.residue_gate(torch.cat([cr, cf], dim=-1))).unsqueeze(1)
        return gf, gr


class CalibrationLayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        source: torch.Tensor,
        context: torch.Tensor,
        gate: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        delta = self.dropout(self.projection(context * gate))
        out = self.norm(source + delta)
        return out * mask.unsqueeze(-1).to(out.dtype)


class FragmentResidueCrossAttention(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.fragment_norm = nn.LayerNorm(hidden_dim)
        self.residue_norm = nn.LayerNorm(hidden_dim)
        self.context_gate = ContextGate(hidden_dim)
        self.fragment_calibration = CalibrationLayer(hidden_dim, dropout)
        self.residue_calibration = CalibrationLayer(hidden_dim, dropout)

    def forward(
        self,
        fragments: torch.Tensor,
        residues: torch.Tensor,
        fragment_mask: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        _validate_inputs(fragments, residues, fragment_mask, residue_mask)
        fragment_mask = fragment_mask.bool()
        residue_mask = residue_mask.bool()
        xf = F.normalize(self.fragment_norm(fragments), p=2, dim=-1)
        xr = F.normalize(self.residue_norm(residues), p=2, dim=-1)
        affinity = torch.matmul(xf, xr.transpose(1, 2))
        mask = _pair_mask(fragment_mask, residue_mask)
        af = _masked_softmax(affinity, mask, dim=-1)
        ar_mask = mask.transpose(1, 2)
        ar = _masked_softmax(affinity.transpose(1, 2), ar_mask, dim=-1)
        hf = torch.matmul(af, xr)
        hr = torch.matmul(ar, xf)
        gf, gr = self.context_gate(hf, hr, fragment_mask, residue_mask)
        of = self.fragment_calibration(fragments, hf, gf, fragment_mask)
        or_ = self.residue_calibration(residues, hr, gr, residue_mask)
        return {
            "fragment_features": of,
            "residue_features": or_,
            "affinity": affinity,
            "fragment_attention": af,
            "residue_attention": ar,
        }


class SelectiveAffinityFusion(nn.Module):
    def __init__(self, hidden_dim: int, selected_pairs: int, dropout: float) -> None:
        super().__init__()
        if selected_pairs < 1:
            raise ValueError("selected_pairs must be positive")
        self.selected_pairs = selected_pairs
        self.projection = nn.Linear(hidden_dim * 3, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _global_pool(
        features: torch.Tensor,
        scores: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        weights = torch.sigmoid(scores) * mask.to(scores.dtype)
        numerator = (features * weights.unsqueeze(-1)).sum(dim=1)
        denominator = weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return numerator / denominator

    def _local_pool(
        self,
        fragments: torch.Tensor,
        residues: torch.Tensor,
        raw_affinity: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, hidden_dim = fragments.shape
        residue_count = residues.shape[1]
        outputs = []
        for index in range(batch_size):
            valid = mask[index].reshape(-1)
            valid_indices = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            if valid_indices.numel() == 0:
                outputs.append(torch.zeros(hidden_dim, dtype=fragments.dtype, device=fragments.device))
                continue
            scores = raw_affinity[index].reshape(-1)[valid_indices]
            k = min(self.selected_pairs, int(valid_indices.numel()))
            values, order = torch.topk(scores, k=k, largest=True, sorted=False)
            pair_indices = valid_indices[order]
            fragment_indices = torch.div(pair_indices, residue_count, rounding_mode="floor")
            residue_indices = pair_indices % residue_count
            interactions = fragments[index, fragment_indices] * residues[index, residue_indices]
            weights = torch.softmax(values, dim=0).unsqueeze(-1)
            outputs.append((interactions * weights).sum(dim=0))
        return torch.stack(outputs, dim=0)

    def forward(
        self,
        fragments: torch.Tensor,
        residues: torch.Tensor,
        fragment_mask: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        _validate_inputs(fragments, residues, fragment_mask, residue_mask)
        fragment_mask = fragment_mask.bool()
        residue_mask = residue_mask.bool()
        mask = _pair_mask(fragment_mask, residue_mask)
        of = F.normalize(fragments, p=2, dim=-1)
        or_ = F.normalize(residues, p=2, dim=-1)
        raw = torch.matmul(of, or_.transpose(1, 2))
        masked = raw.masked_fill(~mask, float("-inf"))
        fragment_scores = masked.max(dim=2).values
        residue_scores = masked.max(dim=1).values
        fragment_scores = torch.where(fragment_mask, fragment_scores, torch.full_like(fragment_scores, -50.0))
        residue_scores = torch.where(residue_mask, residue_scores, torch.full_like(residue_scores, -50.0))
        zgf = self._global_pool(fragments, fragment_scores, fragment_mask)
        zgr = self._global_pool(residues, residue_scores, residue_mask)
        zl = self._local_pool(fragments, residues, raw, mask)
        z = torch.cat([zgf, zgr, zl], dim=-1)
        z = self.dropout(self.activation(self.norm(self.projection(z))))
        return {
            "representation": z,
            "raw_affinity": raw,
            "global_fragment": zgf,
            "global_residue": zgr,
            "local_representation": zl,
        }


class PredictionHead(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


@dataclass(frozen=True)
class RecipDTIOptions:
    interaction: str = "frca"
    fusion: str = "saf"


class RecipDTI(nn.Module):
    def __init__(
        self,
        fragment_dim: int,
        residue_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.10,
        selected_pairs: int = 16,
        interaction: str = "frca",
        fusion: str = "saf",
    ) -> None:
        super().__init__()
        self.fragment_dim = int(fragment_dim)
        self.residue_dim = int(residue_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.selected_pairs = int(selected_pairs)
        self.options = RecipDTIOptions(interaction=interaction, fusion=fusion)
        self.fragment_projector = nn.Linear(self.fragment_dim, self.hidden_dim)
        self.residue_projector = nn.Linear(self.residue_dim, self.hidden_dim)
        self.interaction = self._build_interaction(interaction)
        self.fusion = self._build_fusion(fusion)
        self.classifier = PredictionHead(self.hidden_dim, self.dropout)

    def _build_interaction(self, name: str) -> nn.Module:
        key = name.lower().replace("-", "_")
        if key == "frca":
            return FragmentResidueCrossAttention(self.hidden_dim, self.dropout)
        if key in {"co_attention", "coattention"}:
            from attention import StandardCoAttention
            return StandardCoAttention(self.hidden_dim, self.dropout)
        if key in {"none", "identity", "w_o_frca", "wo_frca"}:
            from attention import IdentityInteraction
            return IdentityInteraction()
        raise ValueError(f"unknown interaction module: {name}")

    def _build_fusion(self, name: str) -> nn.Module:
        key = name.lower().replace("-", "_")
        if key == "saf":
            return SelectiveAffinityFusion(self.hidden_dim, self.selected_pairs, self.dropout)
        if key == "gmu":
            from fusion import GatedMultimodalFusion
            return GatedMultimodalFusion(self.hidden_dim, self.dropout)
        if key in {"mean", "concat", "none", "w_o_saf", "wo_saf"}:
            from fusion import MeanFusion
            return MeanFusion(self.hidden_dim, self.dropout)
        raise ValueError(f"unknown fusion module: {name}")

    def forward(
        self,
        fragment_features: torch.Tensor,
        residue_features: torch.Tensor,
        fragment_mask: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if fragment_features.shape[-1] != self.fragment_dim:
            raise ValueError("unexpected fragment feature dimension")
        if residue_features.shape[-1] != self.residue_dim:
            raise ValueError("unexpected residue feature dimension")
        fragments = self.fragment_projector(fragment_features)
        residues = self.residue_projector(residue_features)
        fragments = fragments * fragment_mask.unsqueeze(-1).to(fragments.dtype)
        residues = residues * residue_mask.unsqueeze(-1).to(residues.dtype)
        interaction_output = self.interaction(fragments, residues, fragment_mask, residue_mask)
        fusion_output = self.fusion(
            interaction_output["fragment_features"],
            interaction_output["residue_features"],
            fragment_mask,
            residue_mask,
        )
        representation = fusion_output["representation"]
        logits = self.classifier(representation)
        return {
            "logits": logits,
            "probability": torch.sigmoid(logits),
            "representation": representation,
            "affinity": interaction_output["affinity"],
            "raw_affinity": fusion_output["raw_affinity"],
            "fragment_attention": interaction_output["fragment_attention"],
            "residue_attention": interaction_output["residue_attention"],
            "global_fragment": fusion_output["global_fragment"],
            "global_residue": fusion_output["global_residue"],
            "local_representation": fusion_output["local_representation"],
        }


def build_model(
    fragment_dim: int,
    residue_dim: int,
    hidden_dim: int = 256,
    dropout: float = 0.10,
    selected_pairs: int = 16,
    variant: str = "recipdti",
) -> RecipDTI:
    key = variant.lower().replace("-", "_")
    if key in {"recipdti", "full", "ours"}:
        return RecipDTI(fragment_dim, residue_dim, hidden_dim, dropout, selected_pairs, "frca", "saf")
    if key in {"w_o_frca", "wo_frca"}:
        return RecipDTI(fragment_dim, residue_dim, hidden_dim, dropout, selected_pairs, "none", "saf")
    if key in {"w_o_saf", "wo_saf"}:
        return RecipDTI(fragment_dim, residue_dim, hidden_dim, dropout, selected_pairs, "frca", "mean")
    if key in {"co_attention", "coattention"}:
        return RecipDTI(fragment_dim, residue_dim, hidden_dim, dropout, selected_pairs, "co_attention", "saf")
    if key == "gmu":
        return RecipDTI(fragment_dim, residue_dim, hidden_dim, dropout, selected_pairs, "frca", "gmu")
    raise ValueError(f"unknown model variant: {variant}")


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
