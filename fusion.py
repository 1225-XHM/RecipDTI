from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from model import SelectiveAffinityFusion, _masked_mean


class GatedMultimodalFusion(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.fragment_projection = nn.Linear(hidden_dim, hidden_dim)
        self.residue_projection = nn.Linear(hidden_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        fragments: torch.Tensor,
        residues: torch.Tensor,
        fragment_mask: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        vf = torch.tanh(self.fragment_projection(_masked_mean(fragments, fragment_mask.bool())))
        vr = torch.tanh(self.residue_projection(_masked_mean(residues, residue_mask.bool())))
        gate = torch.sigmoid(self.gate(torch.cat([vf, vr], dim=-1)))
        z = gate * vf + (1.0 - gate) * vr
        z = self.output(z)
        raw = torch.matmul(F.normalize(fragments, p=2, dim=-1), F.normalize(residues, p=2, dim=-1).transpose(1, 2))
        return {
            "representation": z,
            "raw_affinity": raw,
            "global_fragment": vf,
            "global_residue": vr,
            "local_representation": torch.zeros_like(vf),
        }


class MeanFusion(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.output = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        fragments: torch.Tensor,
        residues: torch.Tensor,
        fragment_mask: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        vf = _masked_mean(fragments, fragment_mask.bool())
        vr = _masked_mean(residues, residue_mask.bool())
        z = self.output(torch.cat([vf, vr], dim=-1))
        raw = torch.matmul(F.normalize(fragments, p=2, dim=-1), F.normalize(residues, p=2, dim=-1).transpose(1, 2))
        return {
            "representation": z,
            "raw_affinity": raw,
            "global_fragment": vf,
            "global_residue": vr,
            "local_representation": torch.zeros_like(vf),
        }


__all__ = ["SelectiveAffinityFusion", "GatedMultimodalFusion", "MeanFusion"]
