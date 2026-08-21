from __future__ import annotations

import torch
from torch import nn

from model import _masked_softmax, _pair_mask, _validate_inputs


class StandardCoAttention(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.fragment_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.fragment_value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.residue_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.residue_value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.fragment_norm = nn.LayerNorm(hidden_dim)
        self.residue_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = hidden_dim ** -0.5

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
        qf = self.fragment_query(fragments)
        qr = self.residue_query(residues)
        vf = self.fragment_value(fragments)
        vr = self.residue_value(residues)
        affinity = torch.matmul(qf, qr.transpose(1, 2)) * self.scale
        mask = _pair_mask(fragment_mask, residue_mask)
        af = _masked_softmax(affinity, mask, dim=-1)
        ar = _masked_softmax(affinity.transpose(1, 2), mask.transpose(1, 2), dim=-1)
        hf = torch.matmul(af, vr)
        hr = torch.matmul(ar, vf)
        of = self.fragment_norm(fragments + self.dropout(hf))
        or_ = self.residue_norm(residues + self.dropout(hr))
        of = of * fragment_mask.unsqueeze(-1).to(of.dtype)
        or_ = or_ * residue_mask.unsqueeze(-1).to(or_.dtype)
        return {
            "fragment_features": of,
            "residue_features": or_,
            "affinity": affinity,
            "fragment_attention": af,
            "residue_attention": ar,
        }


class IdentityInteraction(nn.Module):
    def forward(
        self,
        fragments: torch.Tensor,
        residues: torch.Tensor,
        fragment_mask: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        _validate_inputs(fragments, residues, fragment_mask, residue_mask)
        xf = torch.nn.functional.normalize(fragments, p=2, dim=-1)
        xr = torch.nn.functional.normalize(residues, p=2, dim=-1)
        affinity = torch.matmul(xf, xr.transpose(1, 2))
        mask = _pair_mask(fragment_mask.bool(), residue_mask.bool())
        af = _masked_softmax(affinity, mask, dim=-1)
        ar = _masked_softmax(affinity.transpose(1, 2), mask.transpose(1, 2), dim=-1)
        return {
            "fragment_features": fragments,
            "residue_features": residues,
            "affinity": affinity,
            "fragment_attention": af,
            "residue_attention": ar,
        }


from model import ContextGate, FragmentResidueCrossAttention

__all__ = [
    "ContextGate",
    "FragmentResidueCrossAttention",
    "StandardCoAttention",
    "IdentityInteraction",
]
