"""
Epidemiological prior gates.

  EpiPriorGate   : scalar log-OR injection
  EpiPriorGateV2 : scalar log-OR + LLM evidence vector
  IdentityGate   : no-op (pure transformer baseline)
"""

import torch
import torch.nn as nn


class EpiPriorGate(nn.Module):
    """Injects scalar log-OR into token embeddings via a learned gate."""

    def __init__(self, d_model: int, **kwargs):
        super().__init__()
        self.prior_proj = nn.Linear(1, d_model)
        self.gate_proj  = nn.Linear(1, d_model)
        self.norm       = nn.LayerNorm(d_model)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -3.0)

    def forward(self, token_emb, prior_scalar=None, prior_evidence=None):
        prior = prior_scalar
        gate  = torch.sigmoid(self.gate_proj(prior))
        return self.norm(token_emb + gate * self.prior_proj(prior))


class EpiPriorGateV2(nn.Module):
    """
    Enhanced gate: scalar log-OR + LLM clinical evidence vector.
    Both pathways are gated separately then combined.
    """

    def __init__(self, d_model: int, d_evidence: int = 768, **kwargs):
        super().__init__()
        self.scalar_proj   = nn.Linear(1, d_model)
        self.scalar_gate   = nn.Linear(1, d_model)
        self.evidence_proj = nn.Linear(d_evidence, d_model)
        self.evidence_gate = nn.Linear(d_evidence, d_model)
        self.combine       = nn.Linear(d_model * 2, d_model)
        self.norm          = nn.LayerNorm(d_model)
        for gate in [self.scalar_gate, self.evidence_gate]:
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -3.0)

    def forward(self, token_emb, prior_scalar=None, prior_evidence=None):
        s_out = (torch.sigmoid(self.scalar_gate(prior_scalar))
                 * self.scalar_proj(prior_scalar))
        e_out = (torch.sigmoid(self.evidence_gate(prior_evidence))
                 * self.evidence_proj(prior_evidence))
        return self.norm(token_emb + self.combine(
            torch.cat([s_out, e_out], dim=-1)))


class IdentityGate(nn.Module):
    """
    No-op gate — passes token embeddings through unchanged.
    Use when token_gate: 'none' in config (pure transformer baseline).
    """

    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, token_emb, prior_scalar=None, prior_evidence=None):
        return token_emb
