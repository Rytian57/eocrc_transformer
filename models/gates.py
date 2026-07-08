"""
Epidemiological Prior Gates

EpiPriorGate   : injects scalar log-OR from matched case-control analysis
EpiPriorGateV2 : injects scalar log-OR + LLM clinical evidence vector
"""

import torch
import torch.nn as nn


class EpiPriorGate(nn.Module):
    """
    Injects a scalar epidemiological prior (log-OR) into token embeddings.
    Gate starts mostly closed (zero-initialized) and opens during training
    where the epi evidence genuinely helps.

    Args:
        d_model : transformer hidden size
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.prior_proj = nn.Linear(1, d_model)
        self.gate_proj  = nn.Linear(1, d_model)
        self.norm       = nn.LayerNorm(d_model)

        # Initialize gate mostly closed
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -3.0)

    def forward(self, token_emb: torch.Tensor,
                prior: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_emb : (B, T, K, d_model)
            prior     : (B, T, K, 1)  log-OR scalar
        Returns:
            (B, T, K, d_model) modulated embeddings
        """
        gate = torch.sigmoid(self.gate_proj(prior))
        return self.norm(token_emb + gate * self.prior_proj(prior))


class EpiPriorGateV2(nn.Module):
    """
    Enhanced gate that receives BOTH a scalar log-OR AND a rich
    LLM clinical evidence vector encoding the clinical meaning of
    each phenotype's epidemiological signal.

    Pathway 1: scalar log-OR  (how strong is the epi signal?)
    Pathway 2: LLM evidence   (what does this signal mean clinically?)

    Args:
        d_model    : transformer hidden size
        d_evidence : LLM embedding size (default 768 for SapBERT)
    """

    def __init__(self, d_model: int, d_evidence: int = 768):
        super().__init__()
        self.d_model    = d_model
        self.d_evidence = d_evidence

        # Scalar pathway
        self.scalar_proj = nn.Linear(1, d_model)
        self.scalar_gate = nn.Linear(1, d_model)

        # LLM evidence pathway
        self.evidence_proj = nn.Linear(d_evidence, d_model)
        self.evidence_gate = nn.Linear(d_evidence, d_model)

        # Combine both pathways
        self.combine = nn.Linear(d_model * 2, d_model)
        self.norm    = nn.LayerNorm(d_model)

        # Initialize all gates mostly closed
        for gate in [self.scalar_gate, self.evidence_gate]:
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -3.0)

    def forward(self, token_emb: torch.Tensor,
                prior_scalar: torch.Tensor,
                prior_evidence: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_emb      : (B, T, K, d_model)
            prior_scalar   : (B, T, K, 1)          log-OR scalar
            prior_evidence : (B, T, K, d_evidence)  LLM evidence embedding
        Returns:
            (B, T, K, d_model) modulated embeddings
        """
        scalar_out   = (torch.sigmoid(self.scalar_gate(prior_scalar))
                        * self.scalar_proj(prior_scalar))

        evidence_out = (torch.sigmoid(self.evidence_gate(prior_evidence))
                        * self.evidence_proj(prior_evidence))

        combined = self.combine(
            torch.cat([scalar_out, evidence_out], dim=-1)
        )
        return self.norm(token_emb + combined)


class IdentityGate(nn.Module):
    """No-op gate — passes token embeddings through unchanged.
    Used when token_gate: 'none' in config (baseline with no epi prior)."""
    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, token_emb, prior_scalar=None, prior_evidence=None):
        return token_emb
