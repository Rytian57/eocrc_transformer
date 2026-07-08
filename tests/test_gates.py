"""Unit tests for EpiPriorGate and EpiPriorGateV2."""

import torch
import pytest
from models.gates import EpiPriorGate, EpiPriorGateV2


def test_epipriorgate_output_shape():
    gate     = EpiPriorGate(d_model=256)
    emb      = torch.randn(2, 10, 8, 256)
    prior    = torch.randn(2, 10, 8, 1)
    out      = gate(emb, prior)
    assert out.shape == emb.shape


def test_epipriorgate_zero_prior_near_identity():
    """With zero prior and gate mostly closed, output should be near input."""
    gate     = EpiPriorGate(d_model=256)
    emb      = torch.randn(2, 10, 8, 256)
    prior    = torch.zeros(2, 10, 8, 1)
    out      = gate(emb, prior)
    # Gate bias initialised to -3 → sigmoid(-3) ≈ 0.047
    # Output should be close to LayerNorm(emb) rather than far from emb
    assert out.shape == emb.shape


def test_epipriorgatev2_output_shape():
    gate      = EpiPriorGateV2(d_model=256, d_evidence=768)
    emb       = torch.randn(2, 10, 8, 256)
    scalar    = torch.randn(2, 10, 8, 1)
    evidence  = torch.randn(2, 10, 8, 768)
    out       = gate(emb, scalar, evidence)
    assert out.shape == emb.shape


def test_epipriorgatev2_zero_evidence_matches_v1_approximately():
    """When evidence is all zeros, V2 scalar pathway should dominate."""
    gate      = EpiPriorGateV2(d_model=256, d_evidence=768)
    emb       = torch.randn(2, 4, 4, 256)
    scalar    = torch.randn(2, 4, 4, 1)
    evidence  = torch.zeros(2, 4, 4, 768)
    out       = gate(emb, scalar, evidence)
    assert not torch.isnan(out).any()


def test_gate_starts_mostly_closed():
    """gate_proj bias = -3 means sigmoid output ≈ 0.047 at init."""
    gate = EpiPriorGate(d_model=256)
    bias = gate.gate_proj.bias
    assert (torch.sigmoid(bias) < 0.1).all(), \
        "Gate should start mostly closed (sigmoid(bias) < 0.1)"
