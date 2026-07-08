"""Unit tests for attention modules."""

import torch
import pytest
from models.attention import (VisitAttnPool, TemporalAttnPool,
                               ReverseResidualAttnPool,
                               SymptomInteractionLayer)


# ── VisitAttnPool ─────────────────────────────────────────────────────────────

def test_visitattnpool_output_shape():
    pool = VisitAttnPool(d_model=64)
    emb  = torch.randn(2, 10, 8, 64)
    mask = torch.ones(2, 10, 8, dtype=torch.bool)
    z    = pool(emb, token_mask=mask)
    assert z.shape == (2, 10, 64)


def test_visitattnpool_return_attn():
    pool = VisitAttnPool(d_model=64)
    emb  = torch.randn(2, 10, 8, 64)
    mask = torch.ones(2, 10, 8, dtype=torch.bool)
    z, alpha = pool(emb, token_mask=mask, return_attn=True)
    assert alpha.shape == (2, 10, 8)
    assert torch.allclose(alpha.sum(-1),
                          torch.ones(2, 10), atol=1e-5)


# ── TemporalAttnPool ──────────────────────────────────────────────────────────

def test_temporalattnpool_output_shape():
    pool = TemporalAttnPool(d_model=64)
    emb  = torch.randn(2, 10, 64)
    mask = torch.ones(2, 10, dtype=torch.bool)
    out  = pool(emb, visit_mask=mask)
    assert out.shape == (2, 64)


# ── ReverseResidualAttnPool ───────────────────────────────────────────────────

def test_reverseresiduaattnpool_output_shape():
    pool   = ReverseResidualAttnPool(d_model=64)
    emb    = torch.randn(2, 10, 64)
    mask   = torch.ones(2, 10, dtype=torch.bool)
    pooled = pool(emb, visit_mask=mask)
    assert pooled.shape == (2, 64)


def test_reverseresiduaattnpool_return_attn():
    pool            = ReverseResidualAttnPool(d_model=64)
    emb             = torch.randn(2, 10, 64)
    mask            = torch.ones(2, 10, dtype=torch.bool)
    pooled, b1, b2  = pool(emb, visit_mask=mask, return_attn=True)
    assert b1.shape == (2, 10)
    assert b2.shape == (2, 10)
    # Forward attention should sum to 1
    assert torch.allclose(b1.sum(-1), torch.ones(2), atol=1e-5)
    # Reverse and forward should differ (they attend to different visits)
    assert not torch.allclose(b1, b2, atol=1e-3), \
        "Forward and reverse attention should focus on different visits"


def test_reverseresiduattnpool_alpha_learnable():
    pool = ReverseResidualAttnPool(d_model=64)
    assert pool.alpha.requires_grad


# ── SymptomInteractionLayer ───────────────────────────────────────────────────

def test_symptominteractionlayer_output_shape():
    layer = SymptomInteractionLayer(d_model=64, n_heads=4)
    emb   = torch.randn(2, 10, 8, 64)
    mask  = torch.ones(2, 10, 8, dtype=torch.bool)
    out   = layer(emb, mask)
    assert out.shape == (2, 10, 8, 64)


def test_symptominteractionlayer_return_attn():
    layer      = SymptomInteractionLayer(d_model=64, n_heads=4)
    emb        = torch.randn(2, 5, 6, 64)
    mask       = torch.ones(2, 5, 6, dtype=torch.bool)
    out, attn  = layer(emb, mask, return_symptom_attn=True)
    # attn shape: (B*T, K, K) = (10, 6, 6)
    assert attn.shape == (10, 6, 6)
