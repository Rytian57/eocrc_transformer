import torch
from models.attention import (VisitAttnPool, TemporalAttnPool,
                               ReverseResidualAttnPool,
                               SymptomInteractionLayer,
                               IdentitySymptomLayer)

def test_visitattnpool():
    p    = VisitAttnPool(64)
    emb  = torch.randn(2, 10, 8, 64)
    mask = torch.ones(2, 10, 8, dtype=torch.bool)
    z, a = p(emb, token_mask=mask, return_attn=True)
    assert z.shape == (2, 10, 64)
    assert a.shape == (2, 10, 8)

def test_temporalattnpool():
    p    = TemporalAttnPool(64)
    emb  = torch.randn(2, 10, 64)
    mask = torch.ones(2, 10, dtype=torch.bool)
    out  = p(emb, visit_mask=mask)
    assert out.shape == (2, 64)

def test_reverse_residual_fwd_rev_differ():
    p    = ReverseResidualAttnPool(64)
    emb  = torch.randn(2, 10, 64)
    mask = torch.ones(2, 10, dtype=torch.bool)
    _, b1, b2 = p(emb, visit_mask=mask, return_attn=True)
    assert not torch.allclose(b1, b2, atol=1e-3)

def test_symptom_interaction_shape():
    l    = SymptomInteractionLayer(64, n_heads=4)
    emb  = torch.randn(2, 5, 6, 64)
    mask = torch.ones(2, 5, 6, dtype=torch.bool)
    out  = l(emb, mask)
    assert out.shape == (2, 5, 6, 64)

def test_identity_symptom_passthrough():
    l    = IdentitySymptomLayer()
    emb  = torch.randn(2, 5, 6, 64)
    mask = torch.ones(2, 5, 6, dtype=torch.bool)
    out  = l(emb, mask)
    assert torch.equal(out, emb)
