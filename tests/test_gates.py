import torch, pytest
from models.gates import EpiPriorGate, EpiPriorGateV2, IdentityGate

def test_identity_gate_passthrough():
    g   = IdentityGate()
    emb = torch.randn(2, 5, 4, 64)
    assert torch.equal(g(emb), emb)

def test_epipriorgate_shape():
    g   = EpiPriorGate(d_model=64)
    emb = torch.randn(2, 5, 4, 64)
    out = g(emb, prior_scalar=torch.zeros(2, 5, 4, 1))
    assert out.shape == (2, 5, 4, 64)

def test_gate_starts_mostly_closed():
    g = EpiPriorGate(d_model=64)
    assert (torch.sigmoid(g.gate_proj.bias) < 0.1).all()

def test_epipriorgatev2_shape():
    g   = EpiPriorGateV2(d_model=64, d_evidence=128)
    emb = torch.randn(2, 5, 4, 64)
    ps  = torch.zeros(2, 5, 4, 1)
    pe  = torch.zeros(2, 5, 4, 128)
    assert g(emb, ps, pe).shape == (2, 5, 4, 64)
