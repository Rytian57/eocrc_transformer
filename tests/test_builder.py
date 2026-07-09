import torch, yaml, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.builder import build_model

BASE_CFG = {
    'max_visits': 60,
    'model': {
        'backbone'         : 'eocrc_v4',
        'token_gate'       : 'none',
        'temporal_encoding': 'mixed_radix',
        'symptom_layer'    : 'self_attention',
        'visit_pool'       : 'attention',
        'temporal_pool'    : 'reverse_residual',
        'classifier_head'  : 'mlp',
        'd_model'          : 64,
        'n_heads'          : 4,
        'n_layers'         : 2,
        'dropout'          : 0.1,
        'symptom_heads'    : 2,
        'd_evidence'       : 32,
    }
}

def _forward(model, B=2, T=10, K=8, d_evi=32):
    x   = torch.randint(0, 100, (B, T, K))
    vm  = torch.ones(B, T, dtype=torch.bool)
    dm  = torch.zeros(B, T)
    ps  = torch.zeros(B, T, K)
    pe  = torch.zeros(B, T, K, d_evi)
    return model(x, vm, dm, ps, pe)

def test_pure_transformer_forward():
    m = build_model(BASE_CFG, vocab_size=200)
    out = _forward(m)
    assert out.shape == (2,)

def test_configurable_no_gate():
    cfg = {**BASE_CFG, 'model': {**BASE_CFG['model'], 'backbone': 'configurable'}}
    m   = build_model(cfg, vocab_size=200)
    out = _forward(m)
    assert out.shape == (2,)

def test_different_pooling():
    for pool in ['attention', 'last']:
        cfg = {**BASE_CFG, 'model': {**BASE_CFG['model'],
               'backbone': 'configurable', 'temporal_pool': pool}}
        m   = build_model(cfg, vocab_size=200)
        out = _forward(m)
        assert out.shape == (2,), f"Failed for temporal_pool={pool}"
