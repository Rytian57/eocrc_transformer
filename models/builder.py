"""
Build any model configuration from a config dict.

Usage:
    from models.builder import build_model
    model = build_model(config, vocab_size=len(vocab))
"""

import importlib
import torch.nn as nn
from typing import Dict, Any

from models.registry  import registry
import models.components   # registers all built-ins


class ConfigurableEOCRCModel(nn.Module):
    """Every component set by config — for ablation experiments."""

    def __init__(self, vocab_size: int, config: Dict[str, Any]):
        super().__init__()
        mc = config['model']
        d  = mc['d_model']
        de = mc.get('d_evidence', 768)

        self.token_emb     = nn.Embedding(vocab_size, d, padding_idx=0)
        self.token_gate    = registry.build('token_gate', mc['token_gate'],
                                             d_model=d, d_evidence=de)
        self.temporal_enc  = registry.build('temporal_encoding',
                                             mc['temporal_encoding'], d_model=d)
        self.symptom_layer = registry.build('symptom_layer', mc['symptom_layer'],
                                             d_model=d,
                                             n_heads=mc.get('symptom_heads', 4),
                                             dropout=mc.get('dropout', 0.1))
        self.visit_pool    = registry.build('visit_pool', mc['visit_pool'],
                                             d_model=d)
        enc = nn.TransformerEncoderLayer(
            d_model=d, nhead=mc['n_heads'],
            dropout=mc.get('dropout', 0.1), batch_first=True)
        self.encoder       = nn.TransformerEncoder(enc, num_layers=mc['n_layers'])
        self.temporal_pool = registry.build('temporal_pool', mc['temporal_pool'],
                                             d_model=d)
        self.head          = registry.build('classifier_head',
                                             mc['classifier_head'],
                                             d_model=d,
                                             dropout=mc.get('dropout', 0.1))
        print('Configurable model:')
        for k in ['temporal_encoding', 'token_gate', 'symptom_layer',
                  'visit_pool', 'temporal_pool', 'classifier_head']:
            print(f'  {k:22s}: {mc[k]}')

    def forward(self, x, visit_mask, days_matrix,
                prior_scalar=None, prior_evidence=None,
                return_attn=False):
        import torch
        B, T, K    = x.shape
        token_mask = (x != 0)
        tok = self.token_emb(x)

        # Gate — handles IdentityGate (no args) and real gates
        if prior_scalar is not None and prior_evidence is not None:
            tok = self.token_gate(
                tok,
                prior_scalar.unsqueeze(-1).to(tok.device),
                prior_evidence.to(tok.device))
        else:
            tok = self.token_gate(tok)

        if return_attn:
            tok, sym_attn = self.symptom_layer(
                tok, token_mask, return_symptom_attn=True)
            z, tok_alpha  = self.visit_pool(
                tok, token_mask=token_mask, return_attn=True)
        else:
            tok = self.symptom_layer(tok, token_mask)
            z   = self.visit_pool(tok, token_mask=token_mask)

        z      = z + self.temporal_enc(days_matrix.to(x.device))
        h      = self.encoder(z, src_key_padding_mask=~visit_mask)

        if return_attn:
            pool_out = self.temporal_pool(h, visit_mask=visit_mask,
                                           return_attn=True)
            pooled   = pool_out[0]
            attn_out = pool_out[1:]
        else:
            pooled = self.temporal_pool(h, visit_mask=visit_mask)

        logit = self.head(pooled)

        if return_attn:
            return (logit, tok_alpha) + attn_out + (sym_attn,)
        return logit


def build_model(config: Dict[str, Any], vocab_size: int) -> nn.Module:
    """
    Build a model from config dict.
    Handles both 'eocrc_v4' shortcut and fully configurable mode.
    """
    # Register any external modules declared in config
    for ext in config.get('external_modules', []):
        mod = importlib.import_module(ext['module'])
        fn  = f"register_{ext['name']}_components"
        if hasattr(mod, fn):
            getattr(mod, fn)()

    backbone      = config['model'].get('backbone', 'configurable')
    use_epi_prior = config['model'].get('token_gate', 'none') != 'none'

    if backbone == 'eocrc_v4':
        from models.transformer import EOCRCTrajTransformerV4
        mc = config['model']
        return EOCRCTrajTransformerV4(
            vocab_size    = vocab_size,
            d_model       = mc['d_model'],
            n_heads       = mc['n_heads'],
            n_layers      = mc['n_layers'],
            dropout       = mc.get('dropout', 0.1),
            max_visits    = config.get('max_visits', 60),
            symptom_heads = mc.get('symptom_heads', 4),
            d_evidence    = mc.get('d_evidence', 768),
            use_epi_prior = use_epi_prior,
        )
    else:
        return ConfigurableEOCRCModel(vocab_size, config)
