"""
EOCRCTrajTransformerV4 — fixed full model.
Works for both case-control mode and full-EHR mode.
"""

import torch
import torch.nn as nn

from .encodings import MixedRadixTemporalEncoding
from .gates     import EpiPriorGateV2, IdentityGate
from .attention import (VisitAttnPool, ReverseResidualAttnPool,
                        SymptomInteractionLayer)


class EOCRCTrajTransformerV4(nn.Module):
    """
    Hierarchical reverse-attention transformer for EHR trajectory modeling.

    Supports two modes:
      - Case-control  : binary BCE loss, labels are 0/1
      - Full EHR      : same architecture, any label scheme

    The gate is bypassed (IdentityGate) when use_epi_prior=False,
    making this a pure transformer with no clinical prior injection.
    """

    def __init__(self,
                 vocab_size    : int,
                 d_model       : int   = 256,
                 n_heads       : int   = 8,
                 n_layers      : int   = 4,
                 dropout       : float = 0.1,
                 max_visits    : int   = 60,
                 symptom_heads : int   = 4,
                 d_evidence    : int   = 768,
                 use_epi_prior : bool  = True):
        super().__init__()

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)

        # Gate: real or identity depending on use_epi_prior
        if use_epi_prior:
            self.epi_gate = EpiPriorGateV2(d_model, d_evidence=d_evidence)
        else:
            self.epi_gate = IdentityGate()

        self.symptom_interaction = SymptomInteractionLayer(
            d_model, n_heads=symptom_heads, dropout=dropout)
        self.visit_pool   = VisitAttnPool(d_model)
        self.temporal_enc = MixedRadixTemporalEncoding(d_model)

        enc_layer    = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        self.temporal_pool = ReverseResidualAttnPool(d_model)

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x, visit_mask, days_matrix,
                prior_scalar=None, prior_evidence=None,
                return_attn=False):
        """
        Args:
            x              : (B, T, K) token IDs
            visit_mask     : (B, T)    True for real visits
            days_matrix    : (B, T)    days_to_index per visit
            prior_scalar   : (B, T, K) log-OR per token  [optional]
            prior_evidence : (B, T, K, d_evidence)       [optional]
            return_attn    : bool

        Returns:
            logit : (B,)
            + attention tensors if return_attn=True
        """
        B, T, K    = x.shape
        token_mask = (x != 0)
        tok = self.token_emb(x)                               # (B,T,K,d)

        # Gate — no-op if use_epi_prior=False or tensors are None
        if prior_scalar is not None and prior_evidence is not None:
            tok = self.epi_gate(
                tok,
                prior_scalar.unsqueeze(-1).to(tok.device),
                prior_evidence.to(tok.device))
        else:
            tok = self.epi_gate(tok)

        # Symptom interaction
        if return_attn:
            tok, sym_attn  = self.symptom_interaction(
                tok, token_mask, return_symptom_attn=True)
            z, tok_alpha   = self.visit_pool(
                tok, token_mask=token_mask, return_attn=True)
        else:
            tok = self.symptom_interaction(tok, token_mask)
            z   = self.visit_pool(tok, token_mask=token_mask)

        # Temporal encoding + transformer encoder
        z = z + self.temporal_enc(days_matrix.to(x.device))
        h = self.encoder(z, src_key_padding_mask=~visit_mask)

        # Reverse residual temporal pooling
        if return_attn:
            pooled, beta_fwd, beta_rev = self.temporal_pool(
                h, visit_mask=visit_mask, return_attn=True)
        else:
            pooled = self.temporal_pool(h, visit_mask=visit_mask)

        logit = self.head(pooled).squeeze(-1)

        if return_attn:
            return logit, tok_alpha, beta_fwd, beta_rev, sym_attn
        return logit
