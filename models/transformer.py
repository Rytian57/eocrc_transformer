"""
EOCRCTrajTransformerV4
Full model integrating all novel components.
"""

import torch
import torch.nn as nn

from .encodings import MixedRadixTemporalEncoding
from .gates     import EpiPriorGateV2
from .attention import (VisitAttnPool, ReverseResidualAttnPool,
                        SymptomInteractionLayer)


class EOCRCTrajTransformerV4(nn.Module):
    """
    EOCRC Pre-Diagnostic Trajectory Transformer V4.

    Novel components vs prior EHR transformers (e.g. BEHRT, Med-BERT):
      1. Hierarchical two-level attention: token-within-visit pooling
         (VisitAttnPool) → visit-across-time pooling
         (ReverseResidualAttnPool)
      2. EpiPriorGateV2: injects scalar log-OR + LLM clinical evidence
         vector from matched case-control epidemiological analysis
      3. MixedRadixTemporalEncoding: encodes days_to_index at four
         simultaneous temporal granularities (log, annual, monthly, weekly)
      4. SymptomInteractionLayer: within-visit symptom co-attention
         treating symptoms as interacting agents
      5. ReverseResidualAttnPool: two-pass reverse attention recovering
         subtle prodromal signals suppressed by strong alarm features

    Args:
        vocab_size    : number of unique ICD tokens
        d_model       : transformer hidden size (must be divisible by 4)
        n_heads       : number of attention heads in main encoder
        n_layers      : number of transformer encoder layers
        dropout       : dropout rate
        max_visits    : maximum visits per patient (sequence length)
        symptom_heads : attention heads in SymptomInteractionLayer
        d_evidence    : LLM evidence embedding size (768 for SapBERT)
    """

    def __init__(self,
                 vocab_size    : int,
                 d_model       : int   = 256,
                 n_heads       : int   = 8,
                 n_layers      : int   = 4,
                 dropout       : float = 0.1,
                 max_visits    : int   = 60,
                 symptom_heads : int   = 4,
                 d_evidence    : int   = 768):
        super().__init__()

        self.token_emb           = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.epi_gate            = EpiPriorGateV2(d_model, d_evidence=d_evidence)
        self.symptom_interaction = SymptomInteractionLayer(
            d_model, n_heads=symptom_heads, dropout=dropout)
        self.visit_pool          = VisitAttnPool(d_model)
        self.temporal_enc        = MixedRadixTemporalEncoding(d_model)

        enc_layer     = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dropout=dropout, batch_first=True)
        self.encoder  = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        self.temporal_pool = ReverseResidualAttnPool(d_model)

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self,
                x              : torch.Tensor,
                visit_mask     : torch.Tensor,
                days_matrix    : torch.Tensor,
                prior_scalar   : torch.Tensor,
                prior_evidence : torch.Tensor,
                return_attn    : bool = False):
        """
        Args:
            x              : (B, T, K)              token IDs
            visit_mask     : (B, T)                 True for real visits
            days_matrix    : (B, T)                 days_to_index per visit
            prior_scalar   : (B, T, K)              log-OR per token
            prior_evidence : (B, T, K, d_evidence)  LLM evidence per token
            return_attn    : bool

        Returns:
            logit         : (B,)
            token_alpha   : (B, T, K)     [only if return_attn]
            visit_beta_fwd: (B, T)        [only if return_attn]
            visit_beta_rev: (B, T)        [only if return_attn]
            symptom_attn  : (B*T, K, K)   [only if return_attn]
        """
        B, T, K    = x.shape
        token_mask = (x != 0)

        # ── 1. Token embedding ───────────────────────────────────────────────
        tok = self.token_emb(x)                                  # (B, T, K, d)

        # ── 2. EpiPriorGateV2 — scalar + LLM evidence injection ─────────────
        tok = self.epi_gate(
            token_emb      = tok,
            prior_scalar   = prior_scalar.unsqueeze(-1).to(tok.device),
            prior_evidence = prior_evidence.to(tok.device),
        )                                                        # (B, T, K, d)

        # ── 3. Within-visit symptom interaction ──────────────────────────────
        if return_attn:
            tok, symptom_attn = self.symptom_interaction(
                tok, token_mask, return_symptom_attn=True)
            z, token_alpha    = self.visit_pool(
                tok, token_mask=token_mask, return_attn=True)
        else:
            tok = self.symptom_interaction(tok, token_mask)
            z   = self.visit_pool(tok, token_mask=token_mask)   # (B, T, d)

        # ── 4. Mixed-radix temporal encoding ─────────────────────────────────
        z = z + self.temporal_enc(days_matrix.to(x.device))     # (B, T, d)

        # ── 5. Transformer encoder across visits ─────────────────────────────
        h = self.encoder(z, src_key_padding_mask=~visit_mask)   # (B, T, d)

        # ── 6. Reverse residual temporal attention pooling ───────────────────
        if return_attn:
            pooled, beta_fwd, beta_rev = self.temporal_pool(
                h, visit_mask=visit_mask, return_attn=True)
        else:
            pooled = self.temporal_pool(h, visit_mask=visit_mask)

        # ── 7. Classification head ───────────────────────────────────────────
        logit = self.head(pooled).squeeze(-1)                    # (B,)

        if return_attn:
            return logit, token_alpha, beta_fwd, beta_rev, symptom_attn
        return logit
