"""
Attention modules.

  SymptomInteractionLayer  : within-visit symptom co-attention
  VisitAttnPool            : token-level pooling within visits
  TemporalAttnPool         : visit-level pooling across time
  ReverseResidualAttnPool  : two-pass reverse attention
  MeanPool / MaxPool / VisitCLSPool / LastVisitPool : simple alternatives
  IdentitySymptomLayer     : no-op (skip symptom interaction)
"""

import torch
import torch.nn as nn


class SymptomInteractionLayer(nn.Module):
    """Within-visit symptom co-attention: symptoms attend to each other."""

    def __init__(self, d_model: int, n_heads: int = 4,
                 dropout: float = 0.1, **kwargs):
        super().__init__()
        self.attn_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model*2,
            dropout=dropout, batch_first=True, norm_first=True)
        self.attn_weights = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, token_emb, token_mask,
                return_symptom_attn=False):
        B, T, K, d = token_emb.shape
        x        = token_emb.view(B*T, K, d)
        pad_mask = ~token_mask.view(B*T, K)
        all_pad  = pad_mask.all(dim=-1, keepdim=True)
        pad_mask = pad_mask & ~all_pad
        x_upd    = self.attn_layer(x, src_key_padding_mask=pad_mask)
        x_out    = self.norm(x + x_upd)
        updated  = x_out.view(B, T, K, d)
        if return_symptom_attn:
            with torch.no_grad():
                _, attn_w = self.attn_weights(
                    x_out, x_out, x_out,
                    key_padding_mask=pad_mask,
                    need_weights=True, average_attn_weights=True)
            return updated, attn_w
        return updated


class IdentitySymptomLayer(nn.Module):
    """No-op: skip symptom interaction."""

    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, token_emb, token_mask, return_symptom_attn=False):
        if return_symptom_attn:
            B, T, K, _ = token_emb.shape
            return token_emb, torch.zeros(
                B*T, K, K, device=token_emb.device)
        return token_emb


class VisitAttnPool(nn.Module):
    """Token-level attention pooling within each visit."""

    def __init__(self, d_model: int, **kwargs):
        super().__init__()
        self.q    = nn.Parameter(torch.randn(d_model))
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, token_emb, token_mask=None, return_attn=False):
        B, T, K, D = token_emb.shape
        h     = self.proj(token_emb)
        score = torch.einsum('d,btkd->btk', self.q, h) / (D**0.5)
        if token_mask is not None:
            score = score.masked_fill(~token_mask, float('-inf'))
        all_pad = token_mask.sum(dim=-1) == 0
        score   = torch.where(all_pad.unsqueeze(-1),
                              torch.zeros_like(score), score)
        alpha   = torch.softmax(score, dim=-1)
        z       = torch.einsum('btk,btkd->btd', alpha, token_emb)
        return (z, alpha) if return_attn else z


class TemporalAttnPool(nn.Module):
    """Visit-level attention pooling across time."""

    def __init__(self, d_model: int, **kwargs):
        super().__init__()
        self.q    = nn.Parameter(torch.randn(d_model))
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, visit_emb, visit_mask=None, return_attn=False):
        B, T, D = visit_emb.shape
        h     = self.proj(visit_emb)
        score = torch.einsum('d,btd->bt', self.q, h) / (D**0.5)
        if visit_mask is not None:
            score = score.masked_fill(~visit_mask, float('-inf'))
        all_pad = visit_mask.sum(dim=-1) == 0
        score   = torch.where(all_pad.unsqueeze(-1),
                              torch.zeros_like(score), score)
        beta    = torch.softmax(score, dim=-1)
        pooled  = torch.einsum('bt,btd->bd', beta, visit_emb)
        return (pooled, beta) if return_attn else pooled


class ReverseResidualAttnPool(nn.Module):
    """
    Two-pass reverse residual attention.
    Pass 1: forward attention — finds alarm symptoms near diagnosis.
    Pass 2: reverse attention — recovers subtle distant prodromal signals.
    Final: learnable weighted combination of both passes.
    """

    def __init__(self, d_model: int, **kwargs):
        super().__init__()
        self.proj  = nn.Linear(d_model, d_model)
        self.q1    = nn.Parameter(torch.randn(d_model))
        self.q2    = nn.Parameter(torch.randn(d_model))
        self.alpha = nn.Parameter(torch.tensor([0.7]))

    def forward(self, visit_emb, visit_mask=None, return_attn=False):
        B, T, D = visit_emb.shape
        h = self.proj(visit_emb)

        def _softmax(score, mask):
            if mask is not None:
                score = score.masked_fill(~mask, float('-inf'))
            all_pad = (mask.sum(dim=-1) == 0) if mask is not None else None
            if all_pad is not None:
                score = torch.where(all_pad.unsqueeze(-1),
                                    torch.zeros_like(score), score)
            return torch.softmax(score, dim=-1)

        score1  = torch.einsum('d,btd->bt', self.q1, h) / (D**0.5)
        beta1   = _softmax(score1, visit_mask)
        pooled1 = torch.einsum('bt,btd->bd', beta1, visit_emb)

        rev     = torch.log((1 - beta1).clamp(min=1e-8))
        score2  = rev + torch.einsum('d,btd->bt', self.q2, h) / (D**0.5)
        beta2   = _softmax(score2, visit_mask)
        pooled2 = torch.einsum('bt,btd->bd', beta2, visit_emb)

        alpha   = torch.sigmoid(self.alpha)
        pooled  = alpha * pooled1 + (1 - alpha) * pooled2

        if return_attn:
            return pooled, beta1, beta2
        return pooled


class MeanPool(nn.Module):
    """Mean pooling over real tokens within a visit."""

    def __init__(self, d_model: int, **kwargs):
        super().__init__()

    def forward(self, token_emb, token_mask=None, return_attn=False):
        B, T, K, D = token_emb.shape
        mask   = token_mask.unsqueeze(-1).float() if token_mask is not None \
                 else torch.ones(B, T, K, 1, device=token_emb.device)
        z      = (token_emb * mask).sum(2) / mask.sum(2).clamp(min=1)
        if return_attn:
            alpha = mask.squeeze(-1) / mask.sum(2).clamp(min=1)
            return z, alpha
        return z


class MaxPool(nn.Module):
    """Max pooling over tokens within a visit."""

    def __init__(self, d_model: int, **kwargs):
        super().__init__()

    def forward(self, token_emb, token_mask=None, return_attn=False):
        if token_mask is not None:
            token_emb = token_emb.masked_fill(
                ~token_mask.unsqueeze(-1), float('-inf'))
        z = token_emb.max(dim=2).values
        if return_attn:
            B, T, K, _ = token_emb.shape
            return z, torch.zeros(B, T, K, device=token_emb.device)
        return z


class VisitCLSPool(nn.Module):
    """Use first token (time bucket token) as visit representation."""

    def __init__(self, d_model: int, **kwargs):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, token_emb, token_mask=None, return_attn=False):
        z = self.proj(token_emb[:, :, 0, :])
        if return_attn:
            B, T, K, _ = token_emb.shape
            alpha = torch.zeros(B, T, K, device=token_emb.device)
            alpha[:, :, 0] = 1.0
            return z, alpha
        return z


class LastVisitPool(nn.Module):
    """Use only the most recent visit (closest to diagnosis)."""

    def __init__(self, d_model: int, **kwargs):
        super().__init__()

    def forward(self, visit_emb, visit_mask=None, return_attn=False):
        B, T, D = visit_emb.shape
        if visit_mask is not None:
            last_idx = (visit_mask.long().cumsum(dim=1)
                        * visit_mask.long()).argmax(dim=1)
        else:
            last_idx = torch.full((B,), T-1, device=visit_emb.device,
                                  dtype=torch.long)
        pooled = visit_emb[torch.arange(B, device=visit_emb.device), last_idx]
        if return_attn:
            beta = torch.zeros(B, T, device=visit_emb.device)
            beta[torch.arange(B), last_idx] = 1.0
            return pooled, beta
        return pooled
