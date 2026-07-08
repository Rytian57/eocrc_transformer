"""
Attention modules

VisitAttnPool          : token-level pooling within visits
TemporalAttnPool       : visit-level pooling across time
ReverseResidualAttnPool: two-pass reverse attention for residual signal
SymptomInteractionLayer: within-visit symptom-as-agent interaction
"""

import torch
import torch.nn as nn


class VisitAttnPool(nn.Module):
    """
    Token-level attention pooling within each visit.
    Produces one visit embedding from K symptom token embeddings.

    A learned global query attends over all tokens in a visit,
    producing a weighted sum that represents the visit's clinical content.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.q    = nn.Parameter(torch.randn(d_model))
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, token_emb: torch.Tensor,
                token_mask: torch.Tensor = None,
                return_attn: bool = False):
        """
        Args:
            token_emb  : (B, T, K, D)
            token_mask : (B, T, K) True for real tokens
            return_attn: whether to return alpha weights
        Returns:
            z     : (B, T, D)
            alpha : (B, T, K) [only if return_attn]
        """
        B, T, K, D = token_emb.shape
        h     = self.proj(token_emb)
        score = torch.einsum('d,btkd->btk', self.q, h) / (D ** 0.5)
        if token_mask is not None:
            score = score.masked_fill(~token_mask, float('-inf'))
        all_pad = token_mask.sum(dim=-1) == 0
        score   = torch.where(all_pad.unsqueeze(-1),
                              torch.zeros_like(score), score)
        alpha   = torch.softmax(score, dim=-1)
        z       = torch.einsum('btk,btkd->btd', alpha, token_emb)
        return (z, alpha) if return_attn else z


class TemporalAttnPool(nn.Module):
    """
    Visit-level attention pooling across time.
    Produces one patient embedding from T visit embeddings.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.q    = nn.Parameter(torch.randn(d_model))
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, visit_emb: torch.Tensor,
                visit_mask: torch.Tensor = None,
                return_attn: bool = False):
        """
        Args:
            visit_emb  : (B, T, D)
            visit_mask : (B, T) True for real visits
            return_attn: whether to return beta weights
        Returns:
            pooled : (B, D)
            beta   : (B, T) [only if return_attn]
        """
        B, T, D = visit_emb.shape
        h     = self.proj(visit_emb)
        score = torch.einsum('d,btd->bt', self.q, h) / (D ** 0.5)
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
    Two-pass reverse residual attention for temporal visit pooling.

    Pass 1 (forward): standard attention — finds alarm symptoms
                      and highly discriminative near-diagnosis visits.
    Pass 2 (reverse): attends to visits IGNORED in Pass 1 — recovers
                      subtle prodromal signals in distant time windows
                      that the forward pass overshadows.

    Motivated by the dual temporal structure of EOCRC:
      - Alarm features: strong signal, near diagnosis, forward pass captures
      - Chronic background: weak signal, years before, reverse pass recovers

    Final representation: learnable weighted combination of both passes.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.proj  = nn.Linear(d_model, d_model)
        self.q1    = nn.Parameter(torch.randn(d_model))   # forward query
        self.q2    = nn.Parameter(torch.randn(d_model))   # reverse query
        # Learnable combination weight (sigmoid ensures 0-1 range)
        self.alpha = nn.Parameter(torch.tensor([0.7]))

    def forward(self, visit_emb: torch.Tensor,
                visit_mask: torch.Tensor = None,
                return_attn: bool = False):
        """
        Args:
            visit_emb  : (B, T, D)
            visit_mask : (B, T)
            return_attn: returns (pooled, beta_fwd, beta_rev) if True
        Returns:
            pooled     : (B, D)
            beta_fwd   : (B, T) [only if return_attn]
            beta_rev   : (B, T) [only if return_attn]
        """
        B, T, D = visit_emb.shape
        h = self.proj(visit_emb)

        def _masked_softmax(score, mask):
            if mask is not None:
                score = score.masked_fill(~mask, float('-inf'))
            all_pad = (mask.sum(dim=-1) == 0) if mask is not None else None
            if all_pad is not None:
                score = torch.where(all_pad.unsqueeze(-1),
                                    torch.zeros_like(score), score)
            return torch.softmax(score, dim=-1)

        # ── Pass 1: forward attention ────────────────────────────────────────
        score1 = torch.einsum('d,btd->bt', self.q1, h) / (D ** 0.5)
        beta1  = _masked_softmax(score1, visit_mask)
        pooled1 = torch.einsum('bt,btd->bd', beta1, visit_emb)

        # ── Pass 2: reverse attention ────────────────────────────────────────
        # Reverse score = log complement of forward attention
        # High forward weight → low reverse score (and vice versa)
        reverse_base = torch.log((1 - beta1).clamp(min=1e-8))
        score2 = (reverse_base
                  + torch.einsum('d,btd->bt', self.q2, h) / (D ** 0.5))
        beta2  = _masked_softmax(score2, visit_mask)
        pooled2 = torch.einsum('bt,btd->bd', beta2, visit_emb)

        # ── Combine ──────────────────────────────────────────────────────────
        alpha  = torch.sigmoid(self.alpha)
        pooled = alpha * pooled1 + (1 - alpha) * pooled2

        if return_attn:
            return pooled, beta1, beta2
        return pooled


class SymptomInteractionLayer(nn.Module):
    """
    Within-visit symptom co-attention: treats each symptom token as an
    agent that interacts with co-occurring symptoms before visit pooling.

    Implements the "symptom as agent" concept: rectal bleeding on the same
    visit as iron deficiency anemia should update each other's representations
    — they form a clinically meaningful constellation.

    Returns updated token embeddings and optionally the K×K attention
    matrix for interpretability (Q3 co-attention extraction).
    """

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn_layer = nn.TransformerEncoderLayer(
            d_model         = d_model,
            nhead           = n_heads,
            dim_feedforward = d_model * 2,
            dropout         = dropout,
            batch_first     = True,
            norm_first      = True,
        )
        self.attn_weights = nn.MultiheadAttention(
            embed_dim           = d_model,
            num_heads           = n_heads,
            dropout             = dropout,
            batch_first         = True,
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, token_emb: torch.Tensor,
                token_mask: torch.Tensor,
                return_symptom_attn: bool = False):
        """
        Args:
            token_emb          : (B, T, K, d_model)
            token_mask         : (B, T, K) True = real token
            return_symptom_attn: return (B*T, K, K) attention matrix

        Returns:
            updated  : (B, T, K, d_model)
            attn_w   : (B*T, K, K) [only if return_symptom_attn]
        """
        B, T, K, d = token_emb.shape
        x        = token_emb.view(B * T, K, d)
        pad_mask = ~token_mask.view(B * T, K)
        all_pad  = pad_mask.all(dim=-1, keepdim=True)
        pad_mask = pad_mask & ~all_pad

        x_upd   = self.attn_layer(x, src_key_padding_mask=pad_mask)
        x_out   = self.norm(x + x_upd)
        updated = x_out.view(B, T, K, d)

        if return_symptom_attn:
            with torch.no_grad():
                _, attn_w = self.attn_weights(
                    x_out, x_out, x_out,
                    key_padding_mask     = pad_mask,
                    need_weights         = True,
                    average_attn_weights = True,
                )
            return updated, attn_w
        return updated


# ── Additional pooling options registered in the component registry ───────────

class MeanPool(nn.Module):
    """Mean pooling over real tokens within a visit."""
    def __init__(self, d_model: int, **kwargs):
        super().__init__()

    def forward(self, token_emb, token_mask=None, return_attn=False):
        B, T, K, D = token_emb.shape
        mask = token_mask.unsqueeze(-1).float() if token_mask is not None \
               else torch.ones(B, T, K, 1, device=token_emb.device)
        z = (token_emb * mask).sum(2) / mask.sum(2).clamp(min=1)
        if return_attn:
            alpha = mask.squeeze(-1) / mask.sum(2).clamp(min=1)
            return z, alpha
        return z


class MaxPool(nn.Module):
    """Max pooling over tokens within a visit."""
    def __init__(self, d_model: int, **kwargs):
        super().__init__()

    def forward(self, token_emb, token_mask=None, return_attn=False):
        B, T, K, D = token_emb.shape
        if token_mask is not None:
            token_emb = token_emb.masked_fill(
                ~token_mask.unsqueeze(-1), float('-inf'))
        z = token_emb.max(dim=2).values
        if return_attn:
            return z, torch.zeros(B, T, K, device=token_emb.device)
        return z


class VisitCLSPool(nn.Module):
    """Take the first token (TIME_BUCKET token) as the visit representation."""
    def __init__(self, d_model: int, **kwargs):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, token_emb, token_mask=None, return_attn=False):
        z = self.proj(token_emb[:, :, 0, :])   # first token per visit
        if return_attn:
            B, T, K, _ = token_emb.shape
            alpha = torch.zeros(B, T, K, device=token_emb.device)
            alpha[:, :, 0] = 1.0
            return z, alpha
        return z


class LastVisitPool(nn.Module):
    """Use only the most recent visit (position closest to diagnosis)."""
    def __init__(self, d_model: int, **kwargs):
        super().__init__()

    def forward(self, visit_emb, visit_mask=None, return_attn=False):
        B, T, D = visit_emb.shape
        if visit_mask is not None:
            # Find last real visit per patient
            last_idx = (visit_mask.long().cumsum(dim=1) * visit_mask.long()).argmax(dim=1)
        else:
            last_idx = torch.full((B,), T-1, device=visit_emb.device, dtype=torch.long)
        pooled = visit_emb[torch.arange(B, device=visit_emb.device), last_idx]
        if return_attn:
            beta = torch.zeros(B, T, device=visit_emb.device)
            beta[torch.arange(B), last_idx] = 1.0
            return pooled, beta
        return pooled


class IdentitySymptomLayer(nn.Module):
    """No-op symptom interaction — passes tokens through unchanged."""
    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, token_emb, token_mask, return_symptom_attn=False):
        if return_symptom_attn:
            B, T, K, _ = token_emb.shape
            return token_emb, torch.zeros(B*T, K, K, device=token_emb.device)
        return token_emb
