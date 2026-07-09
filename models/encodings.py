"""
Temporal encoding options for the EOCRC transformer.

  MixedRadixTemporalEncoding : four-granularity (your primary contribution)
  SinusoidalTemporalEncoding : standard BERT-style single-scalar baseline
  LearnableTemporalEncoding  : learnable per-bin embedding
"""

import math
import torch
import torch.nn as nn


class MixedRadixTemporalEncoding(nn.Module):
    """
    Encodes days_to_index at four simultaneous granularities:
      1. Log-compressed absolute distance (continuous)
      2. Day-of-year cycle  (base 365)
      3. Day-of-month cycle (base 30)
      4. Day-of-week cycle  (base 7)
    d_model must be divisible by 4.
    """

    def __init__(self, d_model: int, **kwargs):
        super().__init__()
        if d_model % 4 != 0:
            raise AssertionError(
                f"d_model must be divisible by 4, got {d_model}")
        self.d_model = d_model
        self.d_sub   = d_model // 4
        self.scales  = nn.Parameter(torch.ones(4))

        def _div(n):
            return torch.exp(torch.arange(0, n, 2).float()
                             * -(math.log(10_000.0) / n))

        self.register_buffer('div_log',   _div(self.d_sub))
        self.register_buffer('div_year',  _div(self.d_sub))
        self.register_buffer('div_month', _div(self.d_sub))
        self.register_buffer('div_week',  _div(self.d_sub))
        self.norm = nn.LayerNorm(d_model)

    def _sincos(self, t, div):
        args = t.unsqueeze(-1) * div.unsqueeze(0).unsqueeze(0)
        pe   = torch.zeros(*t.shape, self.d_sub, device=t.device)
        pe[:, :, 0::2] = torch.sin(args)
        pe[:, :, 1::2] = torch.cos(args)
        return pe

    def forward(self, days_tensor: torch.Tensor) -> torch.Tensor:
        d = days_tensor.float().clamp(min=0)
        s = torch.nn.functional.softplus(self.scales)
        pe = torch.cat([
            s[0] * self._sincos(torch.log1p(d),               self.div_log),
            s[1] * self._sincos(2*math.pi*(d % 365.0)/365.0,  self.div_year),
            s[2] * self._sincos(2*math.pi*(d % 30.0)/30.0,    self.div_month),
            s[3] * self._sincos(2*math.pi*(d % 7.0)/7.0,      self.div_week),
        ], dim=-1)
        return self.norm(pe)


class SinusoidalTemporalEncoding(nn.Module):
    """Standard single-scalar sinusoidal encoding (BERT-style baseline)."""

    def __init__(self, d_model: int, **kwargs):
        super().__init__()
        self.d_model = d_model
        self.scale   = nn.Parameter(torch.ones(1))
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * -(math.log(10_000.0) / d_model))
        self.register_buffer('div_term', div_term)

    def forward(self, days_tensor: torch.Tensor) -> torch.Tensor:
        t    = torch.log1p(days_tensor.float().clamp(min=0))
        args = t.unsqueeze(-1) * self.div_term.unsqueeze(0).unsqueeze(0)
        pe   = torch.zeros(*t.shape, self.d_model, device=t.device)
        pe[:, :, 0::2] = torch.sin(args)
        pe[:, :, 1::2] = torch.cos(args)
        return self.scale * pe


class LearnableTemporalEncoding(nn.Module):
    """
    Fully learnable bin-level temporal embedding.
    Each of the 6 pre-diagnostic time bins gets its own learned vector.
    """

    N_BINS = 7  # 6 pre-diagnostic bins + 1 unknown/other

    def __init__(self, d_model: int, **kwargs):
        super().__init__()
        self.emb = nn.Embedding(self.N_BINS, d_model, padding_idx=6)

    def forward(self, days_tensor: torch.Tensor) -> torch.Tensor:
        d    = days_tensor.float()
        bins = torch.zeros_like(d, dtype=torch.long)
        bins[d <= 90]                     = 0
        bins[(d > 90)   & (d <= 365)]     = 1
        bins[(d > 365)  & (d <= 730)]     = 2
        bins[(d > 730)  & (d <= 1095)]    = 3
        bins[(d > 1095) & (d <= 1825)]    = 4
        bins[(d > 1825) & (d <= 2920)]    = 5
        bins[d > 2920]                    = 6
        return self.emb(bins)
