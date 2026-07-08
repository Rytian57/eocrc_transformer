"""
MixedRadixTemporalEncoding
Encodes days_to_index at four simultaneous temporal granularities:
  1. Log-compressed absolute distance from index (continuous)
  2. Day-of-year cycle (base 365)
  3. Day-of-month cycle (base 30)
  4. Day-of-week cycle (base 7)
"""

import math
import torch
import torch.nn as nn


class MixedRadixTemporalEncoding(nn.Module):
    """
    Mixed-radix temporal position encoding calibrated to the multi-scale
    structure of pre-diagnostic trajectories in EOCRC.

    Args:
        d_model  : transformer hidden size (must be divisible by 4)
        max_days : maximum days_to_index expected (default 3000 = ~8y)
    """

    def __init__(self, d_model: int, max_days: int = 3000):
        super().__init__()
        if d_model % 4 != 0:
            raise AssertionError(
                f"d_model must be divisible by 4 for MixedRadixTemporalEncoding, got {d_model}"
            )

        self.d_model = d_model
        self.d_sub   = d_model // 4

        # Learnable per-granularity scale — model weights each resolution
        self.scales = nn.Parameter(torch.ones(4))

        def _div_term(n):
            return torch.exp(
                torch.arange(0, n, 2).float()
                * -(math.log(10_000.0) / n)
            )

        self.register_buffer('div_log',   _div_term(self.d_sub))
        self.register_buffer('div_year',  _div_term(self.d_sub))
        self.register_buffer('div_month', _div_term(self.d_sub))
        self.register_buffer('div_week',  _div_term(self.d_sub))

        self.norm = nn.LayerNorm(d_model)

    def _sincos(self, t: torch.Tensor, div: torch.Tensor) -> torch.Tensor:
        args = t.unsqueeze(-1) * div.unsqueeze(0).unsqueeze(0)
        pe   = torch.zeros(*t.shape, self.d_sub, device=t.device)
        pe[:, :, 0::2] = torch.sin(args)
        pe[:, :, 1::2] = torch.cos(args)
        return pe

    def forward(self, days_tensor: torch.Tensor) -> torch.Tensor:
        """
        Args:
            days_tensor : (B, T) float — days_to_index per visit (>= 0)
        Returns:
            (B, T, d_model) mixed-radix temporal embedding
        """
        d = days_tensor.float().clamp(min=0)

        t_log   = torch.log1p(d)
        t_year  = 2 * math.pi * (d % 365.0) / 365.0
        t_month = 2 * math.pi * (d % 30.0)  / 30.0
        t_week  = 2 * math.pi * (d % 7.0)   / 7.0

        s = torch.nn.functional.softplus(self.scales)

        pe = torch.cat([
            s[0] * self._sincos(t_log,   self.div_log),
            s[1] * self._sincos(t_year,  self.div_year),
            s[2] * self._sincos(t_month, self.div_month),
            s[3] * self._sincos(t_week,  self.div_week),
        ], dim=-1)

        return self.norm(pe)
