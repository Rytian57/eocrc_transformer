"""Classification head options."""

import torch.nn as nn


class MLPHead(nn.Module):
    """Two-layer MLP — default."""
    def __init__(self, d_model: int, dropout: float = 0.1, **kwargs):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


class LinearHead(nn.Module):
    """Single linear layer — simplest baseline."""
    def __init__(self, d_model: int, **kwargs):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)
