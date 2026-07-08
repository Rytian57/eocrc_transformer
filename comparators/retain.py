"""
RETAIN (REverse Time AttentIoN) comparator.

RETAIN (Choi et al., 2016, NeurIPS) is the direct prior work for
reverse-time attention on EHR sequences. It uses two GRUs:
  - alpha GRU: visit-level attention (which visits matter)
  - beta GRU: variable-level attention (which codes within a visit matter)
Both run in REVERSE chronological order (diagnosis → distant past).

Including RETAIN directly addresses the question:
"Is your improvement over prior reverse-attention work, or just over
simpler baselines?" — a question reviewers will ask.

Reference: Choi et al. (2016). RETAIN: An Interpretable Predictive
Model for Healthcare using Reverse Time Attention Mechanism. NeurIPS.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, List
from .base import BaseComparator


class RETAINModel(nn.Module):
    """
    RETAIN implementation matching the original paper.
    Two GRUs operating in reverse time, producing interpretable
    visit-level (alpha) and variable-level (beta) attention.
    """

    def __init__(self, input_size : int,
                 hidden_size: int = 128,
                 dropout    : float = 0.3):
        super().__init__()
        self.input_size  = input_size
        self.hidden_size = hidden_size

        # Embedding for each code (maps one-hot to dense)
        self.embed = nn.Linear(input_size, hidden_size, bias=False)

        # Alpha GRU: visit-level attention (operates on visit embeddings)
        self.gru_alpha = nn.GRU(hidden_size, hidden_size,
                                 batch_first=True, bidirectional=False)
        self.w_alpha   = nn.Linear(hidden_size, 1, bias=True)

        # Beta GRU: variable-level attention (operates on visit embeddings)
        self.gru_beta  = nn.GRU(hidden_size, hidden_size,
                                 batch_first=True, bidirectional=False)
        self.w_beta    = nn.Linear(hidden_size, hidden_size, bias=True)

        self.dropout = nn.Dropout(dropout)
        self.output  = nn.Linear(hidden_size, 1)

    def forward(self, x, visit_mask=None, return_attn=False):
        """
        Args:
            x         : (B, T, V) one-hot or multi-hot visit representations
            visit_mask: (B, T) True for real visits
            return_attn: whether to return alpha, beta weights

        Returns:
            logit     : (B,)
            alpha     : (B, T, 1)   visit-level attention [if return_attn]
            beta      : (B, T, V)   variable-level attention [if return_attn]
        """
        B, T, V = x.shape

        # Embed each visit: (B, T, hidden)
        e = self.dropout(torch.tanh(self.embed(x)))

        # RETAIN uses REVERSE temporal order
        e_rev = torch.flip(e, dims=[1])

        # Alpha GRU → visit attention
        h_alpha, _ = self.gru_alpha(e_rev)     # (B, T, hidden)
        h_alpha    = torch.flip(h_alpha, dims=[1])
        alpha_raw  = self.w_alpha(h_alpha)     # (B, T, 1)

        if visit_mask is not None:
            alpha_raw = alpha_raw.masked_fill(~visit_mask.unsqueeze(-1),
                                              float('-inf'))
        alpha = torch.softmax(alpha_raw, dim=1)  # (B, T, 1)

        # Beta GRU → variable attention
        h_beta, _ = self.gru_beta(e_rev)       # (B, T, hidden)
        h_beta    = torch.flip(h_beta, dims=[1])
        beta      = torch.tanh(self.w_beta(h_beta))  # (B, T, hidden)

        # Context vector: sum over visits
        # beta acts as variable-level mask on embedded visits
        c = (alpha * beta * e).sum(dim=1)      # (B, hidden)
        c = self.dropout(c)

        logit = self.output(c).squeeze(-1)      # (B,)

        if return_attn:
            return logit, alpha, beta
        return logit


class RETAINComparator(BaseComparator):
    """
    RETAIN wrapped as a BaseComparator.
    Uses same samples/vocab as the transformer pipeline.
    Input: multi-hot phecode vectors per visit (not token embeddings).
    """

    def __init__(self, config: Dict[str, Any],
                 name        : str   = 'RETAIN',
                 hidden_size : int   = 128,
                 dropout     : float = 0.3,
                 n_epochs    : int   = 20,
                 lr          : float = 1e-3):
        super().__init__(config, name)
        self.hidden_size = hidden_size
        self.dropout     = dropout
        self.n_epochs    = n_epochs
        self.lr          = lr
        self._model      = None
        self._vocab_size = None
        self._phecode_to_idx = None

    def _build_phecode_index(self, samples: list, indices: list) -> Dict:
        """Build phecode → integer index mapping from training set."""
        from collections import Counter
        c = Counter()
        for i in indices:
            for meta in samples[i]['visit_meta']:
                for tok, tm in meta.get('token_meta', {}).items():
                    ph = tm.get('phecode', 'UNK')
                    if ph != 'UNK':
                        c[ph] += 1
        # Take top 1000 most frequent phecodes
        top = [ph for ph, _ in c.most_common(1000)]
        return {ph: idx for idx, ph in enumerate(top)}

    def _samples_to_tensor(self, samples: list,
                            indices: list,
                            max_visits: int = 60) -> torch.Tensor:
        """Convert samples to (B, T, V) multi-hot tensors."""
        V = len(self._phecode_to_idx)
        X = torch.zeros(len(indices), max_visits, V)
        for row, i in enumerate(indices):
            s     = samples[i]
            visits = s['visit_meta'][-max_visits:]
            start  = max_visits - len(visits)
            for j, meta in enumerate(visits):
                t = start + j
                for tok, tm in meta.get('token_meta', {}).items():
                    ph = tm.get('phecode', 'UNK')
                    if ph in self._phecode_to_idx:
                        X[row, t, self._phecode_to_idx[ph]] = 1.0
        return X

    def fit(self, samples: list, train_indices: list):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self._phecode_to_idx = self._build_phecode_index(samples, train_indices)
        self._vocab_size     = len(self._phecode_to_idx)

        self._model = RETAINModel(
            input_size  = self._vocab_size,
            hidden_size = self.hidden_size,
            dropout     = self.dropout,
        ).to(device)

        X = self._samples_to_tensor(samples, train_indices)
        y = torch.tensor(self.get_labels(samples, train_indices),
                         dtype=torch.float32)

        # Visit mask
        visit_mask = (X.sum(-1) > 0)  # (B, T)

        # Class-balanced weight
        n_pos = y.sum().item()
        n_neg = len(y) - n_pos
        pos_w = torch.tensor([max(n_neg / max(n_pos, 1), 1.0)], device=device)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt       = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        dataset = torch.utils.data.TensorDataset(X, visit_mask, y)
        loader  = torch.utils.data.DataLoader(dataset, batch_size=32,
                                               shuffle=True)

        best_loss, best_state = float('inf'), None
        for epoch in range(self.n_epochs):
            self._model.train()
            total = 0.0
            for xb, mb, yb in loader:
                xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
                logit = self._model(xb, visit_mask=mb)
                loss  = criterion(logit, yb)
                opt.zero_grad(); loss.backward(); opt.step()
                total += loss.item()
            avg = total / max(len(loader), 1)
            if epoch % 5 == 0:
                print(f'[{self.name}] Epoch {epoch:02d} loss={avg:.4f}')
            if avg < best_loss:
                best_loss  = avg
                best_state = {k: v.cpu().clone()
                              for k, v in self._model.state_dict().items()}

        self._model.load_state_dict(best_state)
        self._model = self._model.to(device)
        print(f'[{self.name}] Fitted | best loss={best_loss:.4f}')
        return self

    def predict_proba(self, samples: list, indices: list) -> np.ndarray:
        device = next(self._model.parameters()).device
        X      = self._samples_to_tensor(samples, indices).to(device)
        mask   = (X.sum(-1) > 0).to(device)
        self._model.eval()
        with torch.no_grad():
            logit = self._model(X, visit_mask=mask)
            prob  = torch.sigmoid(logit).cpu().numpy()
        return prob

    def get_attention_weights(self, samples: list,
                               indices: list):
        """
        Return RETAIN's alpha (visit) and beta (variable) attention.
        Useful for comparing interpretability with your reverse-residual pool.
        """
        device = next(self._model.parameters()).device
        X      = self._samples_to_tensor(samples, indices).to(device)
        mask   = (X.sum(-1) > 0).to(device)
        self._model.eval()
        with torch.no_grad():
            _, alpha, beta = self._model(X, visit_mask=mask, return_attn=True)
        return alpha.cpu().numpy(), beta.cpu().numpy()
