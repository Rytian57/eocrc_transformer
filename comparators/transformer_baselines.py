"""
Transformer-based baseline comparators:
  - StandardTransformerComparator : flat sequence, no reverse attention,
                                     no epi prior, no symptom interaction
  - UtilizationAdjustedComparator : adds HU visit count as a covariate
                                     to address visit-frequency bias
"""

import torch
import torch.nn as nn
import numpy as np
from functools import partial
from torch.utils.data import DataLoader, random_split
from typing import Dict, Any, List
from .base import BaseComparator


class StandardTransformerModel(nn.Module):
    """
    Standard flat-sequence transformer — the architecture most EHR
    papers use. No hierarchy, no reverse attention, no epi prior.
    Direct comparison isolates the value of your novel components.
    """

    def __init__(self, vocab_size : int,
                 d_model    : int   = 256,
                 n_heads    : int   = 8,
                 n_layers   : int   = 4,
                 dropout    : float = 0.1,
                 max_seq_len: int   = 512):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb   = nn.Embedding(max_seq_len, d_model)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads,
                                          dropout=dropout, batch_first=True)
        self.encoder   = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.head      = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x, src_key_padding_mask=None):
        """
        Args:
            x                   : (B, L) flat token ID sequence
            src_key_padding_mask: (B, L) True for padding
        """
        B, L   = x.shape
        pos    = torch.arange(L, device=x.device).unsqueeze(0).expand(B, -1)
        emb    = self.token_emb(x) + self.pos_emb(pos)
        h      = self.encoder(emb, src_key_padding_mask=src_key_padding_mask)
        # CLS-style: use mean of non-padding tokens
        if src_key_padding_mask is not None:
            mask  = (~src_key_padding_mask).unsqueeze(-1).float()
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        else:
            pooled = h.mean(1)
        return self.head(pooled).squeeze(-1)


class StandardTransformerComparator(BaseComparator):
    """
    Standard transformer — same d_model/n_heads/n_layers as your V4
    but without any of your novel components. Direct ablation of the
    full architecture vs. plain transformer.
    """

    def __init__(self, config: Dict[str, Any],
                 vocab      : Dict[str, int],
                 name       : str = 'StandardTransformer'):
        super().__init__(config, name)
        self.vocab   = vocab
        self._model  = None

    def _samples_to_flat_sequences(self, samples: list,
                                    indices : list,
                                    max_len : int = 512):
        """Flatten all visit tokens into a single sequence per patient."""
        X    = torch.zeros(len(indices), max_len, dtype=torch.long)
        mask = torch.ones(len(indices), max_len, dtype=torch.bool)
        unk  = self.vocab.get('[UNK]', 1)

        for row, i in enumerate(indices):
            s    = samples[i]
            toks = []
            for visit in s['visit_tokens']:
                toks.extend(visit)
            toks = toks[-max_len:]           # take most recent tokens
            ids  = [self.vocab.get(t, unk) for t in toks]
            X[row, :len(ids)] = torch.tensor(ids)
            mask[row, :len(ids)] = False     # False = real token
        return X, mask

    def fit(self, samples: list, train_indices: list):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        mc     = self.config['model']

        self._model = StandardTransformerModel(
            vocab_size  = len(self.vocab),
            d_model     = mc.get('d_model', 256),
            n_heads     = mc.get('n_heads', 8),
            n_layers    = mc.get('n_layers', 4),
            dropout     = mc.get('dropout', 0.1),
        ).to(device)

        X, mask = self._samples_to_flat_sequences(samples, train_indices)
        y = torch.tensor(self.get_labels(samples, train_indices),
                         dtype=torch.float32)

        n_pos = y.sum().item()
        n_neg = len(y) - n_pos
        pos_w = torch.tensor([max(n_neg / max(n_pos, 1), 1.0)], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt       = torch.optim.AdamW(self._model.parameters(), lr=1e-4,
                                       weight_decay=0.05)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=self.config.get('n_epochs', 5))

        ds     = torch.utils.data.TensorDataset(X, mask, y)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=self.config.get('batch_size', 32), shuffle=True)

        best_loss, best_state = float('inf'), None
        for epoch in range(self.config.get('n_epochs', 5)):
            self._model.train(); total = 0.0
            for xb, mb, yb in loader:
                xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
                loss = criterion(self._model(xb, src_key_padding_mask=mb), yb)
                opt.zero_grad(); loss.backward(); opt.step()
                total += loss.item()
            scheduler.step()
            avg = total / max(len(loader), 1)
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
        X, mask = self._samples_to_flat_sequences(samples, indices)
        self._model.eval()
        with torch.no_grad():
            logit = self._model(X.to(device), mask.to(device))
            return torch.sigmoid(logit).cpu().numpy()


class UtilizationAdjustedComparator(BaseComparator):
    """
    Utilization-adjusted logistic regression.

    Addresses visit-frequency bias: patients with more healthcare
    encounters have more coded diagnoses, which could artificially
    inflate prediction performance.

    Features: phecode bag-of-symptoms + log(n_visits) as a covariate.
    If this model performs similarly to the full model, visit frequency
    is driving results. If performance drops, symptoms add real signal.
    """

    def __init__(self, config: Dict[str, Any],
                 name: str = 'UtilizationAdjusted_LR'):
        super().__init__(config, name)
        self._model        = None
        self._top_features = None
        self._scaler       = None

    def _build_X(self, samples: list, indices: list) -> np.ndarray:
        """Build feature matrix: bag-of-phecodes + log(n_visits)."""
        from comparators.classical import build_feature_matrix
        X_sym, self._top_features = build_feature_matrix(
            samples, indices, top_n=self.config.get('lr_n_features', 500))

        # Add visit count as final feature
        n_visits = np.array([
            np.log1p(sum(len(meta.get('token_meta', {}))
                        for meta in samples[i]['visit_meta']))
            for i in indices
        ]).reshape(-1, 1)

        return np.hstack([X_sym, n_visits])

    def fit(self, samples: list, train_indices: list):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        X = self._build_X(samples, train_indices)
        y = self.get_labels(samples, train_indices)

        self._scaler = StandardScaler()
        X_sc = self._scaler.fit_transform(X)

        self._model = LogisticRegression(penalty='l2', C=1.0, solver='saga',
                                          max_iter=2000,
                                          class_weight='balanced',
                                          random_state=42)
        self._model.fit(X_sc, y)
        print(f'[{self.name}] Fitted | n_features={X.shape[1]}')
        return self

    def predict_proba(self, samples: list, indices: list) -> np.ndarray:
        feat_idx = {f: i for i, f in enumerate(self._top_features)}
        X_sym    = np.zeros((len(indices), len(self._top_features)))
        for row, i in enumerate(indices):
            s = samples[i]
            for meta in s['visit_meta']:
                for tok, tm in meta.get('token_meta', {}).items():
                    ph = tm.get('phecode', 'UNK')
                    if ph in feat_idx:
                        X_sym[row, feat_idx[ph]] = 1.0
        n_visits = np.array([
            np.log1p(sum(len(meta.get('token_meta', {}))
                        for meta in samples[i]['visit_meta']))
            for i in indices
        ]).reshape(-1, 1)
        X    = np.hstack([X_sym, n_visits])
        X_sc = self._scaler.transform(X)
        return self._model.predict_proba(X_sc)[:, 1]
