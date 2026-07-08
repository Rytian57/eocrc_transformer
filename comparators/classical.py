"""
Classical ML comparators:
  - LogisticRegressionComparator  (L1/L2 penalized)
  - XGBoostComparator
  - RandomForestComparator

Feature representation: phecode presence/absence per patient,
optionally stratified by time window (creating phecode × window features).
This is the "bag of symptoms" baseline — no temporal ordering.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List
from .base import BaseComparator


def build_feature_matrix(samples    : list,
                          indices    : list,
                          time_windows: list = None,
                          top_n      : int   = 500) -> np.ndarray:
    """
    Build a (n_patients, n_features) binary feature matrix from samples.

    Features are phecode presence/absence, optionally cross-tabulated
    with time windows (phecode × window for richer representation).

    Args:
        samples     : full sample list
        indices     : patient indices to include
        time_windows: list of time bucket names to use; None = all
        top_n       : maximum number of features (most frequent phecodes)

    Returns:
        X : (n_patients, n_features) float array
        feature_names : list of feature name strings
    """
    from collections import Counter

    # Count phecode (×window) frequencies across all training patients
    counter = Counter()
    for i in indices:
        s = samples[i]
        for meta in s['visit_meta']:
            bucket = meta.get('time_bucket', 'UNK')
            if time_windows and bucket not in time_windows:
                continue
            for tok, tm in meta.get('token_meta', {}).items():
                ph = tm.get('phecode', 'UNK')
                if ph == 'UNK':
                    continue
                if time_windows:
                    counter[f'{ph}__{bucket}'] += 1
                else:
                    counter[ph] += 1

    # Select top_n most frequent features
    top_features = [f for f, _ in counter.most_common(top_n)]

    # Build binary matrix
    feat_set = set(top_features)
    X = np.zeros((len(indices), len(top_features)), dtype=np.float32)

    for row, i in enumerate(indices):
        s    = samples[i]
        seen = set()
        for meta in s['visit_meta']:
            bucket = meta.get('time_bucket', 'UNK')
            if time_windows and bucket not in time_windows:
                continue
            for tok, tm in meta.get('token_meta', {}).items():
                ph = tm.get('phecode', 'UNK')
                if ph == 'UNK':
                    continue
                key = f'{ph}__{bucket}' if time_windows else ph
                if key in feat_set:
                    seen.add(key)
        for key in seen:
            if key in top_features:
                X[row, top_features.index(key)] = 1.0

    return X, top_features


class LogisticRegressionComparator(BaseComparator):
    """
    L1 or L2 penalized logistic regression on bag-of-phecodes features.
    Baseline that shows whether simple symptom co-occurrence patterns
    are sufficient for EOCRC prediction without temporal modeling.
    """

    def __init__(self, config: Dict[str, Any],
                 penalty: str = 'l2',
                 C      : float = 1.0,
                 name   : str = None):
        super().__init__(config, name or f'LogisticRegression_{penalty}')
        self.penalty      = penalty
        self.C            = C
        self._model       = None
        self._top_features = None

    def fit(self, samples: list, train_indices: list):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        X, self._top_features = build_feature_matrix(
            samples, train_indices,
            top_n=self.config.get('lr_n_features', 500)
        )
        y = self.get_labels(samples, train_indices)

        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)

        self._model = LogisticRegression(
            penalty    = self.penalty,
            C          = self.C,
            solver     = 'saga',
            max_iter   = 2000,
            class_weight = 'balanced',
            random_state = 42,
        )
        self._model.fit(X_scaled, y)
        print(f'[{self.name}] Fitted | '
              f'n_features={len(self._top_features)} | '
              f'n_train={len(train_indices)}')
        return self

    def predict_proba(self, samples: list, indices: list) -> np.ndarray:
        X, _ = build_feature_matrix(
            samples, indices,
            top_n=self.config.get('lr_n_features', 500)
        )
        # Re-index to training features
        X_reindexed = np.zeros((len(indices), len(self._top_features)),
                               dtype=np.float32)
        _, train_feats = build_feature_matrix(samples, indices,
                                               top_n=len(self._top_features))
        X_reindexed = self._build_aligned(samples, indices)
        X_scaled = self._scaler.transform(X_reindexed)
        return self._model.predict_proba(X_scaled)[:, 1]

    def _build_aligned(self, samples, indices):
        """Build feature matrix aligned to training feature set."""
        feat_idx = {f: i for i, f in enumerate(self._top_features)}
        X = np.zeros((len(indices), len(self._top_features)), dtype=np.float32)
        for row, i in enumerate(indices):
            s = samples[i]
            seen = set()
            for meta in s['visit_meta']:
                for tok, tm in meta.get('token_meta', {}).items():
                    ph = tm.get('phecode', 'UNK')
                    if ph != 'UNK' and ph in feat_idx:
                        seen.add(ph)
            for ph in seen:
                X[row, feat_idx[ph]] = 1.0
        return X

    def get_top_features(self, n: int = 20) -> pd.DataFrame:
        """Return top features by coefficient magnitude."""
        if self._model is None:
            return pd.DataFrame()
        coefs = self._model.coef_[0]
        return (pd.DataFrame({'feature': self._top_features, 'coef': coefs})
                .reindex(pd.Series(np.abs(coefs)).nlargest(n).index)
                .reset_index(drop=True))


class XGBoostComparator(BaseComparator):
    """
    XGBoost on bag-of-phecodes features.
    Strong non-deep-learning comparator that captures non-linear
    symptom interactions without temporal structure.
    """

    def __init__(self, config: Dict[str, Any], name: str = 'XGBoost'):
        super().__init__(config, name)
        self._model        = None
        self._top_features = None

    def fit(self, samples: list, train_indices: list):
        try:
            from xgboost import XGBClassifier
        except ImportError:
            raise ImportError("pip install xgboost")

        X, self._top_features = build_feature_matrix(
            samples, train_indices,
            top_n=self.config.get('xgb_n_features', 500)
        )
        y = self.get_labels(samples, train_indices)

        scale_pos = (y == 0).sum() / max((y == 1).sum(), 1)
        self._model = XGBClassifier(
            n_estimators     = 500,
            max_depth        = 4,
            learning_rate    = 0.05,
            subsample        = 0.8,
            colsample_bytree = 0.8,
            scale_pos_weight = scale_pos,
            use_label_encoder= False,
            eval_metric      = 'logloss',
            random_state     = 42,
            n_jobs           = -1,
        )
        self._model.fit(X, y,
                        eval_set=[(X, y)],
                        verbose=False)
        print(f'[{self.name}] Fitted | '
              f'n_features={len(self._top_features)} | '
              f'n_train={len(train_indices)}')
        return self

    def predict_proba(self, samples: list, indices: list) -> np.ndarray:
        X = self._build_aligned(samples, indices)
        return self._model.predict_proba(X)[:, 1]

    def _build_aligned(self, samples, indices):
        feat_idx = {f: i for i, f in enumerate(self._top_features)}
        X = np.zeros((len(indices), len(self._top_features)), dtype=np.float32)
        for row, i in enumerate(indices):
            s = samples[i]
            for meta in s['visit_meta']:
                for tok, tm in meta.get('token_meta', {}).items():
                    ph = tm.get('phecode', 'UNK')
                    if ph != 'UNK' and ph in feat_idx:
                        X[row, feat_idx[ph]] = 1.0
        return X


class RandomForestComparator(BaseComparator):
    """Random forest on bag-of-phecodes features."""

    def __init__(self, config: Dict[str, Any], name: str = 'RandomForest'):
        super().__init__(config, name)
        self._model        = None
        self._top_features = None

    def fit(self, samples: list, train_indices: list):
        from sklearn.ensemble import RandomForestClassifier

        X, self._top_features = build_feature_matrix(
            samples, train_indices,
            top_n=self.config.get('rf_n_features', 500)
        )
        y = self.get_labels(samples, train_indices)

        self._model = RandomForestClassifier(
            n_estimators = 500,
            max_depth    = 10,
            class_weight = 'balanced',
            random_state = 42,
            n_jobs       = -1,
        )
        self._model.fit(X, y)
        print(f'[{self.name}] Fitted | n_train={len(train_indices)}')
        return self

    def predict_proba(self, samples: list, indices: list) -> np.ndarray:
        feat_idx = {f: i for i, f in enumerate(self._top_features)}
        X = np.zeros((len(indices), len(self._top_features)), dtype=np.float32)
        for row, i in enumerate(indices):
            s = samples[i]
            for meta in s['visit_meta']:
                for tok, tm in meta.get('token_meta', {}).items():
                    ph = tm.get('phecode', 'UNK')
                    if ph != 'UNK' and ph in feat_idx:
                        X[row, feat_idx[ph]] = 1.0
        return self._model.predict_proba(X)[:, 1]
