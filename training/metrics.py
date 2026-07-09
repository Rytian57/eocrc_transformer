"""Evaluation metrics with bootstrap CIs."""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              f1_score, accuracy_score, precision_score,
                              recall_score, confusion_matrix, brier_score_loss)
from typing import Dict, Tuple


def get_predictions(model, data_loader,
                    device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Run model over data_loader. Returns (y_true, y_prob)."""
    model.eval()
    all_y, all_prob = [], []
    with torch.no_grad():
        for batch in data_loader:
            x, vm, y, _, _, _, dm, ps, pe = batch
            logit = model(x.to(device), vm.to(device), dm.to(device),
                          ps.to(device), pe.to(device))
            all_prob.append(torch.sigmoid(logit).cpu().numpy())
            all_y.append(y.numpy())
    return np.concatenate(all_y), np.concatenate(all_prob)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                    threshold: float = 0.5,
                    label: str = 'model') -> Dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        'model'       : label,
        'AUC'         : roc_auc_score(y_true, y_prob),
        'PR_AUC'      : average_precision_score(y_true, y_prob),
        'F1'          : f1_score(y_true, y_pred, zero_division=0),
        'Precision'   : precision_score(y_true, y_pred, zero_division=0),
        'Recall_Sens' : recall_score(y_true, y_pred, zero_division=0),
        'Specificity' : tn / (tn + fp) if (tn + fp) > 0 else np.nan,
        'NPV'         : tn / (tn + fn) if (tn + fn) > 0 else np.nan,
        'Accuracy'    : accuracy_score(y_true, y_pred),
        'Brier'       : brier_score_loss(y_true, y_prob),
        'n_pos'       : int(y_true.sum()),
        'n_neg'       : int((1-y_true).sum()),
        'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn),
    }


def bootstrap_metric_ci(y_true, y_prob, metric_fn,
                         n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    n   = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        scores.append(metric_fn(yt, yp))
    scores = np.array(scores)
    return (float(np.percentile(scores, 2.5)),
            float(np.percentile(scores, 97.5)),
            scores)


def bootstrap_auc_difference(y_true, y_prob_a, y_prob_b,
                              n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    n   = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        yt  = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        diffs.append(roc_auc_score(yt, y_prob_b[idx])
                     - roc_auc_score(yt, y_prob_a[idx]))
    diffs = np.array(diffs)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return (float(diffs.mean()), float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)), float(p))
