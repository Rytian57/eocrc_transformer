"""
Training loop for EOCRCTrajTransformerV4.
Includes early stopping and per-epoch overfit gap logging.
"""

import torch
import torch.nn as nn
import pandas as pd
from typing import Tuple


def train_one_model(
        model         : nn.Module,
        train_loader  ,
        valid_loader  ,
        device        : torch.device,
        pos_weight_val: float,
        n_epochs      : int   = 5,
        patience      : int   = 2,
        learning_rate : float = 1e-4,
        weight_decay  : float = 0.05,
        label         : str   = 'model',
) -> Tuple[nn.Module, float, pd.DataFrame]:
    """
    Train a V4 model with early stopping.

    Args:
        model          : EOCRCTrajTransformerV4 instance
        train_loader   : DataLoader (collate_fn_v3 batches — 9 items)
        valid_loader   : DataLoader (collate_fn_v3 batches — 9 items)
        device         : torch device
        pos_weight_val : BCEWithLogitsLoss positive class weight
        n_epochs       : maximum training epochs (default 5)
        patience       : early stopping patience (default 2)
        learning_rate  : AdamW lr
        weight_decay   : AdamW weight decay (higher = more regularization)
        label          : string label printed in epoch logs

    Returns:
        model    : best model (loaded from best checkpoint)
        best_val : best validation loss achieved
        history  : DataFrame with per-epoch train/val/gap
    """
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32,
                              device=device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer  = torch.optim.AdamW(model.parameters(),
                                   lr=learning_rate,
                                   weight_decay=weight_decay)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs)

    best_val_loss     = float('inf')
    best_state        = None
    epochs_no_improve = 0
    history           = []

    for epoch in range(n_epochs):

        # ── Train ─────────────────────────────────────────────────────────
        model.train()
        train_total = 0.0
        for batch in train_loader:
            (x, visit_mask, y, _, _, _,
             days_matrix, prior_scalar, prior_evidence) = batch

            x, visit_mask, y = (x.to(device), visit_mask.to(device),
                                 y.to(device))
            days_matrix    = days_matrix.to(device)
            prior_scalar   = prior_scalar.to(device)
            prior_evidence = prior_evidence.to(device)

            logit = model(x, visit_mask, days_matrix,
                          prior_scalar, prior_evidence)
            loss  = criterion(logit, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_total += loss.item()

        scheduler.step()
        train_loss = train_total / max(len(train_loader), 1)

        # ── Validate ──────────────────────────────────────────────────────
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for batch in valid_loader:
                (x, visit_mask, y, _, _, _,
                 days_matrix, prior_scalar, prior_evidence) = batch
                x, visit_mask, y = (x.to(device), visit_mask.to(device),
                                     y.to(device))
                days_matrix    = days_matrix.to(device)
                prior_scalar   = prior_scalar.to(device)
                prior_evidence = prior_evidence.to(device)
                val_total += criterion(
                    model(x, visit_mask, days_matrix,
                          prior_scalar, prior_evidence),
                    y
                ).item()

        val_loss = val_total / max(len(valid_loader), 1)
        gap      = val_loss - train_loss
        flag     = '  ← overfit?' if gap > 0.15 else ''

        print(f'[{label}] Epoch {epoch:02d} | '
              f'train={train_loss:.4f} | val={val_loss:.4f} | '
              f'gap={gap:+.4f}{flag}')

        history.append({
            'epoch'     : epoch,
            'train_loss': train_loss,
            'val_loss'  : val_loss,
            'gap'       : gap,
        })

        # ── Early stopping ────────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.detach().cpu().clone()
                             for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f'[{label}] Early stopping at epoch {epoch:02d} '
                      f'(no improvement for {patience} epochs)')
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model = model.to(device)

    print(f'[{label}] Best val loss: {best_val_loss:.4f}')
    return model, best_val_loss, pd.DataFrame(history)
