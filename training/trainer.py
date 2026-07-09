"""
Training loop for EOCRCTrajTransformerV4.
Works for case_control and full_ehr modes.
"""

import torch
import torch.nn as nn
import pandas as pd
from typing import Tuple


def train_one_model(
        model          : nn.Module,
        train_loader,
        valid_loader,
        device         : torch.device,
        pos_weight_val : float,
        n_epochs       : int   = 5,
        patience       : int   = 2,
        learning_rate  : float = 1e-4,
        weight_decay   : float = 0.05,
        label          : str   = 'model',
) -> Tuple[nn.Module, float, pd.DataFrame]:
    """
    Train with early stopping.

    Batch format: 9-tuple from collate_fn_v3:
        x, visit_mask, y, raw_tokens, raw_visit_meta,
        patient_ids, days_matrix, prior_scalar, prior_evidence

    prior_scalar and prior_evidence may be all-zeros (pure transformer mode)
    — the model handles this correctly via IdentityGate.
    """
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32,
                              device=device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt        = torch.optim.AdamW(model.parameters(),
                                   lr=learning_rate, weight_decay=weight_decay)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=n_epochs)

    best_val_loss, best_state = float('inf'), None
    no_improve = 0
    history    = []

    for epoch in range(n_epochs):
        # Train
        model.train(); train_total = 0.0
        for batch in train_loader:
            (x, vm, y, _, _, _, dm, ps, pe) = batch
            x, vm, y = x.to(device), vm.to(device), y.to(device)
            dm, ps, pe = dm.to(device), ps.to(device), pe.to(device)
            logit = model(x, vm, dm, ps, pe)
            loss  = criterion(logit, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_total += loss.item()
        scheduler.step()
        train_loss = train_total / max(len(train_loader), 1)

        # Validate
        model.eval(); val_total = 0.0
        with torch.no_grad():
            for batch in valid_loader:
                (x, vm, y, _, _, _, dm, ps, pe) = batch
                x, vm, y = x.to(device), vm.to(device), y.to(device)
                dm, ps, pe = dm.to(device), ps.to(device), pe.to(device)
                val_total += criterion(model(x, vm, dm, ps, pe), y).item()
        val_loss = val_total / max(len(valid_loader), 1)

        gap  = val_loss - train_loss
        flag = '  ← overfit?' if gap > 0.15 else ''
        print(f'[{label}] Epoch {epoch:02d} | '
              f'train={train_loss:.4f} | val={val_loss:.4f} | '
              f'gap={gap:+.4f}{flag}')
        history.append({'epoch': epoch, 'train_loss': train_loss,
                        'val_loss': val_loss, 'gap': gap})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f'[{label}] Early stopping at epoch {epoch}')
                break

    if best_state:
        model.load_state_dict(best_state)
        model = model.to(device)

    print(f'[{label}] Best val loss: {best_val_loss:.4f}')
    return model, best_val_loss, pd.DataFrame(history)
