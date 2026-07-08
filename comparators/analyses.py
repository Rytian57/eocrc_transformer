"""
Specialized analyses beyond standard model comparisons:
  - TimeWindowAblationAnalysis  : performance by how far from diagnosis
  - FeatureAblationAnalysis     : performance when key symptoms removed
  - LeadTimeAnalysis            : predict at 12, 9, 6, 3 months before Dx
"""

import numpy as np
import pandas as pd
import torch
from typing import Dict, Any, List, Tuple
from sklearn.metrics import roc_auc_score, average_precision_score


# ── Time window ablation ──────────────────────────────────────────────────────

def run_time_window_ablation(model,
                              samples        : list,
                              valid_indices  : list,
                              collate_fn,
                              device         : torch.device,
                              time_buckets   : list = None) -> pd.DataFrame:
    """
    Ablation: evaluate the model using only records from each
    pre-diagnostic window, masking all other windows.

    Shows whether performance is driven only by the last few weeks
    (TIME_1D_3MO) or whether distant windows contribute real signal.

    Args:
        model         : trained EOCRCTrajTransformerV4
        samples       : full sample list
        valid_indices : validation set indices
        collate_fn    : collate function (collate_fn_v3)
        device        : torch device
        time_buckets  : list of bucket names to test; None = all 6

    Returns:
        DataFrame with columns: time_window, AUC, PR_AUC, n_patients_with_data
    """
    from torch.utils.data import DataLoader

    if time_buckets is None:
        time_buckets = ['TIME_1D_3MO', 'TIME_3MO_1Y', 'TIME_1_2Y',
                        'TIME_2_3Y',   'TIME_3_5Y',   'TIME_5_8Y']

    results = []

    for bucket in time_buckets:
        # Create masked samples: zero out visits NOT in this window
        masked_samples = []
        n_with_data    = 0

        for i in valid_indices:
            s    = samples[i]
            new_visit_tokens = []
            new_visit_meta   = []
            has_data = False

            for toks, meta in zip(s['visit_tokens'], s['visit_meta']):
                if meta.get('time_bucket') == bucket:
                    new_visit_tokens.append(toks)
                    new_visit_meta.append(meta)
                    has_data = True
                else:
                    # Replace with empty visit (padding will handle it)
                    new_visit_tokens.append([toks[0]])  # keep time token only
                    new_visit_meta.append({
                        **meta,
                        'token_meta': {}
                    })
            if has_data:
                n_with_data += 1

            masked_samples.append({
                **s,
                'visit_tokens': new_visit_tokens,
                'visit_meta'  : new_visit_meta,
            })

        # Create a simple index list for the masked samples
        masked_indices = list(range(len(masked_samples)))
        batch = collate_fn(
            [masked_samples[i] for i in masked_indices[:len(valid_indices)]]
        )

        # Run predictions
        model.eval()
        all_probs, all_labels = [], []

        loader = DataLoader(
            [masked_samples[i] for i in range(len(valid_indices))],
            batch_size=32, shuffle=False,
            collate_fn=collate_fn
        )

        with torch.no_grad():
            for b in loader:
                x, vm, y, _, _, _, dm, ps, pe = b
                x, vm = x.to(device), vm.to(device)
                dm, ps, pe = dm.to(device), ps.to(device), pe.to(device)
                logit = model(x, vm, dm, ps, pe)
                all_probs.extend(torch.sigmoid(logit).cpu().tolist())
                all_labels.extend(y.tolist())

        y_true = np.array(all_labels)
        y_prob = np.array(all_probs)

        if len(np.unique(y_true)) < 2 or n_with_data < 10:
            results.append({
                'time_window'       : bucket,
                'AUC'               : np.nan,
                'PR_AUC'            : np.nan,
                'n_patients_w_data' : n_with_data,
                'note'              : 'insufficient data',
            })
        else:
            results.append({
                'time_window'       : bucket,
                'AUC'               : roc_auc_score(y_true, y_prob),
                'PR_AUC'            : average_precision_score(y_true, y_prob),
                'n_patients_w_data' : n_with_data,
                'note'              : '',
            })
        print(f'  [{bucket}] n_with_data={n_with_data} | '
              f'AUC={results[-1]["AUC"]:.4f}'
              if not np.isnan(results[-1]['AUC']) else
              f'  [{bucket}] n_with_data={n_with_data} | AUC=N/A')

    return pd.DataFrame(results)


# ── Feature ablation ──────────────────────────────────────────────────────────

# Clinically motivated feature groups for EOCRC
FEATURE_GROUPS = {
    'anemia_iron_deficiency': [
        '280.1',   # Iron deficiency anemia
        '280',     # Anemia due to blood loss
        '285.9',   # Other specified anemias
    ],
    'rectal_bleeding': [
        '578.1',   # Rectal hemorrhage
        '578',     # Gastrointestinal hemorrhage
        '569.3',   # Rectal/anal bleeding
    ],
    'abdominal_pain': [
        '789.0',   # Abdominal pain
        '789',     # Other symptoms referable to abdomen
        '564.1',   # Irritable bowel syndrome
    ],
    'bowel_symptoms': [
        '564.0',   # Constipation
        '787.9',   # Other symptoms of digestive system
        '558.9',   # Other noninfectious gastroenteritis
    ],
    'gi_background': [
        '562.1',   # Diverticulosis of colon
        '555',     # Regional enteritis (Crohn's)
        '556',     # Ulcerative colitis
        '211.3',   # Benign neoplasm of colon
    ],
}


def run_feature_ablation(model,
                          samples       : list,
                          valid_indices : list,
                          collate_fn,
                          device        : torch.device,
                          feature_groups: Dict[str, List[str]] = None,
                          ) -> pd.DataFrame:
    """
    Feature ablation: iteratively remove each group of symptoms and
    measure the drop in AUC.

    Large AUC drop → feature group is important.
    Small drop → model doesn't rely on that group.

    This directly answers whether anemia/bleeding/pain drive performance
    or whether the model is using something else entirely.

    Args:
        model          : trained model
        samples        : full sample list
        valid_indices  : validation indices
        collate_fn     : collate_fn_v3
        device         : torch device
        feature_groups : {group_name: [phecode_str, ...]}
                         None = use default EOCRC-relevant groups

    Returns:
        DataFrame with columns: removed_group, AUC, PR_AUC, AUC_drop
    """
    from torch.utils.data import DataLoader

    if feature_groups is None:
        feature_groups = FEATURE_GROUPS

    def get_predictions(masked_samples):
        loader = DataLoader(
            masked_samples, batch_size=32, shuffle=False,
            collate_fn=collate_fn
        )
        model.eval()
        probs, labels = [], []
        with torch.no_grad():
            for b in loader:
                x, vm, y, _, _, _, dm, ps, pe = b
                logit = model(x.to(device), vm.to(device), dm.to(device),
                              ps.to(device), pe.to(device))
                probs.extend(torch.sigmoid(logit).cpu().tolist())
                labels.extend(y.tolist())
        return np.array(labels), np.array(probs)

    # Baseline: full model, no ablation
    val_samples = [samples[i] for i in valid_indices]
    y_true, y_prob_full = get_predictions(val_samples)
    auc_full  = roc_auc_score(y_true, y_prob_full)
    prauc_full = average_precision_score(y_true, y_prob_full)
    print(f'  [Baseline] AUC={auc_full:.4f} PR-AUC={prauc_full:.4f}')

    results = [{'removed_group': 'none (baseline)',
                'AUC': auc_full, 'PR_AUC': prauc_full, 'AUC_drop': 0.0}]

    for group_name, phecodes in feature_groups.items():
        phecode_set = set(str(p) for p in phecodes)

        # Mask out this feature group: replace with UNK token
        ablated = []
        for s in val_samples:
            new_meta = []
            for meta in s['visit_meta']:
                new_tok_meta = {
                    tok: tm for tok, tm in meta.get('token_meta', {}).items()
                    if str(tm.get('phecode', 'UNK')) not in phecode_set
                }
                new_meta.append({**meta, 'token_meta': new_tok_meta})
            ablated.append({**s, 'visit_meta': new_meta})

        y_true_ab, y_prob_ab = get_predictions(ablated)
        if len(np.unique(y_true_ab)) < 2:
            results.append({'removed_group': group_name,
                            'AUC': np.nan, 'PR_AUC': np.nan,
                            'AUC_drop': np.nan})
            continue

        auc_ab  = roc_auc_score(y_true_ab, y_prob_ab)
        prauc_ab = average_precision_score(y_true_ab, y_prob_ab)
        drop    = auc_full - auc_ab

        results.append({
            'removed_group': group_name,
            'AUC'          : auc_ab,
            'PR_AUC'       : prauc_ab,
            'AUC_drop'     : drop,
        })
        print(f'  [{group_name}] AUC={auc_ab:.4f} drop={drop:+.4f}')

    df = pd.DataFrame(results)
    df = df.sort_values('AUC_drop', ascending=False)
    return df


# ── Lead-time analysis ────────────────────────────────────────────────────────

def run_lead_time_analysis(model,
                            samples       : list,
                            valid_indices : list,
                            collate_fn,
                            device        : torch.device,
                            lead_times_months: List[int] = None,
                            ) -> pd.DataFrame:
    """
    Lead-time analysis: evaluate the model when trained to predict
    diagnosis at different horizons (3, 6, 9, 12 months before Dx).

    Each lead time creates a different evaluation window: only visits
    MORE THAN N months before the diagnosis date are used.

    This answers: "Can the model predict EOCRC 12 months in advance,
    not just when alarm symptoms appear in the final 30 days?"

    Args:
        model              : trained model
        samples            : full sample list
        valid_indices      : validation indices
        collate_fn         : collate_fn_v3
        device             : torch device
        lead_times_months  : list of month horizons; default [3,6,9,12]

    Returns:
        DataFrame: lead_time_months, AUC, PR_AUC, n_eligible
    """
    from torch.utils.data import DataLoader

    if lead_times_months is None:
        lead_times_months = [3, 6, 9, 12]

    results = []

    for months in lead_times_months:
        cutoff_days = months * 30   # approximate

        # Keep only visits BEFORE the lead-time cutoff
        # i.e. visits more than `cutoff_days` before diagnosis
        lead_samples = []
        n_eligible   = 0

        for i in valid_indices:
            s       = samples[i]
            new_vt  = []
            new_vm  = []
            has_any = False
            for toks, meta in zip(s['visit_tokens'], s['visit_meta']):
                days = meta.get('days_to_index')
                if days is not None and days > cutoff_days:
                    new_vt.append(toks)
                    new_vm.append(meta)
                    has_any = True
                # Visits within cutoff window are EXCLUDED
                # (simulating prediction made cutoff_days before Dx)
            if has_any:
                n_eligible += 1
            lead_samples.append({
                **s,
                'visit_tokens': new_vt if new_vt else [['TIME_UNKNOWN']],
                'visit_meta'  : new_vm if new_vm else [{'time_bucket': 'TIME_UNKNOWN',
                                                          'days_to_index': None,
                                                          'token_meta': {}}],
            })

        loader = DataLoader(lead_samples, batch_size=32, shuffle=False,
                            collate_fn=collate_fn)

        model.eval()
        probs, labels = [], []
        with torch.no_grad():
            for b in loader:
                x, vm, y, _, _, _, dm, ps, pe = b
                logit = model(x.to(device), vm.to(device), dm.to(device),
                              ps.to(device), pe.to(device))
                probs.extend(torch.sigmoid(logit).cpu().tolist())
                labels.extend(y.tolist())

        y_true = np.array(labels)
        y_prob = np.array(probs)

        if len(np.unique(y_true)) < 2 or n_eligible < 20:
            results.append({
                'lead_time_months': months,
                'cutoff_days'     : cutoff_days,
                'AUC'             : np.nan,
                'PR_AUC'          : np.nan,
                'n_eligible'      : n_eligible,
                'note'            : 'insufficient data',
            })
        else:
            results.append({
                'lead_time_months': months,
                'cutoff_days'     : cutoff_days,
                'AUC'             : roc_auc_score(y_true, y_prob),
                'PR_AUC'          : average_precision_score(y_true, y_prob),
                'n_eligible'      : n_eligible,
                'note'            : '',
            })
        r = results[-1]
        auc_str = f"{r['AUC']:.4f}" if not np.isnan(r['AUC']) else 'N/A'
        print(f'  [{months}mo lead] n_eligible={n_eligible} AUC={auc_str}')

    return pd.DataFrame(results)
