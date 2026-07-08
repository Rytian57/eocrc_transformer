"""
Full comparison suite runner.

Trains and evaluates every comparator defined in the comparison config,
then produces a single unified results table and figures.

Usage:
    python scripts/run_comparison.py \
        --env_config  configs/aou_config.yaml \
        --model_ckpt  /home/jupyter/best_model_v4_informed.pt \
        --output_dir  results/comparison/

This produces:
    results/comparison/
    ├── comparison_table.csv      ← main AUC/PR-AUC table for paper Table 2
    ├── time_window_ablation.csv  ← performance by pre-diagnostic window
    ├── feature_ablation.csv      ← AUC drop when each symptom group removed
    ├── lead_time_analysis.csv    ← AUC at 3/6/9/12 month prediction horizons
    └── figures/
        ├── fig_comparison_roc.pdf
        ├── fig_comparison_prauc.pdf
        ├── fig_time_window_ablation.pdf
        ├── fig_feature_ablation.pdf
        └── fig_lead_time.pdf
"""

import argparse, yaml, os, sys, pickle
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from functools import partial
from torch.utils.data import random_split
from sklearn.metrics import (roc_curve, precision_recall_curve,
                              roc_auc_score, average_precision_score)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.builder  import build_model
from data            import build_vocab, load_epi_priors, collate_fn_v3
from training.metrics import (get_predictions, compute_metrics,
                               bootstrap_metric_ci, bootstrap_auc_difference)
from comparators     import (LogisticRegressionComparator,
                              XGBoostComparator,
                              RandomForestComparator,
                              RETAINComparator,
                              StandardTransformerComparator,
                              UtilizationAdjustedComparator,
                              run_time_window_ablation,
                              run_feature_ablation,
                              run_lead_time_analysis)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_model(ckpt_path: str, config: dict,
               vocab_size: int, device: torch.device):
    model = build_model(config, vocab_size=vocab_size).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f'Loaded model from {ckpt_path}')
    return model


def run_all_comparators(samples, vocab, train_indices, valid_indices,
                         config, device, model_v4,
                         epi_prior_map, epi_prior_time_map,
                         evidence_embedding_map) -> pd.DataFrame:
    """
    Train and evaluate every comparator + your V4 model.
    Returns unified metrics DataFrame.
    """
    D_EVI  = config['model'].get('d_evidence', 768)
    cfn    = partial(collate_fn_v3,
                     vocab                  = vocab,
                     epi_prior_map          = epi_prior_map,
                     evidence_embedding_map = evidence_embedding_map,
                     d_evidence             = D_EVI,
                     max_visits             = config.get('max_visits', 60),
                     max_tokens_per_visit   = config.get('max_tokens_per_visit', 64),
                     epi_prior_time_map     = epi_prior_time_map)

    from torch.utils.data import DataLoader

    # ── V4 model predictions (already trained) ─────────────────────────────
    print('\n[V4 Informed] Extracting predictions...')
    valid_samples = [samples[i] for i in valid_indices]
    valid_loader  = DataLoader(valid_samples, batch_size=32,
                                shuffle=False, collate_fn=cfn)
    y_true_v4, y_prob_v4 = get_predictions(model_v4, valid_loader, device)

    all_results = []

    def _add(name, y_true, y_prob):
        m = compute_metrics(y_true, y_prob, label=name)
        lo, hi, _ = bootstrap_metric_ci(y_true, y_prob, roc_auc_score)
        m['AUC_95CI'] = f'{lo:.3f}-{hi:.3f}'
        lo2, hi2, _ = bootstrap_metric_ci(y_true, y_prob,
                                           average_precision_score)
        m['PRAUC_95CI'] = f'{lo2:.3f}-{hi2:.3f}'
        all_results.append(m)
        print(f'  [{name}] AUC={m["AUC"]:.4f} ({m["AUC_95CI"]}) | '
              f'PR-AUC={m["PR_AUC"]:.4f}')

    _add('V4 Informed (ours)', y_true_v4, y_prob_v4)

    # ── Standard Transformer (no clinical prior) ───────────────────────────
    print('\n[StandardTransformer] Training...')
    st = StandardTransformerComparator(config, vocab=vocab)
    st.fit(samples, train_indices)
    y_prob_st = st.predict_proba(samples, valid_indices)
    y_true_st = st.get_labels(samples, valid_indices)
    _add('Standard Transformer', y_true_st, y_prob_st)

    # ── RETAIN ─────────────────────────────────────────────────────────────
    print('\n[RETAIN] Training...')
    retain = RETAINComparator(config, n_epochs=config.get('n_epochs', 5))
    retain.fit(samples, train_indices)
    y_prob_rt = retain.predict_proba(samples, valid_indices)
    y_true_rt = retain.get_labels(samples, valid_indices)
    _add('RETAIN', y_true_rt, y_prob_rt)

    # ── XGBoost ────────────────────────────────────────────────────────────
    print('\n[XGBoost] Training...')
    xgb = XGBoostComparator(config)
    xgb.fit(samples, train_indices)
    y_prob_xgb = xgb.predict_proba(samples, valid_indices)
    y_true_xgb = xgb.get_labels(samples, valid_indices)
    _add('XGBoost', y_true_xgb, y_prob_xgb)

    # ── Random Forest ──────────────────────────────────────────────────────
    print('\n[RandomForest] Training...')
    rf = RandomForestComparator(config)
    rf.fit(samples, train_indices)
    y_prob_rf = rf.predict_proba(samples, valid_indices)
    y_true_rf = rf.get_labels(samples, valid_indices)
    _add('Random Forest', y_true_rf, y_prob_rf)

    # ── Logistic Regression (L2) ───────────────────────────────────────────
    print('\n[LogisticRegression] Training...')
    lr = LogisticRegressionComparator(config, penalty='l2')
    lr.fit(samples, train_indices)
    y_prob_lr = lr.predict_proba(samples, valid_indices)
    y_true_lr = lr.get_labels(samples, valid_indices)
    _add('Logistic Regression (L2)', y_true_lr, y_prob_lr)

    # ── Utilization-adjusted LR ────────────────────────────────────────────
    print('\n[UtilizationAdjusted] Training...')
    ua = UtilizationAdjustedComparator(config)
    ua.fit(samples, train_indices)
    y_prob_ua = ua.predict_proba(samples, valid_indices)
    y_true_ua = ua.get_labels(samples, valid_indices)
    _add('Utilization-Adjusted LR', y_true_ua, y_prob_ua)

    # ── AUC difference significance vs V4 ──────────────────────────────────
    print('\nBootstrap AUC difference tests vs V4 Informed...')
    for res in all_results[1:]:
        # Get the matching y_prob
        name  = res['model']
        y_prob_cmp = {
            'Standard Transformer'      : y_prob_st,
            'RETAIN'                    : y_prob_rt,
            'XGBoost'                   : y_prob_xgb,
            'Random Forest'             : y_prob_rf,
            'Logistic Regression (L2)'  : y_prob_lr,
            'Utilization-Adjusted LR'   : y_prob_ua,
        }.get(name)
        if y_prob_cmp is None:
            continue
        diff, lo, hi, p = bootstrap_auc_difference(
            y_true_v4, y_prob_cmp, y_prob_v4)
        res['AUC_diff_vs_V4'] = diff
        res['AUC_diff_CI']    = f'{lo:.3f}-{hi:.3f}'
        res['p_vs_V4']        = round(p, 4)

    return pd.DataFrame(all_results)


def make_comparison_figures(results_df : pd.DataFrame,
                             samples    : list,
                             valid_indices: list,
                             model_v4,
                             comparators_dict: dict,
                             device     : torch.device,
                             output_dir : str):
    """Generate ROC, PR-AUC, ablation, and lead-time figures."""
    os.makedirs(os.path.join(output_dir, 'figures'), exist_ok=True)

    COLORS = {
        'V4 Informed (ours)'       : '#1D9E75',
        'Standard Transformer'     : '#378ADD',
        'RETAIN'                   : '#7F77DD',
        'XGBoost'                  : '#D85A30',
        'Random Forest'            : '#BA7517',
        'Logistic Regression (L2)' : '#888780',
        'Utilization-Adjusted LR'  : '#B4B2A9',
    }

    # ── ROC comparison ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    ax.plot([0,1],[0,1], '--', color='#D3D1C7', lw=1)

    for _, row in results_df.iterrows():
        name = row['model']
        if name not in comparators_dict:
            continue
        y_true, y_prob = comparators_dict[name]
        fpr, tpr, _   = roc_curve(y_true, y_prob)
        lw = 2.5 if name == 'V4 Informed (ours)' else 1.2
        ax.plot(fpr, tpr, color=COLORS.get(name, '#888780'), lw=lw,
                label=f"{name} (AUC={row['AUC']:.3f})")

    ax.set_xlabel('False positive rate', fontsize=10)
    ax.set_ylabel('True positive rate', fontsize=10)
    ax.set_title('ROC curves — all comparators', fontsize=11, fontweight='bold')
    ax.legend(fontsize=7.5, frameon=False, loc='lower right')
    ax.spines[['top','right']].set_visible(False)
    plt.savefig(os.path.join(output_dir, 'figures', 'fig_comparison_roc.pdf'),
                bbox_inches='tight', dpi=300)
    plt.savefig(os.path.join(output_dir, 'figures', 'fig_comparison_roc.png'),
                bbox_inches='tight', dpi=300)
    plt.close()

    # ── PR-AUC comparison bar chart ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    df_plot = results_df.sort_values('AUC', ascending=True)
    colors  = [COLORS.get(n, '#888780') for n in df_plot['model']]
    bars    = ax.barh(df_plot['model'], df_plot['AUC'],
                      color=colors, edgecolor='white', linewidth=0.5)
    for bar, val in zip(bars, df_plot['AUC']):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=8)
    ax.set_xlabel('AUC-ROC', fontsize=10)
    ax.set_xlim(0, 1.1)
    ax.spines[['top','right']].set_visible(False)
    ax.set_title('Model comparison — AUC-ROC',
                 fontsize=11, fontweight='bold')
    plt.savefig(os.path.join(output_dir, 'figures', 'fig_comparison_auc.pdf'),
                bbox_inches='tight', dpi=300)
    plt.close()

    print(f'Figures saved to {output_dir}/figures/')


def main(env_config_path: str, model_ckpt: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    cfg    = load_config(env_config_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Environment : {cfg["environment"]}')
    print(f'Device      : {device}')

    # ── Load data ─────────────────────────────────────────────────────────
    samples_pkl = '/home/jupyter/samples.pkl'
    with open(samples_pkl, 'rb') as f:
        samples = pickle.load(f)
    print(f'Samples: {len(samples)}')

    vocab  = build_vocab(samples, min_freq=cfg.get('min_vocab_freq', 5))
    print(f'Vocab size: {len(vocab)}')

    gen        = torch.Generator().manual_seed(cfg.get('random_seed', 42))
    n_train    = int(cfg.get('train_val_split', 0.8) * len(samples))
    n_val      = len(samples) - n_train
    from torch.utils.data import random_split as rs
    train_ds, valid_ds = rs(list(range(len(samples))), [n_train, n_val],
                             generator=gen)
    train_indices = list(train_ds)
    valid_indices = list(valid_ds)

    # ── Load epi priors ───────────────────────────────────────────────────
    epi_csv = '/home/jupyter/results_matchingA.csv'
    if os.path.exists(epi_csv):
        epi_prior_map, epi_prior_time_map, _ = load_epi_priors(
            epi_csv, fdr_threshold=cfg.get('fdr_threshold', 0.05),
            min_n_case=cfg.get('min_n_case_prior', 5))
    else:
        epi_prior_map, epi_prior_time_map = {}, {}

    emb_path = '/home/jupyter/evidence_embedding_map.pt'
    evidence_embedding_map = (torch.load(emb_path, map_location='cpu')
                               if os.path.exists(emb_path) else {})

    # ── Load trained V4 model ─────────────────────────────────────────────
    model_v4 = load_model(model_ckpt, cfg, len(vocab), device)

    # ── Run all comparators ───────────────────────────────────────────────
    print('\n' + '='*60 + '\nRUNNING ALL COMPARATORS\n' + '='*60)
    results_df = run_all_comparators(
        samples, vocab, train_indices, valid_indices,
        cfg, device, model_v4,
        epi_prior_map, epi_prior_time_map, evidence_embedding_map
    )

    # Save main table
    results_df.to_csv(os.path.join(output_dir, 'comparison_table.csv'),
                      index=False)
    print(f'\nMain comparison table:')
    cols = ['model', 'AUC', 'AUC_95CI', 'PR_AUC', 'PRAUC_95CI',
            'F1', 'p_vs_V4']
    cols = [c for c in cols if c in results_df.columns]
    print(results_df[cols].to_string(index=False))

    # ── Specialized analyses ──────────────────────────────────────────────
    D_EVI = cfg['model'].get('d_evidence', 768)
    cfn   = partial(collate_fn_v3,
                    vocab                  = vocab,
                    epi_prior_map          = epi_prior_map,
                    evidence_embedding_map = evidence_embedding_map,
                    d_evidence             = D_EVI,
                    max_visits             = cfg.get('max_visits', 60),
                    max_tokens_per_visit   = cfg.get('max_tokens_per_visit', 64),
                    epi_prior_time_map     = epi_prior_time_map)

    print('\n' + '='*60 + '\nTIME WINDOW ABLATION\n' + '='*60)
    tw = run_time_window_ablation(model_v4, samples, valid_indices,
                                   cfn, device)
    tw.to_csv(os.path.join(output_dir, 'time_window_ablation.csv'),
              index=False)
    print(tw.to_string(index=False))

    print('\n' + '='*60 + '\nFEATURE ABLATION\n' + '='*60)
    fa = run_feature_ablation(model_v4, samples, valid_indices, cfn, device)
    fa.to_csv(os.path.join(output_dir, 'feature_ablation.csv'), index=False)
    print(fa.to_string(index=False))

    print('\n' + '='*60 + '\nLEAD-TIME ANALYSIS\n' + '='*60)
    lt = run_lead_time_analysis(model_v4, samples, valid_indices,
                                 cfn, device,
                                 lead_times_months=[3, 6, 9, 12])
    lt.to_csv(os.path.join(output_dir, 'lead_time_analysis.csv'), index=False)
    print(lt.to_string(index=False))

    print(f'\nAll results saved to {output_dir}')
    print('Done.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--env_config',  required=True,
                        help='Environment config yaml (aou or washu)')
    parser.add_argument('--model_ckpt',  required=True,
                        help='Path to trained V4 model checkpoint (.pt)')
    parser.add_argument('--output_dir',  default='results/comparison',
                        help='Where to save all comparison outputs')
    args = parser.parse_args()
    main(args.env_config, args.model_ckpt, args.output_dir)
