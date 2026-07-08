"""
Run any experiment defined by a config yaml.

Usage:
    # Single experiment
    python scripts/run_experiment.py --config configs/experiments/full_v4_informed.yaml

    # Run ALL experiments in a directory and compare
    python scripts/run_experiment.py --config configs/experiments/ --sweep
"""

import argparse, yaml, os, sys, glob
import pandas as pd
import numpy as np
import torch
from functools import partial
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.builder  import build_model
from data            import build_vocab, load_epi_priors, collate_fn_v3
from data.connectors import get_connector
from training        import (train_one_model, get_predictions,
                              compute_metrics, bootstrap_metric_ci,
                              bootstrap_auc_difference)
from sklearn.metrics import roc_auc_score, average_precision_score


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_one(cfg: dict, samples: list, vocab: dict,
            epi_prior_map: dict, epi_prior_time_map: dict,
            evidence_embedding_map: dict) -> dict:
    """Train and evaluate one experiment configuration."""

    exp_name = cfg.get('experiment_name',
                       os.path.basename(cfg.get('_path', 'unknown')))
    device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f'\n{"="*60}')
    print(f'EXPERIMENT : {exp_name}')
    print(f'Device     : {device}')
    print(f'{"="*60}')

    # ── DataLoaders ───────────────────────────────────────────────────────────
    D_EVI      = cfg['model'].get('d_evidence', 768)
    use_gate   = cfg['model'].get('token_gate', 'none') != 'none'

    gen        = torch.Generator().manual_seed(cfg.get('random_seed', 42))
    n_train    = int(cfg.get('train_val_split', 0.8) * len(samples))
    n_val      = len(samples) - n_train
    train_ds, valid_ds = random_split(samples, [n_train, n_val], generator=gen)

    cfn = partial(collate_fn_v3,
                  vocab                  = vocab,
                  epi_prior_map          = epi_prior_map if use_gate else {},
                  evidence_embedding_map = evidence_embedding_map if use_gate else {},
                  d_evidence             = D_EVI,
                  max_visits             = cfg.get('max_visits', 60),
                  max_tokens_per_visit   = cfg.get('max_tokens_per_visit', 64),
                  epi_prior_time_map     = epi_prior_time_map if use_gate else {})

    train_loader = DataLoader(train_ds, batch_size=cfg.get('batch_size', 32),
                              shuffle=True,  collate_fn=cfn)
    valid_loader = DataLoader(valid_ds, batch_size=cfg.get('batch_size', 32),
                              shuffle=False, collate_fn=cfn)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(cfg, vocab_size=len(vocab)).to(device)
    print(f'Parameters : {sum(p.numel() for p in model.parameters()):,}')

    # ── Class weight ──────────────────────────────────────────────────────────
    labels         = np.array([samples[i]['label'] for i in train_ds.indices])
    pos_weight_val = max((labels == 0).sum() / max((labels == 1).sum(), 1), 1.0)

    # ── Train ─────────────────────────────────────────────────────────────────
    model, best_val, history = train_one_model(
        model          = model,
        train_loader   = train_loader,
        valid_loader   = valid_loader,
        device         = device,
        pos_weight_val = pos_weight_val,
        n_epochs       = cfg.get('n_epochs', 5),
        patience       = cfg.get('patience', 2),
        learning_rate  = cfg.get('learning_rate', 1e-4),
        weight_decay   = cfg.get('weight_decay', 0.05),
        label          = exp_name,
    )

    # ── Evaluate ──────────────────────────────────────────────────────────────
    y_true, y_prob = get_predictions(model, valid_loader, device)
    metrics        = compute_metrics(y_true, y_prob, label=exp_name)
    auc_lo, auc_hi, _ = bootstrap_metric_ci(y_true, y_prob, roc_auc_score)
    pr_lo,  pr_hi, _  = bootstrap_metric_ci(y_true, y_prob,
                                             average_precision_score)
    metrics['AUC_CI'] = f'{auc_lo:.3f}-{auc_hi:.3f}'
    metrics['PR_AUC_CI'] = f'{pr_lo:.3f}-{pr_hi:.3f}'
    metrics['best_val_loss'] = best_val
    metrics['experiment'] = exp_name

    print(f'\nResult: AUC={metrics["AUC"]:.4f} ({metrics["AUC_CI"]}) | '
          f'PR-AUC={metrics["PR_AUC"]:.4f} ({metrics["PR_AUC_CI"]})')

    return metrics


def run_sweep(config_dir: str, samples, vocab,
              epi_prior_map, epi_prior_time_map,
              evidence_embedding_map) -> pd.DataFrame:
    """Run all configs in a directory and produce comparison table."""
    configs = sorted(glob.glob(os.path.join(config_dir, '*.yaml')))
    print(f'Found {len(configs)} experiment configs in {config_dir}')
    results = []
    for cfg_path in configs:
        try:
            cfg        = load_config(cfg_path)
            cfg['_path'] = cfg_path
            result     = run_one(cfg, samples, vocab,
                                 epi_prior_map, epi_prior_time_map,
                                 evidence_embedding_map)
            results.append(result)
        except Exception as e:
            print(f'[FAILED] {cfg_path}: {e}')
            results.append({'experiment': os.path.basename(cfg_path),
                            'error': str(e)})

    df = pd.DataFrame(results)
    os.makedirs('results', exist_ok=True)
    df.to_csv('results/experiment_sweep.csv', index=False)

    print('\n' + '='*70)
    print('SWEEP COMPLETE')
    print('='*70)
    cols = ['experiment', 'AUC', 'AUC_CI', 'PR_AUC', 'PR_AUC_CI', 'F1']
    cols = [c for c in cols if c in df.columns]
    print(df[cols].sort_values('AUC', ascending=False).to_string(index=False))
    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',  required=True,
                        help='Config yaml or directory for sweep')
    parser.add_argument('--sweep',   action='store_true')
    parser.add_argument('--env_config', default='configs/aou_config.yaml',
                        help='Environment config (aou or washu)')
    args = parser.parse_args()

    # Load environment config to get data connection
    env_cfg   = load_config(args.env_config)
    connector = get_connector(env_cfg)

    # ── Load data (done once, shared across all experiments in sweep) ────────
    # NOTE: in practice you load samples from a pre-built pickle file here.
    # See notebooks/01_data_pipeline.ipynb for how to build and save samples.
    import pickle
    local_dir = env_cfg.get('aou', env_cfg.get('washu', {})).get(
        'gcs_bucket', '/tmp').replace('gs://', '/tmp/')
    samples_pkl = os.path.join(local_dir.split('/')[0], 'samples.pkl') \
                  if not os.path.exists('/home/jupyter/samples.pkl') \
                  else '/home/jupyter/samples.pkl'

    print(f'Loading samples from {samples_pkl}...')
    with open(samples_pkl, 'rb') as f:
        samples = pickle.load(f)
    print(f'Loaded {len(samples)} samples')

    vocab = build_vocab(samples, min_freq=env_cfg.get('min_vocab_freq', 5))
    print(f'Vocab size: {len(vocab)}')

    # Load epi priors
    epi_csv = f'/home/jupyter/results_matchingA.csv'
    if os.path.exists(epi_csv):
        epi_prior_map, epi_prior_time_map, _ = load_epi_priors(
            epi_csv,
            fdr_threshold  = env_cfg.get('fdr_threshold', 0.05),
            min_n_case     = env_cfg.get('min_n_case_prior', 5),
        )
    else:
        print('[WARN] No epi priors found — running without prior injection')
        epi_prior_map, epi_prior_time_map = {}, {}

    # Load evidence embeddings
    emb_path = '/home/jupyter/evidence_embedding_map.pt'
    evidence_embedding_map = (torch.load(emb_path, map_location='cpu')
                               if os.path.exists(emb_path) else {})
    print(f'Evidence embeddings: {len(evidence_embedding_map)} phecodes')

    # ── Run ───────────────────────────────────────────────────────────────────
    if args.sweep or os.path.isdir(args.config):
        run_sweep(args.config, samples, vocab,
                  epi_prior_map, epi_prior_time_map, evidence_embedding_map)
    else:
        cfg        = load_config(args.config)
        cfg['_path'] = args.config
        result     = run_one(cfg, samples, vocab,
                             epi_prior_map, epi_prior_time_map,
                             evidence_embedding_map)
        print(result)
