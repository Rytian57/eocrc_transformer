"""
CLI entry point for training.

Usage (inside All of Us Jupyter terminal):
    python scripts/run_training.py --config configs/informed_config.yaml
    python scripts/run_training.py --config configs/baseline_config.yaml
"""

import argparse
import yaml
import subprocess
import sys
import os

import torch
import numpy as np
from functools import partial
from torch.utils.data import DataLoader, random_split

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models     import EOCRCTrajTransformerV4
from data       import build_vocab, load_epi_priors, collate_fn_v3
from training   import train_one_model


def main(config_path: str):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Config: {config_path}')
    print(f'Model:  {cfg["model_name"]}')

    GCS_BUCKET = cfg['gcs_bucket']
    LOCAL_DIR  = cfg['local_ckpt_dir']

    # ── Load samples (expected to be pre-built and saved as pickle) ───────────
    import pickle
    samples_path = f'{LOCAL_DIR}/samples.pkl'
    print(f'Loading samples from {samples_path}...')
    with open(samples_path, 'rb') as f:
        samples = pickle.load(f)
    print(f'Loaded {len(samples)} samples')

    # ── Vocabulary ─────────────────────────────────────────────────────────────
    vocab  = build_vocab(samples, min_freq=cfg['min_vocab_freq'])
    id2tok = {v: k for k, v in vocab.items()}
    print(f'Vocab size: {len(vocab)}')

    # ── Epi priors ─────────────────────────────────────────────────────────────
    if cfg['use_epi_prior']:
        epi_csv = f'{LOCAL_DIR}/{cfg["epi_results_file"]}'
        epi_prior_map, epi_prior_time_map, _ = load_epi_priors(
            epi_csv,
            fdr_threshold=cfg['fdr_threshold'],
            min_n_case=cfg['min_n_case_prior'],
        )
    else:
        epi_prior_map      = {}
        epi_prior_time_map = {}

    # ── LLM evidence embeddings ────────────────────────────────────────────────
    D_EVIDENCE = cfg['d_evidence']
    if cfg['use_llm_evidence']:
        import torch
        emb_path = f'{LOCAL_DIR}/evidence_embedding_map.pt'
        evidence_embedding_map = torch.load(emb_path, map_location='cpu')
        print(f'Evidence embeddings loaded: {len(evidence_embedding_map)} phecodes')
    else:
        evidence_embedding_map = {}

    # ── DataLoaders ────────────────────────────────────────────────────────────
    gen        = torch.Generator().manual_seed(cfg['random_seed'])
    train_size = int(cfg['train_val_split'] * len(samples))
    valid_size = len(samples) - train_size
    train_ds, valid_ds = random_split(samples, [train_size, valid_size],
                                       generator=gen)

    cfn = partial(
        collate_fn_v3,
        vocab                  = vocab,
        epi_prior_map          = epi_prior_map,
        evidence_embedding_map = evidence_embedding_map,
        d_evidence             = D_EVIDENCE,
        max_visits             = cfg['max_visits'],
        max_tokens_per_visit   = cfg['max_tokens_per_visit'],
        epi_prior_time_map     = epi_prior_time_map,
    )
    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'],
                              shuffle=True,  collate_fn=cfn)
    valid_loader = DataLoader(valid_ds, batch_size=cfg['batch_size'],
                              shuffle=False, collate_fn=cfn)

    # ── Class imbalance weight ─────────────────────────────────────────────────
    train_labels   = np.array([samples[i]['label'] for i in train_ds.indices])
    pos_weight_val = max((train_labels == 0).sum() /
                         max((train_labels == 1).sum(), 1), 1.0)
    print(f'pos_weight: {pos_weight_val:.3f}')

    # ── Model ──────────────────────────────────────────────────────────────────
    model = EOCRCTrajTransformerV4(
        vocab_size    = len(vocab),
        d_model       = cfg['d_model'],
        n_heads       = cfg['n_heads'],
        n_layers      = cfg['n_layers'],
        dropout       = cfg['dropout'],
        max_visits    = cfg['max_visits'],
        symptom_heads = cfg['symptom_heads'],
        d_evidence    = D_EVIDENCE,
    ).to(device)
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}')

    # ── Train ──────────────────────────────────────────────────────────────────
    model, best_val, history = train_one_model(
        model          = model,
        train_loader   = train_loader,
        valid_loader   = valid_loader,
        device         = device,
        pos_weight_val = pos_weight_val,
        n_epochs       = cfg['n_epochs'],
        patience       = cfg['patience'],
        learning_rate  = cfg['learning_rate'],
        weight_decay   = cfg['weight_decay'],
        label          = cfg['model_name'],
    )

    # ── Save ───────────────────────────────────────────────────────────────────
    local_ckpt = f'{LOCAL_DIR}/{cfg["ckpt_name"]}'
    gcs_ckpt   = f'{GCS_BUCKET}/{cfg["ckpt_name"]}'
    torch.save(model.state_dict(), local_ckpt)
    subprocess.run(['gsutil', 'cp', local_ckpt, gcs_ckpt], check=True)
    print(f'Saved to {gcs_ckpt} | best val loss: {best_val:.4f}')

    history.to_csv(f'{LOCAL_DIR}/training_history_{cfg["model_name"]}.csv',
                   index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True,
                        help='Path to YAML config file')
    args = parser.parse_args()
    main(args.config)
