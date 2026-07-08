"""
Collate functions for DataLoader.

collate_fn_v3        : builds x, visit_mask, days_matrix,
                       prior_scalar, prior_evidence tensors
build_evidence_tensor: constructs the LLM evidence matrix per batch
"""

import torch
import numpy as np
from typing import Dict, List, Any, Optional, Tuple


def build_evidence_tensor(
        raw_tokens         : List,
        raw_visit_meta     : List,
        epi_prior_map      : Dict,
        evidence_embedding_map: Dict,
        d_evidence         : int,
        max_visits         : int,
        max_tokens_per_visit: int,
        epi_prior_time_map : Optional[Dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build prior_scalar and prior_evidence tensors for a batch.

    Args:
        raw_tokens          : list of per-patient visit token lists
        raw_visit_meta      : list of per-patient visit metadata
        epi_prior_map       : {phecode -> pooled log_OR}
        evidence_embedding_map: {phecode -> (d_evidence,) tensor}
        d_evidence          : LLM embedding dimension
        max_visits          : padded sequence length
        max_tokens_per_visit: padded token count per visit
        epi_prior_time_map  : {(phecode, time_bucket) -> log_OR} optional

    Returns:
        prior_scalar   : (B, max_visits, max_tokens_per_visit)
        prior_evidence : (B, max_visits, max_tokens_per_visit, d_evidence)
    """
    B = len(raw_tokens)
    prior_scalar   = torch.zeros(B, max_visits, max_tokens_per_visit)
    prior_evidence = torch.zeros(B, max_visits, max_tokens_per_visit, d_evidence)

    for i, (pt, pm) in enumerate(zip(raw_tokens, raw_visit_meta)):
        start = max_visits - len(pt)
        for lj, (vt, vm) in enumerate(zip(pt, pm)):
            t           = start + lj
            time_bucket = vm.get('time_bucket', 'UNK')
            for k, tok in enumerate(vt[:max_tokens_per_visit]):
                ph = str(vm.get('token_meta', {})
                           .get(tok, {})
                           .get('phecode', 'UNK'))

                # Scalar prior: time-stratified if available, else pooled
                log_or = None
                if epi_prior_time_map:
                    log_or = epi_prior_time_map.get((ph, time_bucket))
                if log_or is None:
                    log_or = epi_prior_map.get(ph, 0.0)
                prior_scalar[i, t, k] = log_or

                # LLM evidence embedding
                if ph in evidence_embedding_map:
                    prior_evidence[i, t, k] = evidence_embedding_map[ph]

    return prior_scalar, prior_evidence


def collate_fn_v3(
        batch                 : List[Dict[str, Any]],
        vocab                 : Dict[str, int],
        epi_prior_map         : Dict,
        evidence_embedding_map: Dict,
        d_evidence            : int,
        max_visits            : int   = 60,
        max_tokens_per_visit  : int   = 64,
        epi_prior_time_map    : Optional[Dict] = None,
) -> Tuple:
    """
    Collate function for V4 model.

    Returns a 9-tuple:
        x, visit_mask, labels,
        raw_tokens, raw_visit_meta, patient_ids,
        days_matrix, prior_scalar, prior_evidence
    """
    B           = len(batch)
    labels      = torch.tensor([float(s['label']) for s in batch],
                               dtype=torch.float32)
    x           = torch.zeros((B, max_visits, max_tokens_per_visit),
                              dtype=torch.long)
    visit_mask  = torch.zeros((B, max_visits), dtype=torch.bool)
    days_matrix = torch.zeros((B, max_visits), dtype=torch.float32)
    raw_tokens, raw_visit_meta, patient_ids = [], [], []

    for i, s in enumerate(batch):
        patient_ids.append(s.get('person_id', None))
        visits    = s['visit_tokens'][-max_visits:]
        metas     = s['visit_meta'][-max_visits:]
        start_idx = max_visits - len(visits)
        tv, tm    = [], []

        for j, (visit, meta) in enumerate(zip(visits, metas)):
            t    = start_idx + j
            toks = visit[:max_tokens_per_visit]
            tv.append(toks); tm.append(meta)
            visit_mask[i, t] = True

            ids = [vocab.get(tok, vocab['[UNK]']) for tok in toks]
            if ids:
                x[i, t, :len(ids)] = torch.tensor(ids, dtype=torch.long)

            days = meta.get('days_to_index', None)
            days_matrix[i, t] = max(0, days) if days is not None else 0

        raw_tokens.append(tv)
        raw_visit_meta.append(tm)

    prior_scalar, prior_evidence = build_evidence_tensor(
        raw_tokens, raw_visit_meta,
        epi_prior_map, evidence_embedding_map, d_evidence,
        max_visits, max_tokens_per_visit,
        epi_prior_time_map=epi_prior_time_map,
    )

    return (x, visit_mask, labels, raw_tokens, raw_visit_meta,
            patient_ids, days_matrix, prior_scalar, prior_evidence)
