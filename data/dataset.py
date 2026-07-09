"""
Dataset utilities.

Two modes:
  case_control : binary label (caco 0/1), pre-diagnostic window only
  full_ehr     : all EHR records, no label required, for pre-training
                 or unsupervised trajectory analysis
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional

# Time bin boundaries — match R epi pipeline exactly
TIME_BUCKET_ORDER = [
    'TIME_1D_3MO', 'TIME_3MO_1Y', 'TIME_1_2Y',
    'TIME_2_3Y',   'TIME_3_5Y',   'TIME_5_8Y',
]


def make_time_bucket(days: float) -> str:
    """
    Assign pre-diagnostic time bucket.
    days = (index_date - visit_date).days  → positive = before diagnosis.
    Day 0 excluded. Records beyond 8y → TIME_GT8Y.
    """
    if pd.isna(days):    return 'TIME_UNKNOWN'
    if days < 0:          return 'TIME_AFTER_INDEX'
    if days == 0:         return 'TIME_UNKNOWN'
    elif days <= 90:      return 'TIME_1D_3MO'
    elif days <= 365:     return 'TIME_3MO_1Y'
    elif days <= 730:     return 'TIME_1_2Y'
    elif days <= 1095:    return 'TIME_2_3Y'
    elif days <= 1825:    return 'TIME_3_5Y'
    elif days <= 2920:    return 'TIME_5_8Y'
    else:                 return 'TIME_GT8Y'


_CRC_PREFIXES = [
    'ICD10CM:C18', 'ICD10CM:C19', 'ICD10CM:C20', 'ICD10CM:C21',
    'ICD9CM:153',  'ICD9CM:154',
    'ICD10CM:D01.0', 'ICD10CM:D01.1', 'ICD10CM:D01.2', 'ICD10CM:D01.3',
]


def is_crc_code(tok: str) -> bool:
    """Return True if tok is a CRC/adenoma ICD code (leakage prevention)."""
    if not isinstance(tok, str):
        return False
    return any(tok.startswith(p) for p in _CRC_PREFIXES)


def build_samples(ehr_out: pd.DataFrame,
                  mode   : str = 'case_control') -> List[Dict[str, Any]]:
    """
    Convert ehr_out into a list of patient sample dicts.

    Args:
        ehr_out : DataFrame from the data ingestion pipeline
        mode    : 'case_control' (default) — uses indexDate and caco label
                  'full_ehr'               — uses ALL visits, no label required,
                                             days_to_index filled with NaN

    Returns:
        List of sample dicts ready for DataLoader.

    Sample dict structure:
        person_id    : patient ID
        visit_tokens : list of visits, each a list of tokens
                       (first token = TIME_BUCKET label)
        visit_meta   : list of dicts with per-visit metadata
        label        : 1.0 / 0.0 (case_control) or 0.0 (full_ehr placeholder)
        indexDate    : ISO date string or None
        mode         : 'case_control' or 'full_ehr'
    """
    assert mode in ('case_control', 'full_ehr'), \
        f"mode must be 'case_control' or 'full_ehr', got '{mode}'"

    samples = []

    for _, row in ehr_out.iterrows():
        person_id  = row['person_id']
        index_date = row.get('indexDate', pd.NaT)
        if pd.isna(index_date):
            index_date = None

        # Label
        if mode == 'case_control':
            label = float(row['label'])
        else:
            label = 0.0   # placeholder — not used in full_ehr training

        visit_dates  = row['visit_dates']
        visit_tokens = row['visit_tokens']

        # Metadata columns (may not exist in all pipelines)
        visit_dates_meta              = row.get('visit_dates_meta', [])
        visit_token_list              = row.get('visit_token_list', [])
        visit_source_concept_names    = row.get('visit_source_concept_names', [])
        visit_condition_source_values = row.get('visit_condition_source_values', [])
        visit_phecodes                = row.get('visit_phecodes', [])
        visit_phedescriptions         = row.get('visit_phedescriptions', [])
        visit_phegroups               = row.get('visit_phegroups', [])

        new_visit_tokens = []
        new_visit_meta   = []

        for i in range(len(visit_dates)):
            dt_str   = visit_dates[i]
            toks     = visit_tokens[i]
            visit_dt = pd.to_datetime(dt_str, errors='coerce')

            if mode == 'case_control' and index_date is not None \
                    and not pd.isna(visit_dt):
                days_to_index = (index_date - visit_dt).days
                time_tok      = make_time_bucket(days_to_index)
            else:
                # full_ehr mode: no relative timing, use calendar year instead
                days_to_index = np.nan
                time_tok      = 'TIME_UNKNOWN'

            # Per-token metadata
            token_meta = {}
            if i < len(visit_token_list):
                for j, tok in enumerate(visit_token_list[i]):
                    if tok not in token_meta:
                        def _get(lst, j, default='UNK'):
                            return lst[j] if j < len(lst) else default
                        token_meta[tok] = {
                            'source_concept_name'   : _get(visit_source_concept_names[i],    j),
                            'condition_source_value': _get(visit_condition_source_values[i],  j),
                            'phecode'               : _get(visit_phecodes[i],                 j),
                            'phedescription'        : _get(visit_phedescriptions[i],          j),
                            'phegroup'              : _get(visit_phegroups[i],                j),
                        }

            new_visit_tokens.append([time_tok] + toks)
            new_visit_meta.append({
                'visit_date'   : dt_str,
                'days_to_index': None if pd.isna(days_to_index) else int(days_to_index),
                'time_bucket'  : time_tok,
                'token_meta'   : token_meta,
            })

        samples.append({
            'person_id'   : person_id,
            'visit_tokens': new_visit_tokens,
            'visit_meta'  : new_visit_meta,
            'label'       : label,
            'indexDate'   : (None if index_date is None
                             else index_date.date().isoformat()
                             if hasattr(index_date, 'date') else str(index_date)),
            'mode'        : mode,
        })

    return samples
