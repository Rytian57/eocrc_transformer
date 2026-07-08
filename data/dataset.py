"""
Dataset utilities: time bucket assignment, CRC code filtering,
and sample list construction from ehr_out DataFrame.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any


# ── Time bucket boundaries — must match R epi pipeline exactly ───────────────
TIME_BUCKET_ORDER = [
    'TIME_1D_3MO', 'TIME_3MO_1Y', 'TIME_1_2Y',
    'TIME_2_3Y',   'TIME_3_5Y',   'TIME_5_8Y',
]


def make_time_bucket(days: float) -> str:
    """
    Assign a pre-diagnostic time window label to a days_to_index value.

    Boundaries match R Matching A pipeline (bin_order):
        1d-3mo : 1    to 90   days  -> TIME_1D_3MO
        3mo-1y : 91   to 365  days  -> TIME_3MO_1Y
        1-2y   : 366  to 730  days  -> TIME_1_2Y
        2-3y   : 731  to 1095 days  -> TIME_2_3Y
        3-5y   : 1096 to 1825 days  -> TIME_3_5Y
        5-8y   : 1826 to 2920 days  -> TIME_5_8Y

    Day 0 is excluded (index date itself).
    Records beyond 8 years -> TIME_GT8Y (excluded from analysis).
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


# CRC ICD codes to exclude from symptom token lists (leakage prevention)
_CRC_PREFIXES = [
    'ICD10CM:C18', 'ICD10CM:C19', 'ICD10CM:C20', 'ICD10CM:C21',
    'ICD9CM:153',  'ICD9CM:154',
    'ICD10CM:D01.0', 'ICD10CM:D01.1', 'ICD10CM:D01.2', 'ICD10CM:D01.3',
]


def is_crc_code(tok: str) -> bool:
    """Return True if tok is a CRC or adenoma ICD code."""
    if not isinstance(tok, str):
        return False
    return any(tok.startswith(p) for p in _CRC_PREFIXES)


def build_samples(ehr_out: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Convert ehr_out DataFrame into a list of patient sample dicts.

    Each sample contains:
        person_id   : patient identifier
        visit_tokens: list of visits, each a list of tokens
                      (first token = time bucket label)
        visit_meta  : list of dicts with visit-level metadata
        label       : 1.0 = case, 0.0 = control
        indexDate   : ISO date string of index date

    Args:
        ehr_out: DataFrame with columns produced by the data ingestion
                 pipeline (visit_tokens, visit_meta, indexDate, label, etc.)

    Returns:
        List of patient sample dicts ready for DataLoader
    """
    samples = []

    for _, row in ehr_out.iterrows():
        person_id  = row['person_id']
        label      = float(row['label'])
        index_date = row['indexDate']
        visit_dates  = row['visit_dates']
        visit_tokens = row['visit_tokens']

        visit_dates_meta              = row['visit_dates_meta']
        visit_token_list              = row['visit_token_list']
        visit_source_concept_names    = row['visit_source_concept_names']
        visit_condition_source_values = row['visit_condition_source_values']
        visit_phecodes                = row['visit_phecodes']
        visit_phedescriptions         = row['visit_phedescriptions']
        visit_phegroups               = row['visit_phegroups']

        new_visit_tokens = []
        new_visit_meta   = []

        for i in range(len(visit_dates)):
            dt_str   = visit_dates[i]
            toks     = visit_tokens[i]
            visit_dt = pd.to_datetime(dt_str, errors='coerce')

            if pd.isna(index_date) or pd.isna(visit_dt):
                days_to_index = np.nan
                time_tok      = 'TIME_UNKNOWN'
            else:
                days_to_index = (index_date - visit_dt).days
                time_tok      = make_time_bucket(days_to_index)

            # Build per-token metadata for this visit
            token_meta = {}
            if i < len(visit_token_list):
                for j, tok in enumerate(visit_token_list[i]):
                    if tok not in token_meta:
                        def _get(lst, j):
                            return lst[j] if j < len(lst) else 'UNK'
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
            'indexDate'   : (None if pd.isna(index_date)
                             else index_date.date().isoformat()),
        })

    return samples
