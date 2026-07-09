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


def clean_label(x) -> float:
    """Convert caco column value to 0.0 or 1.0. Returns NaN if unrecognized."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, str):
        xl = x.strip().lower()
        if xl in ['1', 'case', 'yes', 'true']:    return 1.0
        if xl in ['0', 'control', 'no', 'false']: return 0.0
        return np.nan
    try:
        v = float(x)
        return v if v in [0.0, 1.0] else np.nan
    except:
        return np.nan


def build_samples(ehr_out: pd.DataFrame,
                  mode   : str = 'case_control') -> List[Dict[str, Any]]:
    """
    Convert ehr_out DataFrame into a list of patient sample dicts.

    Args:
        ehr_out : DataFrame from the data ingestion pipeline.
                  Required columns (case_control):
                      person_id, visit_dates, visit_tokens,
                      indexDate, label (or caco)
                  Required columns (full_ehr):
                      person_id, visit_dates, visit_tokens
                  Optional (enriches token_meta):
                      visit_token_list, visit_source_concept_names,
                      visit_condition_source_values, visit_phecodes,
                      visit_phedescriptions, visit_phegroups

        mode    : 'case_control' — uses indexDate to compute days_to_index
                                   and time buckets; requires label column.
                  'full_ehr'     — no indexDate needed, all visits kept,
                                   time_bucket = TIME_UNKNOWN,
                                   label = 0.0 placeholder (not used for loss).

    Returns:
        List of sample dicts. Each dict:
            person_id    : patient identifier
            visit_tokens : list[list[str]] — per-visit token lists,
                           first token is always the TIME_BUCKET string
            visit_meta   : list[dict] — per-visit metadata
            label        : float (0.0 or 1.0 for case_control; 0.0 for full_ehr)
            indexDate    : ISO date string or None
            mode         : 'case_control' or 'full_ehr'
    """
    assert mode in ('case_control', 'full_ehr'), \
        f"mode must be 'case_control' or 'full_ehr', got '{mode}'"

    samples = []

    for _, row in ehr_out.iterrows():
        person_id = row['person_id']

        # ── Index date ────────────────────────────────────────────────────────
        index_date = row.get('indexDate', pd.NaT)
        try:
            if pd.isna(index_date):
                index_date = None
        except (TypeError, ValueError):
            index_date = None
        if index_date is not None:
            index_date = pd.to_datetime(index_date, errors='coerce')
            if pd.isna(index_date):
                index_date = None

        # ── Label ─────────────────────────────────────────────────────────────
        if mode == 'case_control':
            # Accept either 'label' column (already cleaned) or 'caco' raw
            if 'label' in row.index:
                label = float(row['label'])
            else:
                label = clean_label(row.get('caco', np.nan))
        else:
            label = 0.0   # placeholder — full_ehr training uses no label

        # ── Visit data ────────────────────────────────────────────────────────
        visit_dates  = row['visit_dates']
        visit_tokens = row['visit_tokens']

        # Optional metadata columns — safe fallback to empty lists
        def _safe(col):
            v = row.get(col, [])
            return v if isinstance(v, list) else []

        visit_token_list              = _safe('visit_token_list')
        visit_source_concept_names    = _safe('visit_source_concept_names')
        visit_condition_source_values = _safe('visit_condition_source_values')
        visit_phecodes                = _safe('visit_phecodes')
        visit_phedescriptions         = _safe('visit_phedescriptions')
        visit_phegroups               = _safe('visit_phegroups')

        new_visit_tokens = []
        new_visit_meta   = []

        for i in range(len(visit_dates)):
            dt_str   = visit_dates[i]
            toks     = visit_tokens[i]
            visit_dt = pd.to_datetime(dt_str, errors='coerce')

            # ── Time bucket assignment ─────────────────────────────────────
            if mode == 'case_control' and index_date is not None \
                    and not pd.isna(visit_dt):
                days_to_index = (index_date - visit_dt).days
                time_tok      = make_time_bucket(days_to_index)
            else:
                days_to_index = np.nan
                time_tok      = 'TIME_UNKNOWN'

            # ── Per-token metadata ─────────────────────────────────────────
            token_meta = {}
            if i < len(visit_token_list):
                visit_tl = visit_token_list[i] if isinstance(
                    visit_token_list[i], list) else []
                for j, tok in enumerate(visit_tl):
                    if tok not in token_meta:
                        def _get(lst, idx, default='UNK'):
                            try:
                                return lst[idx] if idx < len(lst) else default
                            except (TypeError, IndexError):
                                return default
                        scn = visit_source_concept_names[i] \
                              if i < len(visit_source_concept_names) else []
                        csv = visit_condition_source_values[i] \
                              if i < len(visit_condition_source_values) else []
                        phc = visit_phecodes[i] \
                              if i < len(visit_phecodes) else []
                        phd = visit_phedescriptions[i] \
                              if i < len(visit_phedescriptions) else []
                        phg = visit_phegroups[i] \
                              if i < len(visit_phegroups) else []
                        token_meta[tok] = {
                            'source_concept_name'   : _get(scn, j),
                            'condition_source_value': _get(csv, j),
                            'phecode'               : _get(phc, j),
                            'phedescription'        : _get(phd, j),
                            'phegroup'              : _get(phg, j),
                        }

            new_visit_tokens.append([time_tok] + toks)
            new_visit_meta.append({
                'visit_date'   : dt_str,
                'days_to_index': (None if pd.isna(days_to_index)
                                  else int(days_to_index)),
                'time_bucket'  : time_tok,
                'token_meta'   : token_meta,
            })

        samples.append({
            'person_id'   : person_id,
            'visit_tokens': new_visit_tokens,
            'visit_meta'  : new_visit_meta,
            'label'       : label,
            'indexDate'   : (
                None if index_date is None
                else index_date.date().isoformat()
                if hasattr(index_date, 'date') else str(index_date)
            ),
            'mode': mode,
        })

    return samples