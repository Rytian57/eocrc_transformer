"""
Load and align Matching A epidemiological results as transformer priors.

Converts R pipeline output (results_matchingA.csv) into:
  epi_prior_map      : {phecode -> pooled log_OR}
  epi_prior_time_map : {(phecode, time_bucket) -> log_OR}
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Set

# Direct 1:1 mapping from R time_bin labels to transformer TIME_BUCKET tokens
DIRECT_BIN_MAP = {
    '1d-3mo': 'TIME_1D_3MO',
    '3mo-1y': 'TIME_3MO_1Y',
    '1-2y'  : 'TIME_1_2Y',
    '2-3y'  : 'TIME_2_3Y',
    '3-5y'  : 'TIME_3_5Y',
    '5-8y'  : 'TIME_5_8Y',
}


def load_epi_priors(
        csv_path: str,
        fdr_threshold: float = 0.05,
        min_n_case: int = 5,
) -> Tuple[Dict, Dict, Set]:
    """
    Load Matching A Fisher's exact test results and build prior maps.

    Args:
        csv_path      : path to results_matchingA.csv
        fdr_threshold : significance threshold for sig_phecodes_A set
        min_n_case    : minimum case count to use a result as a prior
                        (guards against unstable ORs from tiny cells)

    Returns:
        epi_prior_map      : {phecode_str -> mean log_OR across bins}
        epi_prior_time_map : {(phecode_str, time_bucket) -> log_OR}
        sig_phecodes_A     : set of phecodes with FDR < fdr_threshold
    """
    df = pd.read_csv(csv_path)
    df['phecode'] = df['phecode'].astype(str)

    # Shrink ORs from small cells toward null to prevent noisy priors
    df = df[df['n_case'] >= min_n_case].copy()

    # Convert OR to log scale (clip to prevent log(0))
    df['log_OR'] = np.log(df['OR'].clip(lower=1e-6))

    # Map R time bins to transformer time bucket names
    df['time_bucket'] = df['time_bin'].map(DIRECT_BIN_MAP)

    unmapped = df[df['time_bucket'].isna()]['time_bin'].unique()
    if len(unmapped) > 0:
        print(f'[WARN] Unmapped time_bin values: {unmapped}')
        print(f'       Check DIRECT_BIN_MAP in data/epi_priors.py')

    # Pooled prior: mean log_OR per phecode across all time bins
    epi_prior_map = (
        df.groupby('phecode')['log_OR'].mean().to_dict()
    )

    # Time-stratified prior: one log_OR per (phecode, time_bucket)
    epi_prior_time_map = (
        df.dropna(subset=['time_bucket'])
          .groupby(['phecode', 'time_bucket'])['log_OR']
          .mean()
          .to_dict()
    )

    # Significant phecodes for downstream reporting
    sig_phecodes_A = set(
        df.loc[df['fdr'] < fdr_threshold, 'phecode'].unique()
    )

    print(f'Epi priors loaded: {len(epi_prior_map)} phecodes '
          f'| {len(epi_prior_time_map)} phecode-window pairs '
          f'| {len(sig_phecodes_A)} FDR-significant')

    return epi_prior_map, epi_prior_time_map, sig_phecodes_A
