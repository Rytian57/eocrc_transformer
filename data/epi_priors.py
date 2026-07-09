"""Load Matching A results as epi priors for EpiPriorGate."""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Set

DIRECT_BIN_MAP = {
    '1d-3mo': 'TIME_1D_3MO',
    '3mo-1y': 'TIME_3MO_1Y',
    '1-2y'  : 'TIME_1_2Y',
    '2-3y'  : 'TIME_2_3Y',
    '3-5y'  : 'TIME_3_5Y',
    '5-8y'  : 'TIME_5_8Y',
}


def load_epi_priors(csv_path     : str,
                    fdr_threshold: float = 0.05,
                    min_n_case   : int   = 5,
                    ) -> Tuple[Dict, Dict, Set]:
    """
    Load Matching A results and build prior maps.

    Returns:
        epi_prior_map      : {phecode -> mean log_OR}
        epi_prior_time_map : {(phecode, time_bucket) -> log_OR}
        sig_phecodes       : set of FDR-significant phecodes
    """
    df = pd.read_csv(csv_path)
    df['phecode'] = df['phecode'].astype(str)
    df = df[df['n_case'] >= min_n_case].copy()
    df['log_OR'] = np.log(df['OR'].clip(lower=1e-6))
    df['time_bucket'] = df['time_bin'].map(DIRECT_BIN_MAP)

    unmapped = df[df['time_bucket'].isna()]['time_bin'].unique()
    if len(unmapped):
        print(f'[WARN] Unmapped time_bin: {unmapped}')

    epi_prior_map = df.groupby('phecode')['log_OR'].mean().to_dict()
    epi_prior_time_map = (
        df.dropna(subset=['time_bucket'])
          .groupby(['phecode', 'time_bucket'])['log_OR']
          .mean().to_dict()
    )
    sig_phecodes = set(df.loc[df['fdr'] < fdr_threshold, 'phecode'].unique())

    print(f'Epi priors: {len(epi_prior_map)} phecodes | '
          f'{len(epi_prior_time_map)} phecode-window pairs | '
          f'{len(sig_phecodes)} FDR<{fdr_threshold}')
    return epi_prior_map, epi_prior_time_map, sig_phecodes
