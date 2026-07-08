"""WashU EHR connector — reads from pre-exported CSVs or SQL Server."""

import os
import pandas as pd
from typing import Dict, List
from .base import EHRConnector


class WashUConnector(EHRConnector):
    """
    WashU EHR (Epic/OMOP) connector.
    Reads from pre-exported CSV files on /storage1/ or SQL Server directly.
    Set use_sql: true in config for direct DB connection.
    """

    def __init__(self, config: dict):
        self.data_dir   = config['washu']['data_dir']
        self.output_dir = config['washu']['output_dir']
        self.use_sql    = config['washu'].get('use_sql', False)
        os.makedirs(self.output_dir, exist_ok=True)

        if self.use_sql:
            import pyodbc
            self.conn = pyodbc.connect(config['washu']['sql_connection_string'])
            print('WashU SQL Server connected')
        else:
            print(f'WashU connector | data_dir: {self.data_dir}')

    def _csv(self, filename: str, **kwargs) -> pd.DataFrame:
        return pd.read_csv(os.path.join(self.data_dir, filename), **kwargs)

    def get_person_data(self) -> pd.DataFrame:
        if self.use_sql:
            return pd.read_sql("""
                SELECT person_id, birth_datetime AS date_of_birth,
                       gender_source_value AS sex_at_birth,
                       race_source_value AS race,
                       ethnicity_source_value AS ethnicity
                FROM dbo.person
            """, self.conn)
        return self._csv('person.csv', parse_dates=['date_of_birth'])

    def get_cancer_index_dates(self) -> pd.DataFrame:
        df = self._csv('cancer_cases.csv', parse_dates=['condition_start_date'])
        return (df.sort_values('condition_start_date')
                  .groupby('person_id').first().reset_index())

    def get_condition_history(self, person_ids: List[int]) -> pd.DataFrame:
        if self.use_sql:
            ids = ','.join(map(str, person_ids))
            return pd.read_sql(f"""
                SELECT DISTINCT co.person_id, co.condition_start_date,
                    co.condition_source_value,
                    c.concept_name  AS source_concept_name,
                    c.concept_code  AS source_concept_code,
                    c.vocabulary_id AS source_vocabulary
                FROM dbo.condition_occurrence co
                INNER JOIN dbo.concept c
                    ON co.condition_source_concept_id = c.concept_id
                WHERE co.person_id IN ({ids})
            """, self.conn, parse_dates=['condition_start_date'])
        df = self._csv('condition_history.csv',
                       parse_dates=['condition_start_date'])
        return df[df['person_id'].isin(person_ids)]

    def get_encounter_spans(self) -> pd.DataFrame:
        return self._csv('encounter_spans.csv',
                         parse_dates=['firstMedicalEncounterDate',
                                      'lastMedicalEncounterDate'])

    def get_ibd_dates(self) -> pd.DataFrame:
        return self._csv('ibd_dates.csv', parse_dates=['IBD_date'])

    def get_visit_counts(self, person_ids: List[int],
                         index_dates: Dict[int, str]) -> pd.DataFrame:
        df = self._csv('visit_counts.csv')
        return df[df['person_id'].isin(person_ids)]

    def save_results(self, df: pd.DataFrame, name: str) -> str:
        path = os.path.join(self.output_dir, f'{name}.csv')
        df.to_csv(path, index=False)
        print(f'Saved: {path}')
        return path

    def load_results(self, name: str) -> pd.DataFrame:
        return pd.read_csv(os.path.join(self.output_dir, f'{name}.csv'))
