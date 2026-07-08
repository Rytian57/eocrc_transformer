"""All of Us / BigQuery connector."""

import os
import pandas as pd
from typing import Dict, List
from .base import EHRConnector


class AoUConnector(EHRConnector):
    """All of Us Researcher Workbench — BigQuery + GCS."""

    def __init__(self, config: dict):
        self.dataset    = config['aou']['dataset']
        self.gcs_bucket = config['aou']['gcs_bucket']
        self.project    = os.environ.get('GOOGLE_PROJECT', '')
        from google.cloud import bigquery
        self.client = bigquery.Client(project=self.project)
        print(f'AoU connector | dataset: {self.dataset}')

    def _q(self, sql: str) -> pd.DataFrame:
        return self.client.query(sql).to_dataframe()

    def get_person_data(self) -> pd.DataFrame:
        return self._q(f"""
            SELECT person.PERSON_ID AS person_id,
                   person.BIRTH_DATETIME AS date_of_birth,
                   p_sex.concept_name AS sex_at_birth,
                   p_race.concept_name AS race,
                   p_eth.concept_name AS ethnicity
            FROM `{self.dataset}.person` person
            LEFT JOIN `{self.dataset}.concept` p_sex
                ON person.sex_at_birth_concept_id = p_sex.concept_id
            LEFT JOIN `{self.dataset}.concept` p_race
                ON person.race_concept_id = p_race.concept_id
            LEFT JOIN `{self.dataset}.concept` p_eth
                ON person.ethnicity_concept_id = p_eth.concept_id
        """)

    def get_cancer_index_dates(self) -> pd.DataFrame:
        sql = f"""
            SELECT DISTINCT co.person_id, co.condition_start_date,
                            co.condition_source_value, c.concept_name
            FROM `{self.dataset}.condition_occurrence` co
            INNER JOIN `{self.dataset}.concept` c
                ON co.condition_source_concept_id = c.concept_id
            WHERE (c.VOCABULARY_ID = 'ICD10CM'
                   AND co.condition_source_value REGEXP r'^C(1[8-9]|20|21)')
               OR (c.VOCABULARY_ID = 'ICD9CM'
                   AND co.condition_source_value REGEXP r'^15[3-4]')
        """
        df = self._q(sql)
        return (df.sort_values('condition_start_date')
                  .groupby('person_id').first().reset_index())

    def get_condition_history(self, person_ids: List[int]) -> pd.DataFrame:
        chunks = [person_ids[i:i+1000] for i in range(0, len(person_ids), 1000)]
        results = []
        for chunk in chunks:
            ids = ','.join(map(str, chunk))
            results.append(self._q(f"""
                SELECT DISTINCT co.person_id, co.condition_start_date,
                    co.condition_source_value,
                    c.concept_name  AS source_concept_name,
                    c.concept_code  AS source_concept_code,
                    c.vocabulary_id AS source_vocabulary
                FROM `{self.dataset}.condition_occurrence` co
                INNER JOIN `{self.dataset}.concept` c
                    ON co.condition_source_concept_id = c.concept_id
                WHERE co.person_id IN ({ids})
            """))
        return pd.concat(results, ignore_index=True)

    def get_encounter_spans(self) -> pd.DataFrame:
        tables = [
            ('condition_occurrence', 'condition_start_date'),
            ('visit_occurrence',     'visit_start_date'),
            ('drug_exposure',        'drug_exposure_start_date'),
            ('measurement',          'measurement_date'),
        ]
        parts = []
        for tbl, col in tables:
            parts.append(self._q(f"""
                SELECT person_id, MIN({col}) AS minDate, MAX({col}) AS maxDate
                FROM `{self.dataset}.{tbl}` GROUP BY person_id
            """))
        all_spans = pd.concat(parts)
        return (all_spans.groupby('person_id')
                .agg(firstMedicalEncounterDate=('minDate', 'min'),
                     lastMedicalEncounterDate=('maxDate', 'max'))
                .reset_index())

    def get_ibd_dates(self) -> pd.DataFrame:
        ids = ','.join(str(x) for x in [
            1569610,1569613,1569617,1569619,1569620,1569630,1569632,
            44819799,44820945,44820946,44822028,44822029,44825522,
            44827872,44829046,44830157,44830158,44831313,44833647,
            44834811,44837172,44837173
        ])
        return self._q(f"""
            SELECT co.person_id, MIN(co.condition_start_date) AS IBD_date
            FROM `{self.dataset}.condition_occurrence` co
            WHERE co.condition_source_concept_id IN ({ids})
            GROUP BY co.person_id
        """)

    def get_visit_counts(self, person_ids: List[int],
                         index_dates: Dict[int, str]) -> pd.DataFrame:
        chunks = [person_ids[i:i+500] for i in range(0, len(person_ids), 500)]
        parts  = []
        for chunk in chunks:
            ids = ','.join(map(str, chunk))
            parts.append(self._q(f"""
                SELECT person_id, visit_start_date
                FROM `{self.dataset}.visit_occurrence`
                WHERE person_id IN ({ids})
                  AND visit_concept_id IN (9201, 9202, 9203)
            """))
        visits = pd.concat(parts)
        visits['visit_start_date'] = pd.to_datetime(visits['visit_start_date'])
        counts = []
        for pid in person_ids:
            idx = pd.to_datetime(index_dates.get(pid))
            if idx is None:
                counts.append({'person_id': pid, 'HUvisit_count': 0})
                continue
            mask = ((visits['person_id'] == pid) &
                    (visits['visit_start_date'] < idx) &
                    (visits['visit_start_date'] >= idx - pd.Timedelta(days=365)))
            counts.append({'person_id': pid,
                           'HUvisit_count': visits[mask]['visit_start_date'].nunique()})
        return pd.DataFrame(counts)

    def save_results(self, df: pd.DataFrame, name: str) -> str:
        import subprocess
        local = f'/tmp/{name}.csv'
        gcs   = f'{self.gcs_bucket}/{name}.csv'
        df.to_csv(local, index=False)
        subprocess.run(['gsutil', 'cp', local, gcs], check=True)
        return gcs

    def load_results(self, name: str) -> pd.DataFrame:
        import subprocess
        local = f'/tmp/{name}.csv'
        subprocess.run(['gsutil', 'cp',
                        f'{self.gcs_bucket}/{name}.csv', local], check=True)
        return pd.read_csv(local)
