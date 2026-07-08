"""Abstract base class defining the EHR connector interface."""

from abc import ABC, abstractmethod
from typing import Dict, List
import pandas as pd


class EHRConnector(ABC):
    """
    Every environment (AoU, WashU, UK Biobank) implements this interface.
    The model pipeline only ever calls these methods — never environment-specific code.
    """

    @abstractmethod
    def get_person_data(self) -> pd.DataFrame:
        """Returns person demographics. Columns: person_id, date_of_birth, sex, race_ethnicity"""
        pass

    @abstractmethod
    def get_cancer_index_dates(self) -> pd.DataFrame:
        """Returns first cancer diagnosis. Columns: person_id, condition_start_date, condition_source_value"""
        pass

    @abstractmethod
    def get_condition_history(self, person_ids: List[int]) -> pd.DataFrame:
        """Returns all condition records. Columns: person_id, condition_start_date,
        condition_source_value, source_concept_name, source_concept_code,
        source_vocabulary, phecode, phedescription, phegroup"""
        pass

    @abstractmethod
    def get_encounter_spans(self) -> pd.DataFrame:
        """Returns EHR date range. Columns: person_id, firstMedicalEncounterDate, lastMedicalEncounterDate"""
        pass

    @abstractmethod
    def get_ibd_dates(self) -> pd.DataFrame:
        """Returns earliest IBD date for exclusion. Columns: person_id, IBD_date"""
        pass

    @abstractmethod
    def get_visit_counts(self, person_ids: List[int],
                         index_dates: Dict[int, str]) -> pd.DataFrame:
        """Returns HU visit counts in 1y before index. Columns: person_id, HUvisit_count"""
        pass

    @abstractmethod
    def save_results(self, df: pd.DataFrame, name: str) -> str:
        """Save results to environment storage. Returns path."""
        pass

    @abstractmethod
    def load_results(self, name: str) -> pd.DataFrame:
        """Load previously saved results."""
        pass
