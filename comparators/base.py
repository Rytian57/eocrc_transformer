"""
Abstract base class for all comparators.
Every comparator — logistic regression, XGBoost, RETAIN, standard transformer —
implements this interface so the comparison runner treats them identically.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd


class BaseComparator(ABC):
    """
    All comparators must implement fit() and predict_proba().
    The comparison runner calls these two methods on every model
    and computes the same metric suite for each.

    Args:
        config : full experiment config dict
        name   : human-readable name shown in results table
    """

    def __init__(self, config: Dict[str, Any], name: str):
        self.config = config
        self.name   = name

    @abstractmethod
    def fit(self, samples: list, train_indices: list) -> 'BaseComparator':
        """
        Train on the training split.

        Args:
            samples       : full sample list (same as transformer pipeline)
            train_indices : indices into samples for training set
        Returns:
            self (for chaining)
        """
        pass

    @abstractmethod
    def predict_proba(self, samples: list,
                      indices: list) -> np.ndarray:
        """
        Predict case probability for a set of samples.

        Args:
            samples : full sample list
            indices : indices to predict on
        Returns:
            (n_samples,) array of predicted probabilities
        """
        pass

    def get_labels(self, samples: list, indices: list) -> np.ndarray:
        """Helper: extract true labels for given indices."""
        return np.array([float(samples[i]['label']) for i in indices])
