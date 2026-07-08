"""Vocabulary construction from sample lists."""

from collections import Counter
from typing import Dict, List, Any


def build_vocab(samples: List[Dict[str, Any]],
                min_freq: int = 5) -> Dict[str, int]:
    """
    Build a token vocabulary from all visit tokens in the sample list.

    Args:
        samples  : list of patient sample dicts
        min_freq : minimum frequency for a token to be included

    Returns:
        vocab dict mapping token string -> integer ID
        [PAD] = 0, [UNK] = 1 are always included
    """
    c = Counter()
    for s in samples:
        for visit in s['visit_tokens']:
            c.update(visit)

    vocab = {'[PAD]': 0, '[UNK]': 1}
    for tok, freq in c.items():
        if freq >= min_freq and tok not in vocab:
            vocab[tok] = len(vocab)

    return vocab
