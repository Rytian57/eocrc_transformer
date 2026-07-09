"""Vocabulary construction."""

from collections import Counter
from typing import Dict, List, Any


def build_vocab(samples: List[Dict[str, Any]],
                min_freq: int = 5) -> Dict[str, int]:
    """Build token vocab from sample list. [PAD]=0, [UNK]=1 always included."""
    c = Counter()
    for s in samples:
        for visit in s['visit_tokens']:
            c.update(visit)
    vocab = {'[PAD]': 0, '[UNK]': 1}
    for tok, freq in c.items():
        if freq >= min_freq and tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab
