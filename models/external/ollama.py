"""
Ollama adapter for clinical evidence encoding.
Runs against a local Ollama server — no patient data leaves the machine.
Only use for encoding aggregate clinical evidence text (phecode descriptions,
OR estimates) — never individual patient records.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List


class OllamaEvidenceEncoder(nn.Module):
    """
    Encodes clinical evidence text via a local Ollama embedding model.
    Produces dense vectors for EpiPriorGateV2's prior_evidence input.
    FROZEN — embeddings are precomputed, not computed during training.
    """

    def __init__(self, d_model: int,
                 ollama_model   : str = 'llama3',
                 ollama_base_url: str = 'http://localhost:11434',
                 **kwargs):
        super().__init__()
        self.model    = ollama_model
        self.base_url = ollama_base_url
        # Probe dimension
        test = self._embed(['test'])
        self.d_emb = len(test[0])
        self.proj  = nn.Linear(self.d_emb, d_model)
        print(f'Ollama encoder: {ollama_model} | d_emb={self.d_emb}')

    def _embed(self, texts: List[str]) -> List[List[float]]:
        import requests
        out = []
        for t in texts:
            r = requests.post(f'{self.base_url}/api/embeddings',
                              json={'model': self.model, 'prompt': t},
                              timeout=30)
            r.raise_for_status()
            out.append(r.json()['embedding'])
        return out

    def encode_texts(self, texts: List[str],
                     batch_size: int = 16) -> torch.Tensor:
        """Precompute embeddings for a list of clinical evidence strings."""
        all_emb = []
        for i in range(0, len(texts), batch_size):
            all_emb.extend(self._embed(texts[i:i+batch_size]))
        return torch.tensor(np.array(all_emb), dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def register_ollama_components():
    from models.registry import registry
    registry.register('evidence_encoder', 'ollama',
                       OllamaEvidenceEncoder,
                       requires=['requests'])
    print('Ollama components registered.')
