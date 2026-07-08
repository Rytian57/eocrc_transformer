"""
HuggingFace model adapters.
Wraps HF encoder models as backbones or temporal encodings.
"""

import torch
import torch.nn as nn


class HuggingFaceBackbone(nn.Module):
    """Any HuggingFace encoder model as full backbone."""

    def __init__(self, d_model: int,
                 hf_model_name: str  = 'emilyalsentzer/Bio_ClinicalBERT',
                 hf_freeze    : bool = False,
                 hf_cache_dir : str  = '/home/jupyter/hf_cache',
                 **kwargs):
        super().__init__()
        from transformers import AutoModel, AutoConfig
        self.cfg     = AutoConfig.from_pretrained(hf_model_name,
                                                   cache_dir=hf_cache_dir)
        self.encoder = AutoModel.from_pretrained(hf_model_name,
                                                  cache_dir=hf_cache_dir)
        self.d_hf    = self.cfg.hidden_size
        if hf_freeze:
            for p in self.encoder.parameters():
                p.requires_grad = False
        self.proj = (nn.Linear(self.d_hf, d_model)
                     if self.d_hf != d_model else nn.Identity())
        print(f'HuggingFace backbone: {hf_model_name} | frozen={hf_freeze}')

    def forward(self, input_ids, attention_mask, **kwargs):
        out = self.encoder(input_ids=input_ids,
                           attention_mask=attention_mask)
        return self.proj(out.last_hidden_state[:, 0, :])


class HuggingFaceTemporalEncoding(nn.Module):
    """Use HuggingFace positional embeddings as temporal encoding."""

    def __init__(self, d_model: int,
                 hf_model_name: str = 'giacomoranieri/medbert-base-uncased',
                 hf_cache_dir : str = '/home/jupyter/hf_cache',
                 max_position : int = 512,
                 **kwargs):
        super().__init__()
        import math
        from transformers import AutoModel
        hf = AutoModel.from_pretrained(hf_model_name, cache_dir=hf_cache_dir)
        pos_w        = hf.embeddings.position_embeddings.weight.data
        self.pos_emb = nn.Embedding.from_pretrained(pos_w, freeze=True)
        self.d_hf    = pos_w.shape[1]
        self.proj    = (nn.Linear(self.d_hf, d_model)
                        if self.d_hf != d_model else nn.Identity())
        self.max_pos = max_position
        self._max_log = math.log1p(2920)
        del hf

    def forward(self, days_tensor):
        import math, torch
        log_d   = torch.log1p(days_tensor.float().clamp(min=0))
        pos_ids = (log_d / self._max_log * (self.max_pos-1)
                   ).long().clamp(0, self.max_pos-1)
        return self.proj(self.pos_emb(pos_ids))


def register_huggingface_components():
    from models.registry import registry
    registry.register('backbone',
                       'huggingface', HuggingFaceBackbone,
                       requires=['transformers'])
    registry.register('temporal_encoding',
                       'huggingface_pos', HuggingFaceTemporalEncoding,
                       requires=['transformers'])
    print('HuggingFace components registered.')
