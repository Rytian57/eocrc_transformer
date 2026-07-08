"""
Register all built-in components into the global registry.
Import this module to make all components available.
"""

from models.registry import registry

# Temporal encodings
from models.encodings import (MixedRadixTemporalEncoding,
                               SinusoidalTemporalEncoding,
                               LearnableTemporalEncoding)
registry.register('temporal_encoding', 'mixed_radix', MixedRadixTemporalEncoding)
registry.register('temporal_encoding', 'sinusoidal',  SinusoidalTemporalEncoding)
registry.register('temporal_encoding', 'learnable',   LearnableTemporalEncoding)

# Token gates
from models.gates import EpiPriorGate, EpiPriorGateV2, IdentityGate
registry.register('token_gate', 'epi_prior_v1', EpiPriorGate)
registry.register('token_gate', 'epi_prior_v2', EpiPriorGateV2)
registry.register('token_gate', 'none',          IdentityGate)

# Symptom layers
from models.attention import SymptomInteractionLayer, IdentitySymptomLayer
registry.register('symptom_layer', 'self_attention', SymptomInteractionLayer)
registry.register('symptom_layer', 'none',            IdentitySymptomLayer)

# Visit pooling
from models.attention import VisitAttnPool, MeanPool, MaxPool, VisitCLSPool
registry.register('visit_pool', 'attention', VisitAttnPool)
registry.register('visit_pool', 'mean',      MeanPool)
registry.register('visit_pool', 'max',       MaxPool)
registry.register('visit_pool', 'cls',       VisitCLSPool)

# Temporal pooling
from models.attention import (ReverseResidualAttnPool,
                               TemporalAttnPool, LastVisitPool)
registry.register('temporal_pool', 'reverse_residual', ReverseResidualAttnPool)
registry.register('temporal_pool', 'attention',         TemporalAttnPool)
registry.register('temporal_pool', 'last',              LastVisitPool)

# Classification heads
from models.heads import MLPHead, LinearHead
registry.register('classifier_head', 'mlp',    MLPHead)
registry.register('classifier_head', 'linear', LinearHead)

# Full backbones
from models.transformer import EOCRCTrajTransformerV4
registry.register('backbone', 'eocrc_v4', EOCRCTrajTransformerV4)
