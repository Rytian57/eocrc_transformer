"""Register all built-in components into the global registry."""

from models.registry import registry
from models.encodings import (MixedRadixTemporalEncoding,
                               SinusoidalTemporalEncoding,
                               LearnableTemporalEncoding)
from models.gates    import EpiPriorGate, EpiPriorGateV2, IdentityGate
from models.attention import (SymptomInteractionLayer, IdentitySymptomLayer,
                               VisitAttnPool, MeanPool, MaxPool, VisitCLSPool,
                               ReverseResidualAttnPool, TemporalAttnPool,
                               LastVisitPool)
from models.heads    import MLPHead, LinearHead
from models.transformer import EOCRCTrajTransformerV4

# Temporal encodings
registry.register('temporal_encoding', 'mixed_radix',  MixedRadixTemporalEncoding)
registry.register('temporal_encoding', 'sinusoidal',   SinusoidalTemporalEncoding)
registry.register('temporal_encoding', 'learnable',    LearnableTemporalEncoding)

# Token gates
registry.register('token_gate', 'epi_prior_v1', EpiPriorGate)
registry.register('token_gate', 'epi_prior_v2', EpiPriorGateV2)
registry.register('token_gate', 'none',          IdentityGate)

# Symptom layers
registry.register('symptom_layer', 'self_attention', SymptomInteractionLayer)
registry.register('symptom_layer', 'none',            IdentitySymptomLayer)

# Visit pooling
registry.register('visit_pool', 'attention', VisitAttnPool)
registry.register('visit_pool', 'mean',      MeanPool)
registry.register('visit_pool', 'max',       MaxPool)
registry.register('visit_pool', 'cls',       VisitCLSPool)

# Temporal pooling
registry.register('temporal_pool', 'reverse_residual', ReverseResidualAttnPool)
registry.register('temporal_pool', 'attention',         TemporalAttnPool)
registry.register('temporal_pool', 'last',              LastVisitPool)

# Heads
registry.register('classifier_head', 'mlp',    MLPHead)
registry.register('classifier_head', 'linear', LinearHead)

# Full backbone shortcut
registry.register('backbone', 'eocrc_v4', EOCRCTrajTransformerV4)
