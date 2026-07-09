import torch, pytest
from models.encodings import (MixedRadixTemporalEncoding,
                               SinusoidalTemporalEncoding,
                               LearnableTemporalEncoding)

def test_mixed_radix_shape():
    enc = MixedRadixTemporalEncoding(d_model=256)
    assert enc(torch.zeros(4, 60)).shape == (4, 60, 256)

def test_mixed_radix_bad_dmodel():
    with pytest.raises(AssertionError):
        MixedRadixTemporalEncoding(d_model=102)

def test_mixed_radix_no_nan():
    enc  = MixedRadixTemporalEncoding(d_model=256)
    days = torch.randint(0, 3000, (8, 60)).float()
    assert not torch.isnan(enc(days)).any()

def test_sinusoidal_shape():
    enc = SinusoidalTemporalEncoding(d_model=256)
    assert enc(torch.zeros(4, 60)).shape == (4, 60, 256)

def test_learnable_shape():
    enc = LearnableTemporalEncoding(d_model=256)
    assert enc(torch.zeros(4, 60)).shape == (4, 60, 256)

def test_negative_days_clipped():
    enc  = MixedRadixTemporalEncoding(d_model=256)
    neg  = torch.full((2, 10), -5.0)
    zero = torch.zeros(2, 10)
    assert torch.allclose(enc(neg), enc(zero))
