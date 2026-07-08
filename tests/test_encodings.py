"""Unit tests for MixedRadixTemporalEncoding."""

import math
import torch
import pytest
from models.encodings import MixedRadixTemporalEncoding


def test_output_shape():
    enc = MixedRadixTemporalEncoding(d_model=256)
    days = torch.zeros(4, 60)
    out  = enc(days)
    assert out.shape == (4, 60, 256), f"Expected (4,60,256), got {out.shape}"


def test_d_model_not_divisible_by_4_raises():
    # 102 % 4 == 2 — genuinely not divisible by 4
    with pytest.raises(AssertionError):
        MixedRadixTemporalEncoding(d_model=102)


def test_different_days_give_different_encoding():
    enc  = MixedRadixTemporalEncoding(d_model=256)
    d1   = torch.tensor([[30.0, 90.0]])
    d2   = torch.tensor([[365.0, 730.0]])
    out1 = enc(d1)
    out2 = enc(d2)
    assert not torch.allclose(out1, out2), "Different days should give different encodings"


def test_negative_days_clipped_to_zero():
    enc   = MixedRadixTemporalEncoding(d_model=256)
    neg   = torch.tensor([[-10.0, -1.0]])
    zero  = torch.tensor([[0.0, 0.0]])
    assert torch.allclose(enc(neg), enc(zero)), \
        "Negative days should be clipped to 0 and give same encoding as 0"


def test_scales_are_learnable():
    enc = MixedRadixTemporalEncoding(d_model=256)
    assert enc.scales.requires_grad, "scales should be a learnable parameter"


def test_no_nan_in_output():
    enc  = MixedRadixTemporalEncoding(d_model=256)
    days = torch.randint(0, 3000, (8, 60)).float()
    out  = enc(days)
    assert not torch.isnan(out).any(), "Output should contain no NaNs"
