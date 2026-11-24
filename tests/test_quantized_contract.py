"""INT4 public contract, independent oracles and state lifecycle regressions."""
import copy
import io
from unittest.mock import Mock

import pytest
import torch
import dandan_ops as ops


@pytest.mark.parametrize("k", [1, 7, 8, 9, 63, 64, 65, 127, 128, 129])
@pytest.mark.parametrize("kind", ["zero", "constant", "positive", "negative", "tiny", "large"])
def test_quantization_edges(k, kind):
    torch.manual_seed(k)
    w = torch.randn(3, k)
    if kind == "zero": w.zero_()
    elif kind == "constant": w.fill_(2.5)
    elif kind == "positive": w.abs_()
    elif kind == "negative": w = -w.abs()
    elif kind == "tiny": w *= 1e-39
    elif kind == "large": w *= 1e30
    q, s, z = ops.quantize_int4(w)
    packed = ops.pack_int4(q)
    assert torch.equal(ops.unpack_int4(packed, k), q)
    assert torch.isfinite(s).all() and (s > 0).all()
    restored = ops.dequantize_int4(packed, s, z, k)
    assert torch.isfinite(restored).all()
    # Independently reconstruct by K->group indices, not the implementation loop.
    group = torch.arange(k) // 64
    expected = (q.float() - z[:, group].float()) * s[:, group]
    torch.testing.assert_close(restored, expected, rtol=0, atol=0)
    if kind == "zero": assert torch.count_nonzero(restored) == 0
    elif kind != "tiny":
        assert ((restored.double() - w.double()).abs() <= s[:, group].double() * 1.01 + 1e-6).all()


def test_packed_word_bit_order_independent():
    q = torch.tensor([[0,1,2,3,4,5,6,15,9]], dtype=torch.uint8)
    words = ops.pack_int4(q)
    assert words.tolist() == [[0xF6543210 - 2**32, 9]]
    assert torch.equal(ops.unpack_int4(words, 9), q)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_reject_nonfinite_weight(bad):
    with pytest.raises(ValueError, match="finite"):
        ops.quantize_int4(torch.tensor([[0., bad]]))


@pytest.mark.parametrize("group", [0, -1, True, None, 1.5])
def test_invalid_group(group):
    with pytest.raises(ValueError, match="positive integer"):
        ops.quantize_int4(torch.ones(1, 8), group_size=group)


def test_bf16_quantization_uses_fp32_scales():
    weight = torch.randn(3, 67, dtype=torch.bfloat16)
    for actual, expected in zip(ops.quantize_int4(weight), ops.quantize_int4(weight.float())):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
