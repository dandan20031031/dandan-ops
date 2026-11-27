"""INT4 storage bridge and the QuantizedLinear baseline contract."""
import pytest
import torch

import dandan_ops as ops


def test_pack_unpack_roundtrip_with_tail():
    values = torch.randint(0, 16, (3, 65), dtype=torch.uint8)
    packed = ops.pack_int4(values)
    assert packed.shape == (3, 9) and packed.dtype == torch.int32
    torch.testing.assert_close(ops.unpack_int4(packed, 65), values)
    torch.testing.assert_close(ops.unpack_int4(packed)[:, :65], values)


def test_pack_rejects_out_of_range_and_wrong_dtype():
    with pytest.raises(ValueError):
        ops.pack_int4(torch.full((2, 8), 16, dtype=torch.uint8))
    with pytest.raises(TypeError):
        ops.pack_int4(torch.zeros(2, 8, dtype=torch.int32))


def test_quantized_linear_matches_dequantized_reference():
    out_features, in_features, group = 8, 128, 64
    values = torch.randint(0, 16, (out_features, in_features), dtype=torch.uint8)
    packed = ops.pack_int4(values)
    scales = torch.rand(out_features, in_features // group) + 0.1
    zeros = torch.full((out_features, in_features // group), 8, dtype=torch.int32)
    layer = ops.QuantizedLinear(packed, scales, zeros, in_features, group_size=group)
    weight = layer.dequantize()
    assert weight.shape == (out_features, in_features) and weight.dtype == torch.float32
    x = torch.randn(3, in_features)
    torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, weight))
    assert layer.storage_bytes > 0


def test_quantized_linear_validation():
    packed = ops.pack_int4(torch.randint(0, 16, (4, 64), dtype=torch.uint8))
    scales = torch.rand(4, 1) + 0.1
    zeros = torch.full((4, 1), 8, dtype=torch.int32)
    with pytest.raises(ValueError):
        ops.QuantizedLinear(packed, scales[:, :0], zeros, 64)
    with pytest.raises(ValueError):
        ops.QuantizedLinear(packed, scales, zeros, 64, group_size=63)
    # CUDA W4A16 is implemented; it constructs and rejects CPU activations.
    layer_cuda = ops.QuantizedLinear(packed, scales, zeros, 64, backend="cuda")
    with pytest.raises(ValueError):
        layer_cuda(torch.randn(2, 64))
    layer = ops.QuantizedLinear(packed, scales, zeros, 64)
    with pytest.raises(ValueError):
        layer(torch.randn(2, 32))


def test_capabilities_reports_contract():
    import json

    report = json.loads(ops.capabilities())
    assert report["contract_version"] == 4
    assert report["attention"]["head_dim"] == [64, 128, 256]
    assert "greedy" in report["sampling"]["modes"]
    assert report["data"]["rope_layout"] == "split_half"
