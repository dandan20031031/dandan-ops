"""Embedding, residual add and RoPE: CUDA vs reference, tails and routing."""
import pytest
import torch

import dandan_ops as ops

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
LOWP = (torch.float16, torch.bfloat16)


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_embedding_matches_torch(dtype, ids_dtype):
    weight = torch.randn(13, 16, device="cuda", dtype=dtype)
    ids = torch.tensor([0, 12, 5, 5, 1], device="cuda", dtype=ids_dtype)
    expected = torch.nn.functional.embedding(ids.long(), weight)
    for backend in ("cuda", "torch"):
        actual = ops.embedding(weight, ids, backend=backend)
        torch.testing.assert_close(actual, expected)
        assert actual.dtype == weight.dtype


@cuda
def test_embedding_tail_width_and_empty():
    weight = torch.randn(7, 70, device="cuda", dtype=torch.float16)
    ids = torch.tensor([3, 6], device="cuda")
    torch.testing.assert_close(ops.embedding(weight, ids, backend="cuda"), weight[ids])
    empty = torch.empty(0, dtype=torch.long, device="cuda")
    assert ops.embedding(weight, empty, backend="cuda").shape == (0, 70)


@cuda
def test_embedding_validation_and_routing():
    weight = torch.randn(2, 4, device="cuda", dtype=torch.float16)
    ids = torch.tensor([0, 1], device="cuda")
    assert ops.data_execution_info("embedding", weight, ids)["implementation"] == "cuda"
    assert ops.data_execution_info("embedding", weight, ids,
                                   backend="torch")["implementation"] == "torch"
    with pytest.raises(TypeError):
        ops.embedding(weight, torch.tensor([0.0], device="cuda"))
    with pytest.raises(ValueError):
        ops.embedding(weight, torch.tensor([[0]], device="cuda"))
    # tokens=0 is supported and reports the CUDA route.
    empty = torch.empty(0, dtype=torch.long, device="cuda")
    assert ops.data_execution_info("embedding", weight, empty)["implementation"] == "cuda"


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_residual_add_matches_torch(dtype):
    x = torch.randn(8, 32, device="cuda", dtype=dtype)
    residual = torch.randn_like(x)
    for backend in ("cuda", "torch"):
        torch.testing.assert_close(ops.residual_add(x, residual, backend=backend), x + residual)


@cuda
def test_residual_add_noncontiguous_and_empty():
    x = torch.randn(32, 8, device="cuda", dtype=torch.bfloat16).t()
    residual = torch.randn(8, 32, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(ops.residual_add(x, residual, backend="cuda"), x + residual)
    empty = torch.empty(0, 4, device="cuda")
    assert ops.residual_add(empty, empty, backend="cuda").shape == (0, 4)
    with pytest.raises(ValueError):
        ops.residual_add(x, torch.randn(8, 33, device="cuda", dtype=torch.bfloat16))


def _reference_rope(q, k, cos, sin, rotary):
    half = rotary // 2

    def apply(x):
        low = x[..., :half]
        high = x[..., half:rotary]
        table, sine = cos.unsqueeze(-2), sin.unsqueeze(-2)
        rotated = torch.cat((low * table - high * sine, low * sine + high * table), dim=-1)
        if rotary == x.shape[-1]:
            return rotated
        return torch.cat((rotated, x[..., rotary:]), dim=-1)

    return apply(q), apply(k)


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rotary_fraction", [1.0, 0.25])
def test_rope_matches_reference(dtype, rotary_fraction):
    tokens, heads, kv_heads, dim = 6, 4, 2, 128
    q = torch.randn(tokens, heads, dim, device="cuda", dtype=dtype)
    k = torch.randn(tokens, kv_heads, dim, device="cuda", dtype=dtype)
    rotary = int(dim * rotary_fraction)
    angles = torch.randn(tokens, rotary // 2, device="cuda", dtype=dtype)
    cos, sin = angles.cos(), angles.sin()
    expected_q, expected_k = _reference_rope(q, k, cos, sin, rotary)
    actual_q, actual_k = ops.rope(q, k, cos, sin, rotary_dim=rotary, backend="cuda")
    tolerance = 5e-2 if dtype == torch.bfloat16 else 2e-2
    torch.testing.assert_close(actual_q, expected_q, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(actual_k, expected_k, atol=tolerance, rtol=tolerance)
    if rotary < dim:
        # The non-rotated tail is copied bit-exactly.
        assert torch.equal(actual_q[..., rotary:], q[..., rotary:])
        assert torch.equal(actual_k[..., rotary:], k[..., rotary:])


@cuda
def test_rope_noncontiguous_and_routing():
    q = torch.randn(4, 2, 64, device="cuda", dtype=torch.float16).transpose(0, 1)
    k = torch.randn(2, 2, 64, device="cuda", dtype=torch.float16)
    cos = torch.rand(2, 32, device="cuda", dtype=torch.float16)
    sin = torch.rand(2, 32, device="cuda", dtype=torch.float16)
    assert not q.is_contiguous()
    actual_q, _ = ops.rope(q, k, cos, sin, backend="cuda")
    expected_q, _ = ops.rope(q, k, cos, sin, backend="torch")
    torch.testing.assert_close(actual_q, expected_q, atol=2e-2, rtol=2e-2)
    with pytest.raises(ValueError):
        ops.rope(q, k, cos[:, :16], sin[:, :16], backend="cuda")
    with pytest.raises(ValueError):
        ops.rope(q, k, cos, sin, rotary_dim=7, backend="cuda")
