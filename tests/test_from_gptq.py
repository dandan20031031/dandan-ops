"""from_gptq conversion: layout, zero-point convention, desc_act rejection."""
import pytest
import torch

import dandan_ops as ops


def make_gptq(K, N, g, seed=0, device="cpu"):
    torch.manual_seed(seed)
    groups = K // g
    q = torch.randint(0, 16, (K, N), dtype=torch.uint8, device=device)
    z = torch.randint(0, 16, (groups, N), dtype=torch.uint8, device=device)
    scales = (torch.rand(groups, N, device=device) * 0.1 + 0.01).to(torch.float16)
    # pack q along K (8 per word, low nibble first) -> [K/8, N]
    qweight = torch.zeros(K // 8, N, dtype=torch.int32, device=device)
    for j in range(8):
        qweight |= q[j::8, :].to(torch.int32) << (4 * j)
    # pack zeros along N (8 per word) -> [groups, ceil(N/8)]
    nw = (N + 7) // 8
    zp = torch.zeros(groups, nw * 8, dtype=torch.uint8, device=device)
    zp[:, :N] = z
    qzeros = torch.zeros(groups, nw, dtype=torch.int32, device=device)
    for j in range(8):
        qzeros |= zp[:, j::8].to(torch.int32) << (4 * j)
    return qweight, scales, qzeros, q, z


def gptq_dequant(q, z, scales, g):
    K, N = q.shape
    weight = torch.empty(K, N, dtype=torch.float32, device=q.device)
    for k in range(K):
        weight[k] = (q[k].float() - z[k // g].float()) * scales[k // g].float()
    return weight.t().contiguous()  # [N, K]


@pytest.mark.parametrize("N", [64, 70])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_conversion_matches_gptq_dequant(N, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("cuda required")
    K, g = 256, 128
    qweight, scales, qzeros, q, z = make_gptq(K, N, g, device=device)
    packed, sc, zo = ops.from_gptq(qweight, scales, qzeros, group_size=g)
    assert packed.shape == (N, K // 8) and sc.shape == (N, K // g) and zo.shape == (N, K // g)
    assert sc.dtype == torch.float32 and zo.dtype == torch.int32
    actual = ops.dequantize_int4(packed, sc, zo, K, g)
    expected = gptq_dequant(q, z, scales, g)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_zeros_offset_convention():
    K, N, g = 256, 64, 128
    torch.manual_seed(3)
    groups = K // g
    q = torch.randint(0, 16, (K, N), dtype=torch.uint8)
    z = torch.randint(1, 16, (groups, N), dtype=torch.uint8)  # [1,15] so z-1 fits a nibble
    scales = (torch.rand(groups, N) * 0.1 + 0.01).to(torch.float16)
    qweight = torch.zeros(K // 8, N, dtype=torch.int32)
    for j in range(8):
        qweight |= q[j::8, :].to(torch.int32) << (4 * j)
    zp = (z.int() - 1).to(torch.uint8)  # checkpoint stores zero-1
    qzeros = torch.zeros(groups, (N + 7) // 8, dtype=torch.int32)
    for j in range(8):
        qzeros |= zp[:, j::8].to(torch.int32) << (4 * j)
    packed, sc, zo = ops.from_gptq(qweight, scales, qzeros, group_size=g, zeros_offset=1)
    actual = ops.dequantize_int4(packed, sc, zo, K, g)
    expected = gptq_dequant(q, z, scales, g)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_desc_act_rejected():
    K, N, g = 256, 64, 128
    qweight, scales, qzeros, _, _ = make_gptq(K, N, g)
    g_idx = torch.randperm(K, dtype=torch.int32)
    with pytest.raises(NotImplementedError, match="desc_act"):
        ops.from_gptq(qweight, scales, qzeros, group_size=g, g_idx=g_idx)
    # identity g_idx is accepted
    ops.from_gptq(qweight, scales, qzeros, group_size=g, g_idx=torch.arange(K, dtype=torch.int32))


def test_invalid_shapes():
    qweight, scales, qzeros, _, _ = make_gptq(256, 64, 128)
    with pytest.raises(ValueError):
        ops.from_gptq(qweight, scales[:-1], qzeros, group_size=128)
    with pytest.raises(ValueError):
        ops.from_gptq(qweight, scales, qzeros, group_size=128 + 1)  # K not divisible
    with pytest.raises(TypeError):
        ops.from_gptq(qweight.float(), scales, qzeros, group_size=128)