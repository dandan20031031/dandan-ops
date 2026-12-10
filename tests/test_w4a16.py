"""W4A16 GEMV/prefill, grouped slot indirection, QuantizedLinear CUDA."""
import pytest
import torch
import torch.nn.functional as F

import dandan_ops as ops
from dandan_ops._extension import load_extension


@pytest.fixture
def gpu():
    if not torch.cuda.is_available() or not load_extension():
        pytest.skip("built CUDA extension required")
    return "cuda"


def make_int4(N, K, g, device, seed=0):
    torch.manual_seed(seed)
    q = torch.randint(0, 16, (N, K), dtype=torch.uint8, device=device)
    packed = ops.pack_int4(q)
    groups = (K + g - 1) // g
    scales = (torch.rand(N, groups, device=device) * 0.1 + 0.01).float()
    zeros = torch.randint(0, 16, (N, groups), dtype=torch.int32, device=device)
    return packed, scales, zeros


def oracle(x, packed, scales, zeros, g):
    weight = ops.dequantize_int4(packed, scales, zeros, x.shape[1], g)
    return (x.float() @ weight.t()).to(x.dtype)


def oracle_bf16(x, packed, scales, zeros, g):
    # prefill expands weights to BF16 then runs the BF16 GEMM (weight rounded).
    weight = ops.dequantize_int4(packed, scales, zeros, x.shape[1], g).to(x.dtype)
    return F.linear(x, weight)


@pytest.mark.parametrize("M", [1, 4, 8])
@pytest.mark.parametrize("K,g", [(256, 128), (512, 64), (2048, 128)])
def test_gemv(gpu, M, K, g):
    N = 128
    x = torch.randn(M, K, device=gpu, dtype=torch.bfloat16)
    packed, scales, zeros = make_int4(N, K, g, gpu)
    actual = ops.w4a16_gemm(x, packed, scales, zeros, g, backend="cuda")
    torch.testing.assert_close(actual, oracle(x, packed, scales, zeros, g), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("M", [64, 256])
def test_prefill(gpu, M):
    K, g, N = 512, 128, 256
    x = torch.randn(M, K, device=gpu, dtype=torch.bfloat16)
    packed, scales, zeros = make_int4(N, K, g, gpu, seed=2)
    actual = ops.w4a16_gemm(x, packed, scales, zeros, g, backend="cuda")
    torch.testing.assert_close(actual, oracle_bf16(x, packed, scales, zeros, g), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("M,N,K", [(16, 64, 256), (256, 1024, 2048), (7, 33, 128), (100, 100, 512)])
def test_fused_mma_matches_dequant_gemm(gpu, M, N, K):
    g = 128
    packed, scales, zeros = make_int4(N, K, g, gpu, seed=M + N)
    x = torch.randn(M, K, device=gpu, dtype=torch.bfloat16)
    fused = torch.ops.dandan_ops.w4a16_gemm_mma(x, packed, scales, zeros, g)
    weight = torch.ops.dandan_ops.w4a16_dequant(packed, scales, zeros, K, g)
    ref = torch.ops.dandan_ops.hgemm(x, weight)
    torch.testing.assert_close(fused, ref, atol=0, rtol=0)


def test_prefill_large_N_chunked(gpu):
    K, g, N = 256, 128, 20000  # > chunk 8192
    x = torch.randn(32, K, device=gpu, dtype=torch.bfloat16)
    packed, scales, zeros = make_int4(N, K, g, gpu, seed=4)
    actual = ops.w4a16_gemm(x, packed, scales, zeros, g, backend="cuda")
    torch.testing.assert_close(actual, oracle_bf16(x, packed, scales, zeros, g), atol=2e-2, rtol=2e-2)


def test_grouped_slot_indirection(gpu):
    torch.manual_seed(7)
    E, S, N, K, g, T, k = 8, 8, 64, 256, 128, 16, 4
    x = torch.randn(T, K, device=gpu, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (T, k), device=gpu, dtype=torch.int32)
    packed, offsets, gi = ops.moe_permute(x, ids, E, backend="cuda")
    # cache slots permuted relative to expert ids
    slot_map = torch.randperm(S, device=gpu, dtype=torch.int32)
    cache = [make_int4(N, K, g, gpu, seed=100 + s) for s in range(S)]
    packed_cache = torch.stack([c[0] for c in cache])
    scales = torch.stack([c[1] for c in cache])
    zeros = torch.stack([c[2] for c in cache])
    actual = ops.grouped_gemm_w4a16(packed, packed_cache, scales, zeros, offsets, slot_map, g, backend="cuda")
    expected = ops.grouped_gemm_w4a16(packed, packed_cache, scales, zeros, offsets, slot_map, g, backend="torch")
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


def test_grouped_mma_prefill(gpu):
    # avg M >= 16 routes to tensor-core MMA; must match per-expert dequant + hgemm.
    torch.manual_seed(11)
    E, N, K, g, T = 8, 128, 256, 128, 256
    x = torch.randn(T, K, device=gpu, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (T, 1), device=gpu, dtype=torch.int32)
    packed, offsets, gi = ops.moe_permute(x, ids, E, backend="cuda")
    slot_map = torch.randperm(E, device=gpu, dtype=torch.int32)
    cache = [make_int4(N, K, g, gpu, seed=200 + s) for s in range(E)]
    packed_cache = torch.stack([c[0] for c in cache])
    scales = torch.stack([c[1] for c in cache])
    zeros = torch.stack([c[2] for c in cache])
    actual = ops.grouped_gemm_w4a16(packed, packed_cache, scales, zeros, offsets, slot_map, g, backend="cuda")
    ref = torch.empty_like(actual)
    offl, slotl = offsets.tolist(), slot_map.tolist()
    for e in range(E):
        lo, hi = offl[e], offl[e + 1]
        if hi > lo:
            s = slotl[e]
            wbf = torch.ops.dandan_ops.w4a16_dequant(packed_cache[s], scales[s], zeros[s], K, g)
            ref[lo:hi] = torch.ops.dandan_ops.hgemm(packed[lo:hi], wbf)
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)


def test_quantized_linear_cuda(gpu):
    K, g, N = 256, 128, 128
    packed, scales, zeros = make_int4(N, K, g, gpu, seed=5)
    layer = ops.QuantizedLinear(packed, scales, zeros, K, g, backend="cuda")
    x = torch.randn(4, K, device=gpu, dtype=torch.bfloat16)
    actual = layer(x)
    torch.testing.assert_close(actual, oracle(x, packed, scales, zeros, g), atol=2e-2, rtol=2e-2)
    # prefill through the module
    xp = torch.randn(64, K, device=gpu, dtype=torch.bfloat16)
    torch.testing.assert_close(layer(xp), oracle_bf16(xp, packed, scales, zeros, g), atol=2e-2, rtol=2e-2)


def test_routing(gpu):
    packed, scales, zeros = make_int4(64, 256, 128, gpu)
    x = torch.randn(2, 256, device=gpu, dtype=torch.bfloat16)
    assert ops.w4a16_gemm_execution_info(x, packed, scales, zeros, 128, backend="cuda")["implementation"] == "cuda"
    assert ops.w4a16_gemm_execution_info(x.float(), packed, scales, zeros, 128)["implementation"] == "torch"
    with pytest.raises(ValueError):
        ops.w4a16_gemm(x.float(), packed, scales, zeros, 128, backend="cuda")


def test_empty(gpu):
    packed, scales, zeros = make_int4(64, 256, 128, gpu)
    x = torch.randn(0, 256, device=gpu, dtype=torch.bfloat16)
    assert ops.w4a16_gemm(x, packed, scales, zeros, 128, backend="cuda").shape == (0, 64)


def test_graph_capture_replay(gpu):
    K, g, N = 256, 128, 128
    packed, scales, zeros = make_int4(N, K, g, gpu, seed=9)
    x = torch.randn(1, K, device=gpu, dtype=torch.bfloat16)
    for _ in range(3):
        ops.w4a16_gemm(x, packed, scales, zeros, g, backend="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = ops.w4a16_gemm(x, packed, scales, zeros, g, backend="cuda")
    graph.replay()
    torch.testing.assert_close(y, oracle(x, packed, scales, zeros, g), atol=2e-2, rtol=2e-2)
    x.add_(0.1)
    graph.replay()
    torch.testing.assert_close(y, oracle(x, packed, scales, zeros, g), atol=2e-2, rtol=2e-2)