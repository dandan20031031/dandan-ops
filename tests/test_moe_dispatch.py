"""MoE permute/combine: dispatch invariants, weighted combine, routing, graphs."""
import pytest
import torch

import dandan_ops as ops
from dandan_ops._extension import load_extension


@pytest.fixture
def gpu():
    if not torch.cuda.is_available() or not load_extension():
        pytest.skip("built CUDA extension required")
    return "cuda"


def make_case(gpu, T=16, K=128, E=32, k=4, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(T, K, device=gpu, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (T, k), device=gpu, dtype=torch.int32)
    return x, ids, E, k


def test_permute_invariants(gpu):
    x, ids, E, k = make_case(gpu)
    T, K = x.shape
    packed, offsets, gather_idx = ops.moe_permute(x, ids, E, backend="cuda")
    rp, ro, rg = ops.moe_permute(x, ids, E, backend="torch")
    torch.testing.assert_close(offsets, ro, atol=0, rtol=0)
    assert offsets[0] == 0 and offsets[-1] == T * k
    assert (offsets[1:] >= offsets[:-1]).all()
    # gather_idx is a permutation of [0, n)
    torch.testing.assert_close(gather_idx.sort().values, torch.arange(T * k, device=gpu, dtype=torch.int32))
    # packed[gather_idx[s]] == x[s // k]  (the defining inverse-map invariant)
    n = T * k
    flat_token = torch.arange(n, device=gpu) // k
    recovered = packed.index_select(0, gather_idx.long())
    torch.testing.assert_close(recovered, x.index_select(0, flat_token), atol=0, rtol=0)


def test_combine_weighted(gpu):
    torch.manual_seed(5)
    T, K, k = 16, 128, 4
    n = T * k
    projected = torch.randn(n, K, device=gpu, dtype=torch.bfloat16)
    weights = torch.rand(T, k, device=gpu, dtype=torch.float32)
    gather_idx = torch.randperm(n, device=gpu, dtype=torch.int32)
    actual = ops.moe_combine(projected, weights, gather_idx, k, backend="cuda")
    expected = ops.moe_combine(projected, weights, gather_idx, k, backend="torch")
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


def test_roundtrip_mean(gpu):
    x, ids, E, k = make_case(gpu, T=8, K=256, E=16, k=4, seed=2)
    T, K = x.shape
    packed, offsets, gather_idx = ops.moe_permute(x, ids, E, backend="cuda")
    weights = torch.full((T, k), 1.0 / k, device=gpu, dtype=torch.float32)
    out = ops.moe_combine(packed, weights, gather_idx, k, backend="cuda")
    # permute replicates x[t] across its k routed rows; uniform weights recover x.
    torch.testing.assert_close(out, x, atol=2e-2, rtol=2e-2)


def test_combine_shared(gpu):
    torch.manual_seed(7)
    T, K, k = 8, 128, 4
    n = T * k
    projected = torch.randn(n, K, device=gpu, dtype=torch.bfloat16)
    weights = torch.rand(T, k, device=gpu, dtype=torch.float32)
    gather_idx = torch.randperm(n, device=gpu, dtype=torch.int32)
    shared = torch.randn(T, K, device=gpu, dtype=torch.bfloat16)
    actual = ops.moe_combine(projected, weights, gather_idx, k, shared=shared, backend="cuda")
    base = ops.moe_combine(projected, weights, gather_idx, k, backend="torch")
    torch.testing.assert_close(actual, (base.float() + shared.float()).to(torch.bfloat16), atol=2e-2, rtol=2e-2)


def test_empty(gpu):
    x = torch.randn(0, 128, device=gpu, dtype=torch.bfloat16)
    ids = torch.randint(0, 32, (0, 4), device=gpu, dtype=torch.int32)
    packed, offsets, gi = ops.moe_permute(x, ids, 32, backend="cuda")
    assert packed.shape == (0, 128) and offsets.shape == (33,) and gi.shape == (0,)
    assert (offsets == 0).all()


def test_routing(gpu):
    x, ids, E, k = make_case(gpu)
    assert ops.moe_permute_execution_info(x, ids, E, backend="cuda")["implementation"] == "cuda"
    assert ops.moe_permute_execution_info(x.cpu(), ids.cpu(), E)["implementation"] == "torch"
    with pytest.raises(ValueError):
        ops.moe_permute(x.float(), ids, E, backend="cuda")
    proj = torch.randn(x.shape[0] * k, 128, device=gpu, dtype=torch.bfloat16)
    w = torch.rand(x.shape[0], k, device=gpu)
    gi = torch.arange(x.shape[0] * k, device=gpu, dtype=torch.int32)
    assert ops.moe_combine_execution_info(proj, w, gi, k, backend="cuda")["implementation"] == "cuda"


def test_graph_capture_replay(gpu):
    x, ids, E, k = make_case(gpu, T=16, K=128, E=32, k=4, seed=9)
    T, K = x.shape
    weights = torch.rand(T, k, device=gpu, dtype=torch.float32)
    for _ in range(3):
        p, o, g = ops.moe_permute(x, ids, E, backend="cuda")
        ops.moe_combine(p, weights, g, k, backend="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        p, o, g = ops.moe_permute(x, ids, E, backend="cuda")
        out = ops.moe_combine(p, weights, g, k, backend="cuda")
    graph.replay()
    expected = ops.moe_combine(p, weights, g, k, backend="torch")
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
    x.add_(0.1)
    graph.replay()
    expected2 = ops.moe_combine(p, weights, g, k, backend="torch")
    torch.testing.assert_close(out, expected2, atol=2e-2, rtol=2e-2)