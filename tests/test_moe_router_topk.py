"""MoE router top-k: numerical contract, routing, boundaries, CUDA Graph safety."""
import pytest
import torch

import dandan_ops as ops
from dandan_ops._extension import load_extension


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and (not torch.cuda.is_available() or not load_extension()):
        pytest.skip("built CUDA extension required")
    return request.param


@pytest.fixture
def gpu():
    if not torch.cuda.is_available() or not load_extension():
        pytest.skip("built CUDA extension required")
    return "cuda"


def oracle(logits, k):
    probs = torch.softmax(logits.float(), dim=-1)
    v, i = torch.topk(probs, k, dim=-1)
    return i.to(torch.int32), (v / v.sum(-1, keepdim=True)).float()


def check_routing(ids, weights, logits, k):
    # Tied logits carry equal weight; their relative order may differ from
    # torch.topk without changing the routed output. Compare the weights and the
    # multiset of selected top-k values (order-independent), not the id order.
    eid, ew = oracle(logits, k)
    torch.testing.assert_close(weights, ew, atol=2e-5, rtol=2e-5)
    cuda_vals = logits.float().gather(1, ids.long()).sort(-1).values
    torch_vals = logits.float().gather(1, eid.long()).sort(-1).values
    torch.testing.assert_close(cuda_vals, torch_vals, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape,k", [(1, 8), (7, 8), (64, 8), (1024, 8), (33, 4)])
def test_numerical_contract(device, dtype, shape, k):
    torch.manual_seed(42)
    T = shape
    E = 256
    logits = torch.randn(T, E, device=device, dtype=dtype)
    ids, weights = ops.moe_router_topk(logits, k)
    assert ids.dtype == torch.int32 and weights.dtype == torch.float32
    assert ids.shape == (T, k) and weights.shape == (T, k)
    check_routing(ids, weights, logits, k)
    torch.testing.assert_close(weights.sum(-1), torch.ones(T, device=device), atol=2e-5, rtol=2e-5)


def test_fp32_distinct_ids_exact(gpu):
    torch.manual_seed(3)
    logits = torch.randn(32, 256, device=gpu, dtype=torch.float32)
    ids, _ = ops.moe_router_topk(logits, 8, backend="cuda")
    eid, _ = oracle(logits, 8)
    torch.testing.assert_close(ids, eid, atol=0, rtol=0)


@pytest.mark.parametrize("E,k", [(128, 4), (64, 8), (256, 1), (32, 32)])
def test_expert_counts(gpu, E, k):
    torch.manual_seed(1)
    logits = torch.randn(16, E, device=gpu, dtype=torch.bfloat16)
    ids, weights = ops.moe_router_topk(logits, k, backend="cuda")
    check_routing(ids, weights, logits, k)


def test_ties_resolve_to_lowest_index(gpu):
    logits = torch.zeros(4, 256, device=gpu, dtype=torch.bfloat16)
    ids, weights = ops.moe_router_topk(logits, 8, backend="cuda")
    expected = torch.arange(8, device=gpu, dtype=torch.int32).expand(4, 8)
    torch.testing.assert_close(ids, expected, atol=0, rtol=0)
    torch.testing.assert_close(weights, torch.full((4, 8), 1 / 8, device=gpu), atol=1e-6, rtol=1e-6)


def test_empty_batch(device):
    logits = torch.randn(0, 256, device=device)
    ids, weights = ops.moe_router_topk(logits, 8)
    assert ids.shape == (0, 8) and weights.shape == (0, 8)


def test_routing(gpu):
    logits = torch.randn(8, 256, device=gpu, dtype=torch.bfloat16)
    assert ops.moe_router_topk_execution_info(logits, 8, backend="cuda")["implementation"] == "cuda"
    # E > 256 routes to torch.
    big = torch.randn(8, 512, device=gpu, dtype=torch.bfloat16)
    assert ops.moe_router_topk_execution_info(big, 8)["implementation"] == "torch"
    with pytest.raises(ValueError):
        ops.moe_router_topk(big, 8, backend="cuda")
    # CPU routes to torch.
    assert ops.moe_router_topk_execution_info(logits.cpu(), 8)["implementation"] == "torch"
    with pytest.raises(ValueError):
        ops.moe_router_topk(logits.cpu(), 8, backend="cuda")


def test_autograd_falls_back(device):
    logits = torch.randn(4, 256, device=device, requires_grad=True)
    ref = logits.detach().clone().requires_grad_()
    ids, w = ops.moe_router_topk(logits, 8)
    _, wr = ops.moe_router_topk(ref, 8, backend="torch")
    w.sum().backward()
    wr.sum().backward()
    torch.testing.assert_close(logits.grad, ref.grad, atol=0, rtol=0)
    assert ops.moe_router_topk_execution_info(logits, 8)["implementation"] == "torch"


@pytest.mark.parametrize("k", [0, -1, 257])
def test_invalid_top_k(device, k):
    logits = torch.randn(4, 256, device=device)
    with pytest.raises(ValueError):
        ops.moe_router_topk(logits, k)


def test_invalid_inputs(device):
    with pytest.raises(ValueError):
        ops.moe_router_topk(torch.randn(256, device=device), 8)
    with pytest.raises(TypeError):
        ops.moe_router_topk(torch.randint(0, 256, (4, 256), device=device), 8)


def test_non_contiguous(gpu):
    backing = torch.randn(8, 512, device=gpu, dtype=torch.bfloat16)
    logits = backing[:, :256]
    ids, w = ops.moe_router_topk(logits, 8, backend="cuda")
    check_routing(ids, w, logits, 8)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_graph_capture_replay(gpu, dtype):
    logits = torch.randn(16, 256, device=gpu, dtype=dtype)
    for _ in range(3):
        ops.moe_router_topk(logits, 8, backend="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids, weights = ops.moe_router_topk(logits, 8, backend="cuda")
    graph.replay()
    check_routing(ids, weights, logits, 8)
    logits.add_(0.5)
    graph.replay()
    check_routing(ids, weights, logits, 8)