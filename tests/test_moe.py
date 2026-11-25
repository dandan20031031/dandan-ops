import pytest
import torch
import torch.nn.functional as F

import dandan_ops as ops


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _weights(experts, n, k, device):
    return (torch.randn(experts, n, k, device=device) / k**0.5).bfloat16()


@cuda_only
@pytest.mark.parametrize("counts,n,k", [
    ([0, 1, 0, 15, 16, 17, 0], 67, 65),
    ([0, 0, 4097, 1], 127, 128),
    ([32, 33, 48, 49, 64], 131, 113),
    ([0, 0, 0], 65, 63),
])
def test_grouped_gemm_cuda(counts, n, k):
    torch.manual_seed(413)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.randn(sum(counts), k, device="cuda", dtype=torch.bfloat16)
        w = _weights(len(counts), n, k, x.device)
        offsets = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()],
                               device=x.device, dtype=torch.int32)
        actual = ops.grouped_gemm(x, w, offsets, backend="cuda")
        expected = torch.cat([
            F.linear(chunk.float(), expert.float()).bfloat16()
            for chunk, expert in zip(x.split(counts), w)
        ])
    stream.synchronize()
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=8e-3)


def _moe_inputs(device):
    torch.manual_seed(18)
    x = torch.randn(5, 13, device=device, dtype=torch.bfloat16)
    gate_up = _weights(4, 34, 13, device)
    down = _weights(4, 13, 17, device)
    ids = torch.tensor([[3, 0], [1, 3], [1, 0], [3, 1], [0, 1]], device=device)
    scores = torch.rand(5, 2, device=device)
    return x, gate_up, down, ids, scores


def _moe_oracle(x, gate_up, down, ids, scores):
    result = []
    for token, experts, weights in zip(x, ids.tolist(), scores):
        routed = []
        for expert, weight in zip(experts, weights):
            gate, up = F.linear(token, gate_up[expert]).chunk(2)
            routed.append(F.linear(F.silu(gate) * up, down[expert]).float() * weight)
        result.append(torch.stack(routed).sum(0))
    return torch.stack(result).bfloat16()


@pytest.mark.parametrize("device,backend", [
    ("cpu", "torch"), pytest.param("cuda", "cuda", marks=cuda_only)
])
def test_moe_ffn_matches_token_reference(device, backend):
    args = _moe_inputs(device)
    actual = ops.moe_ffn(*args, backend=backend)
    torch.testing.assert_close(actual, _moe_oracle(*args), atol=5e-3, rtol=2e-2)
    x, gate_up, down, ids, scores = args
    assert ops.moe_ffn(x[:0], gate_up, down, ids[:0], scores[:0], backend=backend).shape == x[:0].shape


def test_moe_validation_and_cpu_autograd():
    x, gate_up, down, ids, scores = _moe_inputs("cpu")
    scores.requires_grad_()
    ops.moe_ffn(x.requires_grad_(), gate_up, down, ids, scores).float().sum().backward()
    assert x.grad is not None and scores.grad is not None
    with pytest.raises(ValueError, match="span"):
        ops.moe_ffn(x, gate_up, down, ids + 4, scores)
    with pytest.raises(ValueError, match="nondecreasing"):
        ops.grouped_gemm(x, gate_up, torch.tensor([0, 3, 2, 4, 5], dtype=torch.int32))


@cuda_only
@torch.inference_mode()
def test_moe_graph_replay_changes_expert_assignments():
    args = _moe_inputs("cuda")
    x, gate_up, down, ids, scores = args
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ops.moe_ffn(*args, backend="cuda")
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = ops.moe_ffn(*args, backend="cuda")
    ids.copy_(torch.tensor([[2, 3], [0, 1], [2, 0], [1, 0], [3, 2]], device="cuda"))
    scores.mul_(0.5)
    graph.replay()
    torch.testing.assert_close(output, _moe_oracle(x, gate_up, down, ids, scores),
                               atol=5e-3, rtol=2e-2)


@cuda_only
@torch.inference_mode()
def test_grouped_gemm_sm120_tma_persistent_graph(monkeypatch):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 TMA required")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", False)
    # 17 K stages change the ring-buffer slot on every persistent tile.
    # The tile count exceeds two CTAs per SM, exercising cross-tile reuse.
    sm_count = torch.cuda.get_device_properties("cuda").multi_processor_count
    rows = max(1025, ((2 * sm_count + 7) // 8) * 32 + 1)
    x = torch.randn(rows, 1088, device="cuda", dtype=torch.bfloat16)
    weight = _weights(4, 1024, 1088, x.device)
    offsets = torch.tensor([0, 0, rows // 2 + 1, rows // 2 + 1, rows], device=x.device, dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = ops.grouped_gemm(x, weight, offsets, backend="cuda")
    stream.synchronize()
    expected = ops.grouped_gemm(x, weight, offsets, backend="torch")
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=1e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = ops.grouped_gemm(x, weight, offsets, backend="cuda")
    offsets.copy_(torch.tensor([0, 129, 255, 640, rows], device=x.device, dtype=torch.int32))
    graph.replay()
    expected = ops.grouped_gemm(x, weight, offsets, backend="torch")
    torch.testing.assert_close(output, expected, atol=4e-3, rtol=1e-2)
