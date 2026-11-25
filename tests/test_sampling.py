"""Greedy sampling: device argmax semantics, ties, NaN and routing."""
import pytest
import torch

import dandan_ops as ops

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_greedy_matches_argmax(dtype):
    logits = torch.randn(5, 1000, device="cuda", dtype=dtype)
    ids = ops.sample(logits, backend="cuda")
    assert ids.dtype == torch.int64 and ids.shape == (5,)
    torch.testing.assert_close(ids, logits.argmax(-1))


@cuda
def test_greedy_ties_and_nan_match_torch():
    flat = torch.zeros(3, 64, device="cuda", dtype=torch.float32)
    tied = ops.sample(flat, backend="cuda")
    torch.testing.assert_close(tied, flat.argmax(-1))

    with_nan = torch.randn(2, 32, device="cuda", dtype=torch.float32)
    with_nan[0, 7] = float("nan")
    with_nan[1, 3] = float("nan")
    torch.testing.assert_close(ops.sample(with_nan, backend="cuda"), with_nan.argmax(-1))


@cuda
def test_greedy_is_graph_safe():
    logits = torch.randn(4, 128, device="cuda", dtype=torch.float16)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            captured = ops.sample(logits, backend="cuda")
    graph.replay()
    torch.testing.assert_close(captured, logits.argmax(-1))


def test_temperature_falls_back_to_reference():
    logits = torch.randn(3, 40, device="cuda" if torch.cuda.is_available() else "cpu")
    info = ops.sampling_execution_info(logits, temperature=0.8, top_k=10, top_p=0.9)
    assert info["implementation"] == "torch"
    ids = ops.sample(logits, temperature=0.8, top_k=10, top_p=0.9)
    assert ids.shape == (3,) and ids.dtype == torch.int64
    assert bool(((ids >= 0) & (ids < 40)).all())
    if torch.cuda.is_available():
        with pytest.raises(ValueError):
            ops.sample(logits, temperature=0.8, backend="cuda")


def test_sampling_validation():
    logits = torch.randn(2, 8)
    with pytest.raises(ValueError):
        ops.sample(logits.reshape(-1))
    with pytest.raises(ValueError):
        ops.sample(logits, temperature=-1.0)
    with pytest.raises(ValueError):
        ops.sample(logits, top_p=0.0)
    assert ops.sampling_execution_info(logits, backend="torch")["implementation"] == "torch"
