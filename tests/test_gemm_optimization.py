"""Numerics, tails, stream/graph lifetime and dispatch safety for new routes."""
import pytest
import torch
import dandan_ops as ops

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda_only
@torch.inference_mode()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_tma_graph_nondefault_stream(dtype):
    if torch.cuda.get_device_capability() != (12,0): pytest.skip("SM120")
    tol = 1e-2 if dtype == torch.bfloat16 else 2e-3
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        a = torch.randn(128,1024,device="cuda",dtype=dtype)
        w = torch.randn(2048,1024,device="cuda",dtype=dtype)
        for _ in range(3): ops.gemm(a,w,weight_transposed=True,backend="tma")
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = ops.gemm(a,w,weight_transposed=True,backend="tma")
    a.mul_(0.5)
    graph.replay()
    torch.cuda.synchronize()
    assert output.dtype == dtype
    torch.testing.assert_close(output,(a.float() @ w.float().t()).to(dtype),atol=tol,rtol=tol)


def test_profile_mismatched_environment_shape_and_invalid_route(monkeypatch):
    import dandan_ops._dispatch as dispatch
    env = {"gpu":"test", "sm":[12,0], "torch":"2.9.1+cu128", "torch_cuda":"12.8"}
    monkeypatch.setattr(dispatch, "_profile", {"dispatch_revision":1, "environment":env,
        "routes":{"dense":{"1x2048x1024":"torch", "2x2048x1024":"invalid"}}})
    monkeypatch.setattr(dispatch, "_device_signature", lambda index: env)
    device = torch.device("cuda:0")
    assert dispatch.measured_route("dense",1,2048,1024,device) == "torch"
    assert dispatch.measured_route("dense",1,2048,1024,device,torch.bfloat16) is None
    assert dispatch.measured_route("dense",2,2048,1024,device) is None
    assert dispatch.measured_route("dense",3,2048,1024,device) is None
    monkeypatch.setattr(dispatch, "_device_signature", lambda index: {**env, "torch_cuda":"13.0"})
    assert dispatch.measured_route("dense",1,2048,1024,device) is None


@cuda_only
@torch.inference_mode()
def test_measured_routes_and_explicit_overrides(monkeypatch):
    import dandan_ops._dispatch as dispatch
    env = dispatch._device_signature(torch.cuda.current_device())
    monkeypatch.setattr(dispatch, "_profile", {"dispatch_revision":1,"environment":env,
        "routes":{"dense":{"2x37x65":"torch"}}})
    w = torch.randn(37,65,device="cuda",dtype=torch.float16)
    x = torch.randn(2,65,device="cuda",dtype=torch.float16)
    def forbidden(*a,**kw): pytest.fail("unexpected custom dense GEMM")
    assert ops.gemm_execution_info(x,w,weight_transposed=True)["implementation"] == "torch"
    assert ops.gemm_execution_info(x,w,weight_transposed=True,backend="cuda")["implementation"] == "cuda"
    monkeypatch.setattr(torch.ops.dandan_ops, "hgemm", forbidden)
    torch.testing.assert_close(ops.gemm(x,w,weight_transposed=True), x @ w.t())
