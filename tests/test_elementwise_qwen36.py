"""Qwen3.6 elementwise ops: numerical contracts, routing, boundaries, graphs.

Oracles are double precision with the public low-precision rounding points
anchored to transformers modeling_qwen3_5_moe.py.
"""
import pytest
import torch
import torch.nn.functional as F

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


def zc_oracle(x, w, eps=1e-6):
    work = x.double()
    norm = work * (work.square().mean(-1, keepdim=True) + eps).rsqrt()
    return (norm * (1.0 + w.double())).to(x.dtype)


def gated_oracle(x, gate, w, eps=1e-6):
    work = x.double()
    norm = (work * (work.square().mean(-1, keepdim=True) + eps).rsqrt()).to(x.dtype)
    weighted = w * norm
    return (weighted.double() * F.silu(gate.double())).to(x.dtype)


def sigmoid_oracle(x, gate):
    sig = torch.sigmoid(gate.double()).to(x.dtype)
    return (x.double() * sig.double()).to(x.dtype)


def tol(dtype):
    return 2e-2 if dtype == torch.bfloat16 else (2e-3 if dtype == torch.float16 else 2e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(8,), (3, 257), (2, 3, 1024), (4, 16, 256), (0, 8)])
def test_zc_norm_dtype_shape(device, dtype, shape):
    torch.manual_seed(42)
    x = torch.randn(shape, device=device, dtype=dtype)
    w = torch.randn(shape[-1], device=device, dtype=dtype)
    actual = ops.rms_norm_zero_centered(x, w)
    torch.testing.assert_close(actual, zc_oracle(x, w), atol=tol(dtype), rtol=tol(dtype))
    assert actual.shape == x.shape and actual.dtype == x.dtype


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 128), (3, 257), (2, 3, 2048)])
def test_residual_zc_rounding_and_no_mutation(gpu, dtype, shape):
    torch.manual_seed(123)
    x = torch.randn(shape, device=gpu, dtype=dtype)
    r = torch.randn_like(x)
    w = torch.randn(shape[-1], device=gpu, dtype=dtype)
    saved = [t.clone() for t in (x, r, w)]
    y, summed = ops.residual_rms_norm_zero_centered(x, r, w, backend="cuda")
    torch.testing.assert_close(summed, x + r, atol=0, rtol=0)
    torch.testing.assert_close(y, zc_oracle(x + r, w), atol=tol(dtype), rtol=tol(dtype))
    for actual, expected in zip((x, r, w), saved):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert y.data_ptr() != x.data_ptr() and summed.data_ptr() != r.data_ptr()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 128), (3, 257), (2, 3, 1024)])
def test_gated_norm_rounding(gpu, dtype, shape):
    torch.manual_seed(7)
    x = torch.randn(shape, device=gpu, dtype=dtype)
    gate = torch.randn_like(x)
    w = torch.randn(shape[-1], device=gpu, dtype=dtype)
    saved = [t.clone() for t in (x, gate, w)]
    y = ops.rms_norm_gated(x, gate, w, backend="cuda")
    torch.testing.assert_close(y, gated_oracle(x, gate, w), atol=tol(dtype), rtol=tol(dtype))
    for actual, expected in zip((x, gate, w), saved):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 1), (3, 257), (2, 3, 1024), (4096,)])
def test_sigmoid_mul(gpu, dtype, shape):
    torch.manual_seed(99)
    x = torch.randn(shape, device=gpu, dtype=dtype)
    gate = torch.randn_like(x)
    saved = [t.clone() for t in (x, gate)]
    y = ops.sigmoid_mul(x, gate, backend="cuda")
    torch.testing.assert_close(y, sigmoid_oracle(x, gate), atol=tol(dtype), rtol=tol(dtype))
    torch.testing.assert_close(y, x * torch.sigmoid(gate), atol=tol(dtype), rtol=tol(dtype))
    for actual, expected in zip((x, gate), saved):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_per_head_qk_norm(gpu):
    # q_norm/k_norm normalize over head_dim; [T,H,D] views as [T*H,D].
    dtype = torch.bfloat16
    x = torch.randn(8, 16, 256, device=gpu, dtype=dtype)
    w = torch.randn(256, device=gpu, dtype=dtype)
    y = ops.rms_norm_zero_centered(x, w, backend="cuda")
    torch.testing.assert_close(y, zc_oracle(x, w), atol=2e-2, rtol=2e-2)
    assert y.shape == x.shape


@pytest.mark.parametrize("name", ["rms_norm_zero_centered", "residual_rms_norm_zero_centered",
                                  "rms_norm_gated", "sigmoid_mul"])
def test_routing(gpu, name):
    dtype = torch.bfloat16
    x = torch.randn(3, 256, device=gpu, dtype=dtype)
    w = torch.randn(256, device=gpu, dtype=dtype)
    r = torch.randn_like(x)
    args = {"rms_norm_zero_centered": (x, w), "residual_rms_norm_zero_centered": (x, r, w),
            "rms_norm_gated": (x, r, w), "sigmoid_mul": (x, r)}[name]
    info = ops.elementwise_execution_info(name, *args, backend="cuda")
    assert info["implementation"] == "cuda"
    # FP32 routes to the torch reference (fused CUDA kernels are FP16/BF16).
    args32 = tuple(t.float() for t in args)
    info32 = ops.elementwise_execution_info(name, *args32)
    assert info32["implementation"] == "torch"
    # CPU routes to torch.
    args_cpu = tuple(t.cpu() for t in args)
    assert ops.elementwise_execution_info(name, *args_cpu)["implementation"] == "torch"
    with pytest.raises(ValueError):
        getattr(ops, name)(*args_cpu, backend="cuda")


@pytest.mark.parametrize("name", ["rms_norm_zero_centered", "residual_rms_norm_zero_centered",
                                  "rms_norm_gated", "sigmoid_mul"])
def test_autograd_falls_back(device, name):
    dtype = torch.float16
    x = torch.randn(3, 8, device=device, dtype=dtype, requires_grad=True)
    w = torch.randn(8, device=device, dtype=dtype, requires_grad=True)
    r = torch.randn_like(x, requires_grad=True)
    args = {"rms_norm_zero_centered": (x, w), "residual_rms_norm_zero_centered": (x, r, w),
            "rms_norm_gated": (x, r, w), "sigmoid_mul": (x, r)}[name]
    ref_args = [t.detach().clone().requires_grad_() for t in args]
    fn = getattr(ops, name)
    y = fn(*args)
    y = y if isinstance(y, tuple) else (y,)
    ref = fn(*ref_args, backend="torch")
    ref = ref if isinstance(ref, tuple) else (ref,)
    mult = [torch.randn_like(t) for t in y]
    sum((t * m).sum() for t, m in zip(y, mult)).backward()
    sum((t * m).sum() for t, m in zip(ref, mult)).backward()
    for a, b in zip(args, ref_args):
        assert a.grad is not None
        torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)
    assert ops.elementwise_execution_info(name, *args)["implementation"] == "torch"


@pytest.mark.parametrize("eps", [-1.0, float("nan"), float("inf")])
def test_invalid_eps(device, eps):
    x = torch.randn(2, 8, device=device)
    w = torch.randn(8, device=device)
    with pytest.raises(ValueError, match="eps"):
        ops.rms_norm_zero_centered(x, w, eps)
    with pytest.raises(ValueError, match="eps"):
        ops.rms_norm_gated(x, x.clone(), w, eps)


def test_invalid_shapes(device):
    x = torch.ones(2, 8, device=device)
    with pytest.raises(ValueError, match="parameters"):
        ops.rms_norm_zero_centered(x, torch.ones(7, device=device))
    with pytest.raises(ValueError, match="shape and dtype"):
        ops.rms_norm_gated(x, x[:, :4], torch.ones(8, device=device))
    with pytest.raises(ValueError, match="shape and dtype"):
        ops.sigmoid_mul(x, x.half())
    with pytest.raises(TypeError, match="floating"):
        ops.sigmoid_mul(x.int(), x.int())


@pytest.mark.parametrize("name", ["rms_norm_zero_centered", "residual_rms_norm_zero_centered",
                                  "rms_norm_gated", "sigmoid_mul"])
def test_empty_batch(device, name):
    dtype = torch.float16
    x = torch.randn(0, 8, device=device, dtype=dtype)
    w = torch.randn(8, device=device, dtype=dtype)
    r = torch.randn_like(x)
    args = {"rms_norm_zero_centered": (x, w), "residual_rms_norm_zero_centered": (x, r, w),
            "rms_norm_gated": (x, r, w), "sigmoid_mul": (x, r)}[name]
    y = getattr(ops, name)(*args)
    for t in (y if isinstance(y, tuple) else (y,)):
        assert t.shape == (0, 8)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_graph_capture_replay(gpu, dtype):
    x = torch.randn(3, 256, device=gpu, dtype=dtype)
    w = torch.randn(256, device=gpu, dtype=dtype)
    gate = torch.randn_like(x)
    t = tol(dtype)
    for _ in range(3):
        ops.rms_norm_zero_centered(x, w, backend="cuda")
        ops.rms_norm_gated(x, gate, w, backend="cuda")
        ops.sigmoid_mul(x, gate, backend="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        zc = ops.rms_norm_zero_centered(x, w, backend="cuda")
        gated = ops.rms_norm_gated(x, gate, w, backend="cuda")
        sig = ops.sigmoid_mul(x, gate, backend="cuda")
    graph.replay()
    torch.testing.assert_close(zc, zc_oracle(x, w), atol=t, rtol=t)
    torch.testing.assert_close(gated, gated_oracle(x, gate, w), atol=t, rtol=t)
    torch.testing.assert_close(sig, sigmoid_oracle(x, gate), atol=t, rtol=t)
    # Update the input buffer in place; replay must reflect the new values.
    x.add_(0.1)
    graph.replay()
    torch.testing.assert_close(zc, zc_oracle(x, w), atol=t, rtol=t)
    torch.testing.assert_close(sig, sigmoid_oracle(x, gate), atol=t, rtol=t)