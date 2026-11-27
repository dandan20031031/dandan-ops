"""GDN decode: conv update + recurrent delta rule vs HF reference, state, graphs."""
import pytest
import torch
import torch.nn.functional as F

import dandan_ops as ops
from dandan_ops._extension import load_extension
from dandan_ops.gdn import _conv_reference, _recurrent_reference


@pytest.fixture
def gpu():
    if not torch.cuda.is_available() or not load_extension():
        pytest.skip("built CUDA extension required")
    return "cuda"


def test_conv_update(gpu):
    torch.manual_seed(1)
    B, C, K = 2, 8192, 4
    qkv = torch.randn(B, C, device=gpu, dtype=torch.bfloat16)
    weight = torch.randn(C, K, device=gpu, dtype=torch.bfloat16) * 0.5
    state = torch.randn(B, C, K - 1, device=gpu, dtype=torch.bfloat16)
    s_cuda, s_ref = state.clone(), state.clone()
    out = ops.gdn_conv_update(qkv, s_cuda, weight, backend="cuda")
    ref = _conv_reference(qkv, s_ref, weight)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(s_cuda, s_ref, atol=0, rtol=0)


def make_recurrent(gpu, B=2, Hk=16, Hv=32, D=128, seed=3):
    torch.manual_seed(seed)
    q = torch.randn(B, Hk, D, device=gpu, dtype=torch.bfloat16)
    k = torch.randn(B, Hk, D, device=gpu, dtype=torch.bfloat16)
    v = torch.randn(B, Hv, D, device=gpu, dtype=torch.bfloat16)
    b = torch.randn(B, Hv, device=gpu, dtype=torch.bfloat16)
    a = torch.randn(B, Hv, device=gpu, dtype=torch.bfloat16)
    A_log = torch.log(torch.rand(Hv, device=gpu) * 16 + 0.01).float()
    dt_bias = torch.ones(Hv, device=gpu).float()
    state = torch.randn(B, Hv, D, D, device=gpu).float() * 0.1
    return q, k, v, b, a, A_log, dt_bias, state


@pytest.mark.parametrize("D", [64, 128])
def test_recurrent_single_step(gpu, D):
    q, k, v, b, a, A_log, dt_bias, state = make_recurrent(gpu, D=D)
    s_cuda, s_ref = state.clone(), state.clone()
    out = ops.gdn_recurrent(q, k, v, b, a, A_log, dt_bias, s_cuda, backend="cuda")
    ref = _recurrent_reference(q, k, v, b, a, A_log, dt_bias, s_ref)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(s_cuda, s_ref, atol=2e-3, rtol=2e-3)


def test_recurrent_multi_step(gpu):
    q, k, v, b, a, A_log, dt_bias, state = make_recurrent(gpu, seed=5)
    s_cuda, s_ref = state.clone(), state.clone()
    for step in range(5):
        qq = q + step * 0.1
        out = ops.gdn_recurrent(qq, k, v, b, a, A_log, dt_bias, s_cuda, backend="cuda")
        ref = _recurrent_reference(qq, k, v, b, a, A_log, dt_bias, s_ref)
        torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(s_cuda, s_ref, atol=3e-3, rtol=3e-3)


def test_gdn_state(gpu):
    st = ops.GDNState(2, 8192, 4, 32, 128, device=gpu)
    assert st.conv_state.shape == (2, 8192, 3) and st.conv_state.dtype == torch.bfloat16
    assert st.ssm_state.shape == (2, 32, 128, 128) and st.ssm_state.dtype == torch.float32
    st.ssm_state.fill_(1.0)
    st.reset(slots=[0])
    assert st.ssm_state[0].abs().sum() == 0 and st.ssm_state[1].abs().sum() > 0
    st.reset()
    assert st.ssm_state.abs().sum() == 0


def test_routing(gpu):
    q, k, v, b, a, A_log, dt_bias, state = make_recurrent(gpu)
    assert ops.gdn_recurrent(q.cpu(), k.cpu(), v.cpu(), b.cpu(), a.cpu(),
                             A_log.cpu(), dt_bias.cpu(), state.cpu(), backend="torch").shape == v.shape
    with pytest.raises(ValueError):
        ops.gdn_recurrent(q.cpu(), k.cpu(), v.cpu(), b.cpu(), a.cpu(),
                          A_log.cpu(), dt_bias.cpu(), state.cpu(), backend="cuda")


def test_graph_capture_replay(gpu):
    q, k, v, b, a, A_log, dt_bias, state = make_recurrent(gpu, seed=7)
    for _ in range(3):
        s = state.clone()
        ops.gdn_recurrent(q, k, v, b, a, A_log, dt_bias, s, backend="cuda")
    s = state.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = ops.gdn_recurrent(q, k, v, b, a, A_log, dt_bias, s, backend="cuda")
    s.zero_()
    graph.replay()
    s_ref = torch.zeros_like(state)
    ref = _recurrent_reference(q, k, v, b, a, A_log, dt_bias, s_ref)
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(s, s_ref, atol=2e-3, rtol=2e-3)