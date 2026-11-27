"""GDN prefill: causal conv + chunked delta rule vs recurrent ground truth."""
import pytest
import torch
import torch.nn.functional as F

import dandan_ops as ops
from dandan_ops._extension import load_extension
from dandan_ops.gdn import _causal_conv_reference


@pytest.fixture
def gpu():
    if not torch.cuda.is_available() or not load_extension():
        pytest.skip("built CUDA extension required")
    return "cuda"


def test_causal_conv_varlen(gpu):
    torch.manual_seed(1)
    C, K = 256, 4
    lens = [10, 7, 16]
    total = sum(lens)
    cu = torch.tensor([0, 10, 17, 33], device=gpu, dtype=torch.int32)
    qkv = torch.randn(total, C, device=gpu, dtype=torch.bfloat16)
    weight = torch.randn(C, K, device=gpu, dtype=torch.bfloat16) * 0.5
    out = ops.gdn_causal_conv(qkv, weight, cu, backend="cuda")
    ref = _causal_conv_reference(qkv, weight, cu)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


def test_causal_conv_single_matches_conv1d(gpu):
    torch.manual_seed(2)
    C, K, T = 64, 4, 20
    qkv = torch.randn(T, C, device=gpu, dtype=torch.bfloat16)
    weight = torch.randn(C, K, device=gpu, dtype=torch.bfloat16) * 0.5
    cu = torch.tensor([0, T], device=gpu, dtype=torch.int32)
    out = ops.gdn_causal_conv(qkv, weight, cu, backend="cuda")
    conv = F.conv1d(qkv.t().unsqueeze(0), weight.unsqueeze(1), padding=K - 1, groups=C)[..., :T]
    ref = F.silu(conv.squeeze(0).t()).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


def make_seq(gpu, B=1, T=128, Hk=16, Hv=32, D=128, seed=3):
    torch.manual_seed(seed)
    q = torch.randn(B, T, Hk, D, device=gpu, dtype=torch.bfloat16)
    k = torch.randn(B, T, Hk, D, device=gpu, dtype=torch.bfloat16)
    v = torch.randn(B, T, Hv, D, device=gpu, dtype=torch.bfloat16)
    b = torch.randn(B, T, Hv, device=gpu, dtype=torch.bfloat16)
    a = torch.randn(B, T, Hv, device=gpu, dtype=torch.bfloat16)
    A_log = torch.log(torch.rand(Hv, device=gpu) * 16 + 0.01).float()
    dt_bias = torch.ones(Hv, device=gpu).float()
    return q, k, v, b, a, A_log, dt_bias


def recurrent_oracle(q, k, v, b, a, A_log, dt_bias, state):
    B, T, Hk, D = q.shape
    Hv = v.shape[2]
    outs = []
    for t in range(T):
        o = ops.gdn_recurrent(q[:, t], k[:, t], v[:, t], b[:, t], a[:, t],
                              A_log, dt_bias, state, backend="torch")
        outs.append(o)
    return torch.stack(outs, dim=1)


def test_chunk_matches_recurrent(gpu):
    q, k, v, b, a, A_log, dt_bias = make_seq(gpu, T=128)
    B, T, Hk, D = q.shape
    Hv = v.shape[2]
    s_chunk = torch.zeros(B, Hv, D, D, device=gpu)
    s_ref = torch.zeros(B, Hv, D, D, device=gpu)
    out = ops.gdn_chunk_prefill(q, k, v, b, a, A_log, dt_bias, s_chunk, backend="cuda")
    ref = recurrent_oracle(q, k, v, b, a, A_log, dt_bias, s_ref)
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(s_chunk, s_ref, atol=3e-3, rtol=3e-3)


def test_chunk_initial_state(gpu):
    q, k, v, b, a, A_log, dt_bias = make_seq(gpu, T=96, seed=5)
    B, T, Hk, D = q.shape
    Hv = v.shape[2]
    init = torch.randn(B, Hv, D, D, device=gpu) * 0.1
    s_chunk, s_ref = init.clone(), init.clone()
    out = ops.gdn_chunk_prefill(q, k, v, b, a, A_log, dt_bias, s_chunk, backend="cuda")
    ref = recurrent_oracle(q, k, v, b, a, A_log, dt_bias, s_ref)
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(s_chunk, s_ref, atol=3e-3, rtol=3e-3)


def test_chunk_varlen(gpu):
    q, k, v, b, a, A_log, dt_bias = make_seq(gpu, B=1, T=80, seed=7)
    Hk, D = q.shape[2], q.shape[3]
    Hv = v.shape[2]
    cu = torch.tensor([0, 30, 80], device=gpu, dtype=torch.int32)
    s_chunk = torch.zeros(2, Hv, D, D, device=gpu)
    out = ops.gdn_chunk_prefill(q.squeeze(0), k.squeeze(0), v.squeeze(0), b.squeeze(0),
                                a.squeeze(0), A_log, dt_bias, s_chunk, cu_seqlens=cu, backend="cuda")
    # reference per sequence
    refs = []
    for bidx, (lo, hi) in enumerate([(0, 30), (30, 80)]):
        sr = torch.zeros(1, Hv, D, D, device=gpu)
        r = recurrent_oracle(q[:, lo:hi], k[:, lo:hi], v[:, lo:hi], b[:, lo:hi],
                             a[:, lo:hi], A_log, dt_bias, sr)
        refs.append(r.squeeze(0))
        torch.testing.assert_close(s_chunk[bidx], sr.squeeze(0), atol=3e-3, rtol=3e-3)
    ref = torch.cat(refs, dim=0)
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)