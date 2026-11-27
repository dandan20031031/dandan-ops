import torch
import dandan_ops

def test_cpu_fallbacks():
    x = torch.randn(3, 8)
    w = torch.randn(8)
    b = torch.randn(8)
    other = torch.randn(8, 4)
    torch.testing.assert_close(dandan_ops.gemm(x, other), x @ other)
    torch.testing.assert_close(dandan_ops.softmax(x), torch.softmax(x, -1))
    torch.testing.assert_close(dandan_ops.rms_norm(x, w), x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * w)
    torch.testing.assert_close(dandan_ops.layer_norm(x, w, b), torch.nn.functional.layer_norm(x, (8,), w, b, 1e-5))
    torch.testing.assert_close(dandan_ops.batch_norm_infer(x, w, b), x * w + b)


def test_qwen36_elementwise_exports_and_cpu_fallbacks():
    for name in ("rms_norm_zero_centered", "residual_rms_norm_zero_centered",
                 "rms_norm_gated", "sigmoid_mul"):
        assert name in dandan_ops.__all__
    x = torch.randn(3, 8)
    w = torch.randn(8)
    r = torch.randn_like(x)
    zc = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (1.0 + w)
    torch.testing.assert_close(dandan_ops.rms_norm_zero_centered(x, w), zc)
    norm, summed = dandan_ops.residual_rms_norm_zero_centered(x, r, w)
    torch.testing.assert_close(summed, x + r)
    torch.testing.assert_close(norm, (x + r) * torch.rsqrt((x + r).square().mean(-1, keepdim=True) + 1e-6) * (1.0 + w))
    gated = dandan_ops.rms_norm_gated(x, r, w)
    assert gated.shape == x.shape
    torch.testing.assert_close(dandan_ops.sigmoid_mul(x, r), x * torch.sigmoid(r))


def test_qwen36_moe_gdn_w4a16_exports_and_cpu():
    for name in ("moe_router_topk", "moe_permute", "moe_combine", "w4a16_gemm",
                 "grouped_gemm_w4a16", "from_gptq", "gdn_conv_update", "gdn_recurrent",
                 "gdn_causal_conv", "gdn_chunk_prefill", "GDNState"):
        assert name in dandan_ops.__all__
    # router CPU fallback
    logits = torch.randn(4, 256)
    ids, w = dandan_ops.moe_router_topk(logits, 8, backend="torch")
    assert ids.shape == (4, 8) and w.shape == (4, 8)
    torch.testing.assert_close(w.sum(-1), torch.ones(4), atol=1e-5, rtol=1e-5)
    # permute/combine CPU roundtrip
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    eids = torch.randint(0, 8, (4, 4), dtype=torch.int32)
    packed, offsets, gi = dandan_ops.moe_permute(x, eids, 8, backend="torch")
    weights = torch.full((4, 4), 0.25)
    out = dandan_ops.moe_combine(packed, weights, gi, 4, backend="torch")
    torch.testing.assert_close(out, x, atol=2e-2, rtol=2e-2)
    # W4A16 CPU fallback matches dequantized linear
    q = torch.randint(0, 16, (16, 64), dtype=torch.uint8)
    packed_w = dandan_ops.pack_int4(q)
    scales = torch.rand(16, 1) + 0.1
    zeros = torch.full((16, 1), 8, dtype=torch.int32)
    xx = torch.randn(2, 64, dtype=torch.bfloat16)
    weight = dandan_ops.dequantize_int4(packed_w, scales, zeros, 64, 64).to(torch.bfloat16)
    torch.testing.assert_close(dandan_ops.w4a16_gemm(xx, packed_w, scales, zeros, 64, backend="torch"),
                               torch.nn.functional.linear(xx, weight), atol=2e-2, rtol=2e-2)
