"""Reproduce the representative public operator timings in the README."""

import argparse
import hashlib
import json
import platform
import statistics
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import dandan_ops as ops

if __package__:
    from .bench_attention_layouts import gathered_sdpa
    from .bench_dsa import indexer_inputs, torch_attention, torch_prefill
    from .bench_hgemm import measure
else:
    from bench_attention_layouts import gathered_sdpa
    from bench_dsa import indexer_inputs, torch_attention, torch_prefill
    from bench_hgemm import measure


def rand(*shape, dtype=torch.bfloat16):
    return torch.randn(*shape, dtype=dtype, device="cuda")


def ints(values):
    return torch.tensor(list(values), dtype=torch.int32, device="cuda")


def int4(n, k, group=128):
    q = torch.randint(0, 16, (n, k), device="cuda", dtype=torch.uint8)
    packed = ops.pack_int4(q)
    scales = torch.full((n, k // group), 1 / 128, device="cuda")
    zeros = torch.full_like(scales, 8, dtype=torch.int32)
    return q, packed, scales, zeros


def wall_time(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(21):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e6)
    return statistics.median(samples)


def elementwise_cases(record, pair):
    x, r, w = rand(32, 4096), rand(32, 4096), rand(4096)
    f, a, b = rand(32, 4096, dtype=torch.float32), w.float(), rand(4096, dtype=torch.float32)
    for name, args, baseline in [
        ("softmax", (f,), "torch.softmax"),
        ("rms_norm", (x, w), "PyTorch reference"),
        ("layer_norm", (f, a, b), "F.layer_norm"),
        ("batch_norm_infer", (f, a, b), "PyTorch affine"),
        ("residual_rms_norm", (x, r, w), "PyTorch reference"),
        ("silu_and_mul", (x, r), "PyTorch reference"),
        ("rms_norm_zero_centered", (x, w), "PyTorch reference"),
        ("residual_rms_norm_zero_centered", (x, r, w), "PyTorch reference"),
        ("rms_norm_gated", (x, r, w), "PyTorch reference"),
        ("sigmoid_mul", (x, r), "PyTorch reference"),
        ("residual_add", (x, r), "torch.add"),
    ]:
        dtype = "FP32" if args[0].dtype == torch.float32 else "BF16"
        pair(name, f"`[32,4096]` {dtype}", args, baseline)
    pair("embedding", "`[32768,2048]`, 32 IDs, BF16",
         (rand(32768, 2048), ints(range(0, 32768, 1024))), "F.embedding")
    angles = rand(32, 64)
    pair("rope", "T=32, Hq/Hkv=16/8, D=128, BF16",
         (rand(32, 16, 128), rand(32, 8, 128), angles.cos(), angles.sin()), "PyTorch reference",
         atol=0.02)
    logits = rand(8, 151936, dtype=torch.float32)
    pair("sample", "`[8,151936]` FP32, greedy", (logits,), "torch.argmax")
    record("sample", "`[8,151936]` FP32, temperature=0.8, top-k=50",
           lambda: ops.sample(logits, temperature=0.8, top_k=50, backend="torch"))


def linear_cases(record, pair):
    x, w = rand(128, 2048), rand(2048, 2048) / 2048**0.5
    for backend, route in [("cuda", "cp.async"), ("tma", "TMA")]:
        record("gemm", f"M/N/K=128/2048/2048, BF16, {route}",
               lambda: ops.gemm(x, w, weight_transposed=True, backend=backend),
               lambda: F.linear(x, w), "F.linear")

    n, k = 1024, 2048
    q, packed, scales, zeros = int4(n, k)
    w = ops.dequantize_int4(packed, scales, zeros, k, 128).bfloat16()
    for m, route in [(1, "GEMV"), (2, "GEMV"), (64, "fused MMA"), (512, "dequant + GEMM")]:
        x = rand(m, k)
        record("w4a16_gemm", f"M/N/K={m}/{n}/{k}, BF16, g=128, {route}",
               lambda: ops.w4a16_gemm(x, packed, scales, zeros, backend="cuda"),
               lambda: F.linear(x, w), "BF16 Linear, pre-dequantized")
    x = rand(1, k)
    layer = ops.QuantizedLinear(packed, scales, zeros, k, 128, backend="cuda")
    record("QuantizedLinear", "M/N/K=1/1024/2048, BF16, g=128, no bias",
           lambda: layer(x), lambda: F.linear(x, w), "BF16 Linear, pre-dequantized")

    record("pack_int4", "`[1024,2048]` uint8",
           lambda: ops.pack_int4(q), wall=True)
    record("unpack_int4", "`[1024,256]` int32",
           lambda: ops.unpack_int4(packed, k), wall=True)
    record("dequantize_int4", "N/K=1024/2048, g=128, FP32 output",
           lambda: ops.dequantize_int4(packed, scales, zeros, k, 128), wall=True)
    gptq_weight = packed.t().contiguous()
    gptq_scales = scales.t().contiguous().half()
    gptq_zeros = torch.zeros(k // 128, n // 8, device="cuda", dtype=torch.int32)
    record("from_gptq", "N/K=1024/2048, g=128, FP16 scales",
           lambda: ops.from_gptq(gptq_weight, gptq_scales, gptq_zeros), wall=True)


def moe_cases(record, pair):
    experts, n, k, rows = 16, 1024, 1024, 16
    w = rand(experts, n, k) / k**0.5
    x = rand(experts * rows, k)
    offsets = ints(range(0, x.shape[0] + 1, rows))
    chunks = tuple(zip(x.split(rows), w.unbind()))
    record("grouped_gemm", "E=16, M/e=16, N/K=1024/1024, BF16",
           lambda: ops.grouped_gemm(x, w, offsets, backend="cuda"),
           lambda: torch.cat([F.linear(a, b) for a, b in chunks]), "Per-expert F.linear")

    _, packed, scales, zeros = int4(experts * n, k)
    w = ops.dequantize_int4(packed, scales, zeros, k, 128).bfloat16().view(experts, n, k)
    slots = ints(reversed(range(experts)))
    cache = (packed.view(experts, n, -1), scales.view(experts, n, -1), zeros.view(experts, n, -1))
    for rows in (1, 32):
        x = rand(experts * rows, k)
        offsets = ints(range(0, x.shape[0] + 1, rows))
        chunks = tuple(zip(x.split(rows), reversed(w.unbind())))
        record("grouped_gemm_w4a16", f"E=16, M/e={rows}, N/K=1024/1024, BF16, g=128",
               lambda: ops.grouped_gemm_w4a16(x, *cache, offsets, slots, backend="cuda"),
               lambda: torch.cat([F.linear(a, b) for a, b in chunks]), "Per-expert BF16 Linear, pre-dequantized")

    pair("moe_router_topk", "T=128, E=256, top-k=8, FP32",
         (rand(128, 256, dtype=torch.float32), 8), "PyTorch softmax + top-k")
    t, top_k, hidden = 64, 8, 512
    x = rand(t, k)
    ids = (ints(range(t))[:, None] + ints(range(top_k))[None, :]) % experts
    weights = rand(t, top_k, dtype=torch.float32).softmax(-1)
    shape = "T=64, E=16, top-k=8, K=1024, BF16"
    packed, offsets, inverse = ops.moe_permute(x, ids, experts, backend="cuda")
    reference_packed, reference_offsets, reference_inverse = ops.moe_permute(x, ids, experts, backend="torch")
    torch.testing.assert_close(offsets, reference_offsets)
    torch.testing.assert_close(packed[inverse.long()], reference_packed[reference_inverse.long()])
    pair("moe_permute", shape, (x, ids, experts), "PyTorch stable sort", compare=False)
    pair("moe_combine", shape, (rand(t * top_k, k), weights, reference_inverse, top_k), "PyTorch gather + sum")
    gate_up = rand(experts, 2 * hidden, k) / k**0.5
    down = rand(experts, k, hidden) / hidden**0.5
    counts = Counter(ids.flatten().tolist())
    counts = [counts[e] for e in range(experts)]

    def torch_ffn():
        packed, _, inverse = ops.moe_permute(x, ids, experts, backend="torch")
        gate, up = torch.cat([F.linear(a, w) for a, w in zip(packed.split(counts), gate_up)]).chunk(2, dim=-1)
        hidden_rows = F.silu(gate) * up
        projected = torch.cat([F.linear(a, w) for a, w in zip(hidden_rows.split(counts), down)])
        return ops.moe_combine(projected, weights, inverse, top_k, backend="torch")

    record("moe_ffn", shape + ", H=512",
           lambda: ops.moe_ffn(x, gate_up, down, ids, weights, backend="cuda"),
           torch_ffn, "PyTorch dispatch + per-expert Linear", atol=0.02)


def attention_cases(record, pair):
    # This cuDNN backend supports the D128 dense cases.
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        for q_len in (128, 1):
            k_len = 128 if q_len > 1 else 1024
            pair("flash_attention", f"B=1, Hq/Hkv=16/4, D=128, Q/K={q_len}/{k_len}, BF16",
                 (rand(1, 16, q_len, 128), rand(1, 4, k_len, 128), rand(1, 4, k_len, 128)),
                 "cuDNN SDPA", causal=True, query_start=k_len - q_len, atol=0.016)

    # Packed suffix prefill builds an explicit causal mask per sequence.
    q_lens, k_lens = [1, 17, 129], [17, 65, 257]
    plan = ops.prepare_varlen_attention(q_lens, k_lens, [k - q for k, q in zip(k_lens, q_lens)], device="cuda")
    with sdpa_kernel(SDPBackend.MATH):
        pair("flash_attention_varlen", "Hq/Hkv=16/4, D=256, Q=(1,17,129), K=(17,65,257), BF16",
             (rand(sum(q_lens), 16, 256), rand(sum(k_lens), 4, 256), rand(sum(k_lens), 4, 256), plan),
             "Per-sequence math SDPA", atol=0.016)

    lengths, width, page = [512, 4096, 8192], 512, 16
    tables = torch.randperm(len(lengths) * width).reshape(len(lengths), width)
    plan = ops.prepare_paged_attention(tables, lengths, num_blocks=tables.numel(), block_size=page, device="cuda")
    device_tables = tables.cuda()
    q, k, v = rand(3, 16, 256), rand(tables.numel(), page, 4, 256), rand(tables.numel(), page, 4, 256)
    with sdpa_kernel(SDPBackend.MATH):
        record("paged_attention", "B=3, Hq/Hkv=16/4, D=256, K=(512,4096,8192), page=16, BF16",
               lambda: ops.paged_attention(q, k, v, plan, backend="cuda"),
               lambda: gathered_sdpa(q, k, v, device_tables, lengths, page), "Gather + per-sequence math SDPA",
               atol=0.016)

    keys, heads, top_k = 4096, 128, 2048
    index_args = indexer_inputs(1, 1, keys, 64)
    record("dsa_indexer", "B=1, Q/K=1/4096, H=64, D=128, top-k=2048, BF16",
           lambda: ops.dsa_indexer(*index_args, query_start=keys - 1, topk=top_k))
    kv = rand(1, keys, 576)
    q = rand(1, 16, heads, 576)
    indices = torch.randperm(keys - 16, device="cuda", dtype=torch.int32)[:top_k].repeat(1, 16, 1)
    record("sparse_mla_prefill", "B=1, Q/K=16/4096, H=128, D=576, top-k=2048, BF16",
           lambda: ops.sparse_mla_prefill(q, kv, indices, query_start=keys - 16, backend="cuda"),
           lambda: torch_prefill(q[0], kv[0], indices[0]).unsqueeze(0), "Gather + BF16 BMM",
           atol=0.016)
    q = rand(1, heads, 576)
    tables = torch.randperm(keys // page, device="cuda", dtype=torch.int32)[None]
    cache = kv.view(-1, page, 576)
    indices = indices[:, 0].contiguous()
    lengths = ints([keys])

    def torch_sparse_decode():
        ids = indices.long()
        pages = tables.gather(1, ids // page).long()
        return torch_attention(q, cache[pages, ids % page])

    record("sparse_mla_decode", "B=1, Q/K=1/4096, H=128, D=576, top-k=2048, page=16, BF16",
           lambda: ops.sparse_mla_decode(q, cache, indices, tables, lengths, backend="cuda"),
           torch_sparse_decode, "Gather + BF16 BMM", atol=0.016)


def gdn_cases(record, pair):
    c, b, hk, hv, d = 8192, 4, 16, 32, 128
    conv = rand(c, 4) / 2
    qkv, state = rand(b, c), rand(b, c, 3)
    reference_conv_state = state.clone()
    record("gdn_conv_update", "B=4, C=8192, kernel=4, BF16",
           lambda: ops.gdn_conv_update(qkv, state, conv, backend="cuda"),
           lambda: ops.gdn_conv_update(qkv, reference_conv_state, conv, backend="torch"),
           "PyTorch convolution step", atol=0.02)
    qkv = rand(256, c)
    host_bounds = torch.tensor([0, 96, 256], dtype=torch.int32)
    device_bounds = host_bounds.cuda()
    record("gdn_causal_conv", "T=(96,160), C=8192, kernel=4, BF16",
           lambda: ops.gdn_causal_conv(qkv, conv, device_bounds, backend="cuda"),
           lambda: ops.gdn_causal_conv(qkv, conv, host_bounds, backend="torch"),
           "Per-sequence F.conv1d", atol=0.02)
    a_log, bias = rand(hv, dtype=torch.float32), rand(hv, dtype=torch.float32)
    q, k, v, beta, a = rand(b, hk, d), rand(b, hk, d), rand(b, hv, d), rand(b, hv), rand(b, hv)
    state = torch.zeros(b, hv, d, d, device="cuda")
    reference_state = state.clone()
    record("gdn_recurrent", "B=4, Hk/Hv=16/32, D=128, BF16 + FP32 state",
           lambda: ops.gdn_recurrent(q, k, v, beta, a, a_log, bias, state, backend="cuda"),
           lambda: ops.gdn_recurrent(q, k, v, beta, a, a_log, bias, reference_state, backend="torch"),
           "PyTorch recurrent step", atol=0.016)

    t = 128
    q, k, v, beta, a = rand(1, t, hk, d), rand(1, t, hk, d), rand(1, t, hv, d), rand(1, t, hv), rand(1, t, hv)
    state = torch.zeros(1, hv, d, d, device="cuda")
    record("gdn_chunk_prefill", "B=1, T=128, Hk/Hv=16/32, D=128, chunk=64, BF16 + FP32 state",
           lambda: ops.gdn_chunk_prefill(q, k, v, beta, a, a_log, bias, state))
    packed = [x.squeeze(0) for x in (q, k, v, beta, a)]
    state = torch.zeros(2, hv, d, d, device="cuda")
    bounds = ints([0, 64, 128])
    record("gdn_chunk_prefill", "T=(64,64), Hk/Hv=16/32, D=128, chunk=64, BF16 + FP32 state",
           lambda: ops.gdn_chunk_prefill(*packed, a_log, bias, state, cu_seqlens=bounds), wall=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=Path("build/benchmarks/operator_overview.json"))
    args = parser.parse_args()
    torch.manual_seed(37)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    results = []

    def record(name, shape, fn, ref=None, baseline=None, *, wall=False, compare=True, atol=0.01):
        if ref and compare:
            torch.testing.assert_close(fn(), ref(), rtol=0.02, atol=atol)
        if wall:
            elapsed, ref_elapsed = wall_time(fn), None
        else:
            paths = {"operator": fn}
            if ref:
                paths["reference"] = ref
            timing = measure(paths, warmup=5, repeats=21, batch=16)
            elapsed = timing["operator"]["median_us"]
            ref_elapsed = timing["reference"]["median_us"] if ref else None
        results.append(dict(operator=name, shape=shape, us=elapsed, baseline=baseline,
                            baseline_us=ref_elapsed, timing="wall" if wall else "graph"))
        print(f"{name:34} {elapsed:9.2f} us   {shape}", flush=True)

    def pair(name, shape, inputs, baseline, *, compare=True, atol=0.01, **kwargs):
        op = getattr(ops, name)
        record(name, shape, lambda: op(*inputs, backend="cuda", **kwargs),
               lambda: op(*inputs, backend="torch", **kwargs), baseline, compare=compare, atol=atol)

    for cases in (linear_cases, moe_cases, attention_cases, elementwise_cases, gdn_cases):
        cases(record, pair)
    extension, = (Path(path) for path in torch.ops.loaded_libraries if Path(path).stem.startswith("_C."))
    report = dict(gpu=torch.cuda.get_device_name(), sm=torch.cuda.get_device_capability(),
                  os=platform.platform(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  extension_sha256=hashlib.sha256(extension.read_bytes()).hexdigest(), results=results)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
