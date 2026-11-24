"""Benchmark BF16 DeepSeek V3.2 DSA on repeated inputs with CUDA Graph events."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

import dandan_ops as ops

if __package__:
    from .bench_hgemm import measure
else:
    from bench_hgemm import measure


SCALE = 192**-0.5
TOPK = 2048
PAGE_SIZE = 16


def torch_attention(q, selected_kv, valid=None):
    scores = torch.bmm(q, selected_kv.transpose(1, 2), out_dtype=torch.float32) * SCALE
    if valid is not None:
        scores = scores.masked_fill(~valid[:, None], -torch.inf)
    return torch.bmm(scores.softmax(-1).to(q.dtype), selected_kv[..., :512])


def torch_prefill(q, kv, indices):
    outputs = []
    # Bound the size of the gathered [Q, topk, 576] temporary.
    for q_tile, id_tile in zip(q.split(16), indices.split(16)):
        valid = id_tile >= 0
        selected = kv[id_tile.clamp_min(0).long()]
        outputs.append(torch_attention(q_tile, selected, valid))
    return torch.cat(outputs)


def indexer_inputs(batch, queries, keys, heads):
    q = torch.randn(batch, queries, heads, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, keys, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(batch, queries, heads, device="cuda") / (heads * 128)**0.5
    return q, k, w


def run_case(mode, batch, queries, keys, args):
    index_args = indexer_inputs(batch, queries, keys, args.index_heads)
    q = torch.randn(batch, queries, args.heads, 576, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(batch, keys, 576, device="cuda", dtype=torch.bfloat16)
    start = keys - queries

    def indexer():
        return ops.dsa_indexer(*index_args, query_start=start, topk=TOPK)

    indices = indexer()
    if mode == "prefill":
        def cuda_attention(ids):
            return ops.sparse_mla_prefill(q, kv, ids, query_start=start, backend="cuda")

        def torch_sparse():
            return torch.stack([torch_prefill(q[b], kv[b], indices[b]) for b in range(batch)])

        def reference():
            return ops.sparse_mla_prefill(q, kv, indices, query_start=start, backend="torch")
    else:
        physical = torch.randperm(batch * keys // PAGE_SIZE, device="cuda")
        tables = physical.reshape(batch, -1).int()
        cache = torch.empty_like(kv).view(-1, PAGE_SIZE, 576)
        cache[physical] = kv.view(-1, PAGE_SIZE, 576)
        lengths = torch.full((batch,), keys, device="cuda", dtype=torch.int32)
        q = q[:, 0]

        def cuda_attention(ids):
            return ops.sparse_mla_decode(q, cache, ids[:, 0], tables, lengths, backend="cuda")

        def torch_sparse():
            ids = indices[:, 0].long()
            pages = tables.gather(1, ids // PAGE_SIZE)
            return torch_attention(q, cache[pages.long(), ids % PAGE_SIZE])

        def reference():
            return ops.sparse_mla_decode(q, cache, indices[:, 0], tables, lengths, backend="torch")

    expected = reference()
    paths = {
        "cuda_sparse": lambda: cuda_attention(indices),
        "torch_sparse_bf16_bmm": torch_sparse,
        "indexer_fp32": indexer,
        "indexer_and_cuda": lambda: cuda_attention(indexer()),
    }
    if mode == "decode":
        # Dense workload comparison on the same latent values in contiguous
        # storage. With K <= topk the two workloads select the same tokens.
        paths["torch_dense_contiguous_bf16_bmm"] = lambda: torch_attention(q, kv)

    errors = {}
    for name in ("cuda_sparse", "torch_sparse_bf16_bmm", "indexer_and_cuda"):
        output = paths[name]()
        torch.testing.assert_close(output, expected, atol=1.6e-2, rtol=1.6e-2)
        errors[name] = (output.float() - expected.float()).abs().max().item()

    timing = measure(paths, args.warmup, args.repeats, args.graph_calls)
    result = {
        "operation": mode, "batch": batch, "q_len": queries, "kv_len": keys,
        "index_width": indices.size(-1), "max_abs_error_vs_fp32": errors, "timing": timing,
    }
    print(mode, batch, queries, keys, {name: round(t["median_us"], 2) for name, t in timing.items()},
          flush=True)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=int, default=128)
    parser.add_argument("--index-heads", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--graph-calls", type=int, default=2)
    parser.add_argument("--json", type=Path, default=Path("build/benchmarks/bench_dsa.json"))
    args = parser.parse_args()
    if min(args.heads, args.index_heads, args.warmup, args.repeats, args.graph_calls) < 1:
        parser.error("heads and timing counts must be positive")

    torch.manual_seed(32)
    torch.set_float32_matmul_precision("highest")
    cases = [
        ("prefill", 1, 128, 128),
        ("prefill", 1, 512, 512),
        ("prefill", 1, 64, 4096),
        ("prefill", 1, 64, 16384),
        ("decode", 1, 1, 512),
        ("decode", 1, 1, 4096),
        ("decode", 1, 1, 16384),
        ("decode", 1, 1, 32768),
        ("decode", 4, 1, 16384),
    ]
    root = Path(__file__).resolve().parents[1]
    tracked_sources = (
        "benchmarks/bench_dsa.py", "benchmarks/bench_hgemm.py", "dandan_ops/dsa.py",
        "dandan_ops/csrc/attention/device/sparse_mla.cu", "include/dandan_ops/attention/kernel/decode.cuh",
        "include/dandan_ops/attention/kernel/sparse_mla.cuh",
    )
    report = {
        "gpu": torch.cuda.get_device_name(), "sm": torch.cuda.get_device_capability(),
        "torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
        "config": vars(args) | {"json": str(args.json), "page_size": PAGE_SIZE, "topk": TOPK},
        "timing_mode": (
            "CUDA Graph GPU events, median per call, repeated fixed inputs. "
            "Sparse Torch includes gather and BF16 bmm with FP32 scores. "
            "Decode dense comparison uses contiguous KV and all tokens. "
            "Combined timing includes the indexer with FP32 score accumulation and sparse CUDA attention. "
            "Excludes host dispatch, input preparation, cache writes, and model scheduling."
        ),
        "source_sha256": {
            path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in tracked_sources
        },
        "results": [run_case(*case, args) for case in cases],
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
