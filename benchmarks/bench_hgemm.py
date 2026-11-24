"""Benchmark BF16/FP16 dense GEMM with warm-cache CUDA Graph replay."""
import argparse
import json
import random
import statistics
from pathlib import Path

import torch
import dandan_ops as ops
from dandan_ops._extension import load_extension
from dandan_ops.functional import _supports_tma


def measure(paths, warmup, repeats, batch):
    graphs = {}
    for name, fn in paths.items():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        # Capture GPU work only; Python dispatch and first allocations are outside.
        with torch.cuda.graph(graph):
            outputs = [fn() for _ in range(batch)]
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        graphs[name] = (graph, outputs)
    samples = {name: [] for name in paths}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    rng = random.Random(12)
    for _ in range(repeats):
        order = list(paths)
        rng.shuffle(order)
        for name in order:
            start.record()
            graphs[name][0].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / batch)
    return {name: {"median_us": statistics.median(values), "samples_us": values}
            for name, values in samples.items()}


@torch.inference_mode()
def run(m, n, k, args):
    torch.manual_seed(m + n + k)
    dtype = getattr(torch, args.dtype)
    tol = 1e-2 if dtype == torch.bfloat16 else 2e-3
    x = torch.randn(m, k, dtype=dtype, device="cuda")
    w = torch.randn(n, k, dtype=dtype, device="cuda")
    expected = (x.float() @ w.float().t()).to(dtype)
    standard_b = w.t().contiguous()
    paths = {
        "torch": lambda: x @ w.t(),
        "hgemm_v8_weight_NK": lambda: ops.gemm(x, w, weight_transposed=True, backend="cuda"),
        "hgemm_v8_input_KN_with_copy": lambda: ops.gemm(x, standard_b, backend="cuda"),
    }
    if _supports_tma(x, w):
        paths["hgemm_v10_tma_weight_NK"] = lambda: ops.gemm(x, w, weight_transposed=True, backend="tma")
    errors = {}
    for name, fn in paths.items():
        actual = fn()
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
        errors[name] = {"max_abs": (actual.float() - expected.float()).abs().max().item(),
                       "relative_l2": ((actual.float() - expected.float()).norm()
                                        / expected.float().norm()).item()}
    timing = measure(paths, args.warmup, args.repeats, args.batch)
    for name, fn in paths.items():
        # Validate again after warmup and capture.
        assert torch.isfinite(fn()).all(), name
    result = {"shape_MNK": [m, n, k], "timing": timing, "errors": errors}
    print(f"{m}x{n}x{k}: " + ", ".join(f"{name}={v['median_us']:.2f}us" for name,v in timing.items()), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--shapes", nargs="+", default=["1x4096x4096", "8x4096x4096",
        "32x4096x4096", "128x4096x4096", "512x4096x4096"])
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--json", default="build/benchmarks/bench_hgemm.json")
    args = parser.parse_args()
    if min(args.warmup, args.repeats, args.batch) < 1:
        parser.error("warmup/repeats/batch must be positive")
    load_extension(required=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    result = {"gpu": torch.cuda.get_device_name(), "sm": torch.cuda.get_device_capability(),
              "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "timing_mode": "CUDA Graph replay GPU latency per call; warm cache",
              "config": vars(args), "results": []}
    for shape in args.shapes:
        m, n, k = map(int, shape.lower().split("x"))
        result["results"].append(run(m, n, k, args))
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
