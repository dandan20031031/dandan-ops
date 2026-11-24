"""Measure packed BF16 Grouped GEMM against one launch per active expert."""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import dandan_ops as ops

if __package__:
    from .bench_hgemm import measure
else:
    from bench_hgemm import measure


@torch.inference_mode()
def run(args):
    torch.manual_seed(173)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    gpu = torch.cuda.get_device_name()
    peak = args.peak_bf16_tflops
    if peak is None:
        if gpu != "NVIDIA GeForce RTX 5080":
            raise ValueError("specify --peak-bf16-tflops for this GPU")
        # NVIDIA RTX Blackwell GPU Architecture whitepaper, Appendix B.
        peak = 112.6
    shapes = {
        "small": [2] * args.experts,
        "uniform": [16] * args.experts,
        "skewed": [14 * args.experts + 2] + [2] * (args.experts - 1),
        "large": [64] * args.experts,
    }
    weight = torch.randn(args.experts, args.n, args.k, dtype=torch.bfloat16, device="cuda")
    report = {"gpu": gpu, "config": vars(args), "dense_bf16_fp32_accum_peak_tflops": peak,
              "torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
              "timing": "warm-cache CUDA Graph GPU time per call, packed input, includes tile preparation",
              "results": {}}
    baseline = None
    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        for key in ("gpu", "torch", "torch_cuda", "dense_bf16_fp32_accum_peak_tflops", "timing"):
            if baseline[key] != report[key]:
                raise ValueError(f"baseline {key} does not match")
        for key in ("n", "k", "experts", "warmup", "repeats", "batch"):
            if baseline["config"][key] != report["config"][key]:
                raise ValueError(f"baseline {key} does not match")
    for name, counts in shapes.items():
        x = torch.randn(sum(counts), args.k, dtype=torch.bfloat16, device="cuda") / args.k**0.5
        offsets = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()],
                               device="cuda", dtype=torch.int32)
        chunks = tuple(zip(x.split(counts), weight.unbind()))
        paths = {
            "grouped_cuda": lambda: ops.grouped_gemm(x, weight, offsets, backend="cuda"),
            "expert_linear": lambda: torch.cat([F.linear(chunk, w) for chunk, w in chunks]),
            "expert_cuda": lambda: torch.cat([ops.gemm(chunk, w, weight_transposed=True, backend="cuda")
                                              for chunk, w in chunks]),
        }
        expected = torch.cat([F.linear(chunk.float(), w.float()).bfloat16() for chunk, w in chunks])
        for fn in paths.values():
            torch.testing.assert_close(fn(), expected, atol=2e-3, rtol=1e-2)
        timing = measure(paths, args.warmup, args.repeats, args.batch)
        useful_flops = 2 * sum(counts) * args.n * args.k
        linear_time = timing["expert_linear"]["median_us"]
        metrics = {
            path: {
                "mfu_percent": 100 * useful_flops / (peak * 1e6 * stats["median_us"]),
                "speedup_vs_expert_linear": linear_time / stats["median_us"],
            }
            for path, stats in timing.items()
        }
        if baseline is not None:
            previous = baseline["results"][name]
            if previous["expert_rows"] != counts:
                raise ValueError(f"baseline expert rows do not match for {name}")
            old_mfu = previous["metrics"]["grouped_cuda"]["mfu_percent"]
            new_mfu = metrics["grouped_cuda"]["mfu_percent"]
            metrics["grouped_cuda"]["speedup_vs_previous"] = new_mfu / old_mfu
            print(f"{name}: {new_mfu / old_mfu:.3f}x vs previous Grouped GEMM")
        report["results"][name] = {"expert_rows": counts, "useful_flops": useful_flops,
                                   "metrics": metrics}
        print(f"{name}: " + ", ".join(
            f"{path}={value['mfu_percent']:.2f}% MFU, {value['speedup_vs_expert_linear']:.2f}x vs Linear"
            for path, value in metrics.items()))
    output = Path(args.json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--peak-bf16-tflops", type=float, help="dense BF16 Tensor Core peak with FP32 accumulation")
    parser.add_argument("--baseline", help="compare Grouped GEMM to a prior JSON from this benchmark")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--json", default="build/benchmarks/bench_grouped_gemm.json")
    args = parser.parse_args()
    if min(args.experts, args.n, args.k, args.warmup, args.repeats, args.batch) < 1:
        parser.error("counts and dimensions must be positive")
    if args.peak_bf16_tflops is not None and (
            not math.isfinite(args.peak_bf16_tflops) or args.peak_bf16_tflops <= 0):
        parser.error("--peak-bf16-tflops must be finite and positive")
    run(args)


if __name__ == "__main__":
    main()
