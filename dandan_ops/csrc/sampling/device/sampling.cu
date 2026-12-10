// Greedy token selection on the device; the id stays on the GPU so a decode
// step can be captured in a CUDA Graph without a D2H copy.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <climits>
#include <dandan_ops/sampling/kernel/argmax.cuh>

namespace {

at::Tensor sample(const at::Tensor& logits, double temperature, int64_t top_k, double top_p) {
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2, "sample expects CUDA logits=[rows, vocab]");
    TORCH_CHECK(logits.is_contiguous(), "sample logits must be contiguous");
    TORCH_CHECK(logits.size(0) > 0 && logits.size(1) > 0 && logits.size(1) <= INT_MAX &&
                logits.size(0) <= INT_MAX, "sample logits exceed the supported range");
    // Randomness is a stateful, host-side contract; the CUDA backend only owns
    // the deterministic path so it can be captured in a graph.
    TORCH_CHECK(temperature <= 0.0 && top_k <= 0 && top_p >= 1.0,
                "CUDA sample supports greedy only (temperature<=0, top_k<=0, top_p>=1)");
    const c10::cuda::CUDAGuard guard(logits.device());
    const int rows = int(logits.size(0));
    const int vocab = int(logits.size(1));
    auto out = at::empty({rows}, logits.options().dtype(at::kLong));
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();

    // Split across columns when rows alone would underutilize the GPU.
    constexpr int kTargetBlocks = 256;
    constexpr int kMinChunk = 2048;
    const bool use_splitk = (rows < 64 && vocab >= kMinChunk * 2);

    auto launch = [&](auto sample_type) {
        using scalar_t = decltype(sample_type);
        const scalar_t* ptr = reinterpret_cast<const scalar_t*>(logits.const_data_ptr());
        int64_t* out_ptr = reinterpret_cast<int64_t*>(out.mutable_data_ptr());
        if (use_splitk) {
            constexpr int kVec = dandan_ops::sampling::Vec16<scalar_t>::kElems;
            int splits = std::min(256, std::max(2, (kTargetBlocks + rows - 1) / rows));
            splits = std::min(splits, vocab / kMinChunk);
            if (splits >= 2) {
                // Round chunk up to a multiple of kVec so each split stays 16B-aligned.
                int chunk = ((vocab + splits - 1) / splits + kVec - 1) / kVec * kVec;
                splits = (vocab + chunk - 1) / chunk;
                auto pvals = at::empty({rows, splits}, logits.options().dtype(at::kFloat));
                auto pidxs = at::empty({rows, splits}, logits.options().dtype(at::kInt));
                const dim3 grid1(splits, rows);
                dandan_ops::sampling::argmax_stage1_kernel<scalar_t>
                    <<<grid1, 256, 0, stream>>>(
                        ptr, pvals.mutable_data_ptr<float>(), pidxs.mutable_data_ptr<int>(),
                        vocab, splits, chunk);
                const int threads2 = splits <= 32 ? 32 : (splits <= 128 ? 128 : 256);
                dandan_ops::sampling::argmax_stage2_kernel
                    <<<rows, threads2, 0, stream>>>(
                        pvals.const_data_ptr<float>(), pidxs.const_data_ptr<int>(),
                        out_ptr, splits);
                return;
            }
        }
        const int threads = vocab >= 4096 ? 256 : 128;
        dandan_ops::sampling::argmax_kernel<scalar_t>
            <<<rows, threads, 0, stream>>>(ptr, out_ptr, vocab);
    };
    switch (logits.scalar_type()) {
        case at::kHalf: launch(half{}); break;
        case at::kBFloat16: launch(__nv_bfloat16{}); break;
        case at::kFloat: launch(float{}); break;
        default: TORCH_CHECK(false, "sample supports FP16, BF16 or FP32 logits");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
} // namespace

TORCH_LIBRARY_FRAGMENT(dandan_ops, m) {
    m.def("sample(Tensor logits, float temperature=0., int top_k=0, float top_p=1.) -> Tensor");
}
TORCH_LIBRARY_IMPL(dandan_ops, CUDA, m) { m.impl("sample", &sample); }
