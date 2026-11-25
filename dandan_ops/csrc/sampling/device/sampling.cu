// Greedy token selection on the device; the id stays on the GPU so a decode
// step can be captured in a CUDA Graph without a D2H copy.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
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
    auto out = at::empty({logits.size(0)}, logits.options().dtype(at::kLong));
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const int vocab = int(logits.size(1));
    const int threads = vocab >= 4096 ? 256 : 128;
    auto launch = [&](auto sample_type) {
        using scalar_t = decltype(sample_type);
        dandan_ops::sampling::argmax_kernel<scalar_t>
            <<<int(logits.size(0)), threads, 0, stream>>>(
                reinterpret_cast<const scalar_t*>(logits.const_data_ptr()),
                reinterpret_cast<int64_t*>(out.mutable_data_ptr()), vocab);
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
