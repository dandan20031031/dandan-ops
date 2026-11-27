// MoE permute/combine launchers. Validate tensors, guard device, take the current
// stream and launch; algorithms live in the kernel header. No __global__ here.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <dandan_ops/moe/kernel/dispatch.cuh>
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <climits>

namespace {
using dandan_moe::DISPATCH_THREADS;
using dandan_moe::permute_hist_kernel;
using dandan_moe::permute_prefix_kernel;
using dandan_moe::permute_scatter_kernel;
using dandan_moe::combine_kernel;

std::vector<at::Tensor> permute(const at::Tensor& x, const at::Tensor& ids, int64_t experts) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2, "permute expects x=[T,K] contiguous CUDA");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "permute expects BF16 x");
    TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.dim() == 2 && ids.scalar_type() == at::kInt,
                "permute expects ids=[T,top_k] int32 CUDA");
    TORCH_CHECK(ids.size(0) == x.size(0), "permute ids/x token mismatch");
    TORCH_CHECK(experts > 0 && experts <= INT_MAX, "invalid expert count");
    TORCH_CHECK(!c10::GradMode::is_enabled() || (!x.requires_grad() && !ids.requires_grad()),
                "permute is inference-only");
    const int64_t T = x.size(0), K = x.size(1), k = ids.size(1), n = T * k;
    TORCH_CHECK(k >= 1 && n <= INT_MAX && T * K <= INT_MAX, "permute index range exceeded");

    const c10::cuda::CUDAGuard guard(x.device());
    auto opts_i = x.options().dtype(at::kInt);
    auto packed = at::empty({n, K}, x.options());
    auto offsets = at::empty({experts + 1}, opts_i);
    auto gather_idx = at::empty({n}, opts_i);
    auto counts = at::zeros({experts}, opts_i);
    auto cursor = at::empty({experts}, opts_i);
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const int e = static_cast<int>(experts);
    if (n > 0) {
        const int hblocks = static_cast<int>(std::min<int64_t>((n + DISPATCH_THREADS - 1) / DISPATCH_THREADS, 65535));
        permute_hist_kernel<<<hblocks, DISPATCH_THREADS, 0, stream>>>(
            ids.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), static_cast<int>(n), e);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    permute_prefix_kernel<<<1, DISPATCH_THREADS, 0, stream>>>(
        counts.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), cursor.data_ptr<int32_t>(), e);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (n > 0) {
        permute_scatter_kernel<at::BFloat16><<<static_cast<int>(n), DISPATCH_THREADS, 0, stream>>>(
            x.data_ptr<at::BFloat16>(), ids.data_ptr<int32_t>(), packed.data_ptr<at::BFloat16>(),
            gather_idx.data_ptr<int32_t>(), cursor.data_ptr<int32_t>(), static_cast<int>(K), static_cast<int>(k));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {packed, offsets, gather_idx};
}

at::Tensor combine(const at::Tensor& projected, const at::Tensor& weights,
                   const at::Tensor& gather_idx, int64_t top_k, const at::Tensor& shared) {
    TORCH_CHECK(projected.is_cuda() && projected.is_contiguous() && projected.dim() == 2
                && projected.scalar_type() == at::kBFloat16, "combine expects projected=[T*k,K] BF16 CUDA");
    TORCH_CHECK(weights.is_cuda() && weights.is_contiguous() && weights.dim() == 2
                && weights.scalar_type() == at::kFloat, "combine expects weights=[T,top_k] FP32 CUDA");
    TORCH_CHECK(gather_idx.is_cuda() && gather_idx.is_contiguous() && gather_idx.dim() == 1
                && gather_idx.scalar_type() == at::kInt, "combine expects gather_idx=[T*k] int32 CUDA");
    TORCH_CHECK(top_k >= 1 && weights.size(1) == top_k, "combine top_k mismatch");
    const int64_t T = weights.size(0), K = projected.size(1);
    TORCH_CHECK(projected.size(0) == T * top_k && gather_idx.numel() == T * top_k, "combine shape mismatch");
    TORCH_CHECK(T * K <= INT_MAX && T * top_k <= INT_MAX, "combine index range exceeded");
    const bool has_shared = shared.defined();
    if (has_shared) {
        TORCH_CHECK(shared.is_cuda() && shared.is_contiguous() && shared.scalar_type() == at::kBFloat16
                    && shared.sizes() == at::IntArrayRef({T, K}), "combine shared must be [T,K] BF16");
    }
    TORCH_CHECK(!c10::GradMode::is_enabled() || !projected.requires_grad(), "combine is inference-only");

    const c10::cuda::CUDAGuard guard(projected.device());
    auto output = at::empty({T, K}, projected.options());
    if (T == 0) return output;
    auto stream = c10::cuda::getCurrentCUDAStream(projected.get_device()).stream();
    combine_kernel<at::BFloat16><<<static_cast<int>(T), DISPATCH_THREADS, 0, stream>>>(
        projected.data_ptr<at::BFloat16>(), weights.data_ptr<float>(), gather_idx.data_ptr<int32_t>(),
        has_shared ? shared.data_ptr<at::BFloat16>() : nullptr, output.data_ptr<at::BFloat16>(),
        static_cast<int>(K), static_cast<int>(top_k));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(dandan_ops, m) {
    m.def("moe_permute(Tensor x, Tensor ids, int experts) -> Tensor[]");
    m.def("moe_combine(Tensor projected, Tensor weights, Tensor gather_idx, int top_k, Tensor shared) -> Tensor");
}
TORCH_LIBRARY_IMPL(dandan_ops, CUDA, m) {
    m.impl("moe_permute", &permute);
    m.impl("moe_combine", &combine);
}