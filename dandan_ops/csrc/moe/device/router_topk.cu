// MoE router top-k launcher. Validates tensors, guards device, takes the current
// stream and launches; the algorithm lives in the kernel header.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <dandan_ops/moe/kernel/router_topk.cuh>
#include <cuda_runtime.h>
#include <vector>
#include <climits>

namespace {
using dandan_moe::ROUTER_WARPS;
using dandan_moe::ROUTER_MAX_PER_LANE;
using dandan_moe::ROUTER_MAX_K;
using dandan_moe::router_topk_kernel;

std::vector<at::Tensor> router_topk(const at::Tensor& logits, int64_t top_k) {
    TORCH_CHECK(logits.is_cuda() && logits.is_contiguous(), "router expects contiguous CUDA logits");
    TORCH_CHECK(logits.dim() == 2 && logits.size(1) > 0, "router expects logits=[T,E]");
    TORCH_CHECK(logits.scalar_type() == at::kHalf || logits.scalar_type() == at::kBFloat16
                || logits.scalar_type() == at::kFloat, "router expects FP16/BF16/FP32");
    TORCH_CHECK(!c10::GradMode::is_enabled() || !logits.requires_grad(),
                "router is inference-only");
    const int64_t tokens = logits.size(0), experts = logits.size(1);
    TORCH_CHECK(top_k >= 1 && top_k <= experts && top_k <= ROUTER_MAX_K, "invalid top_k");
    TORCH_CHECK(experts <= 32 * ROUTER_MAX_PER_LANE, "CUDA router supports E <= 256");
    TORCH_CHECK(tokens * experts <= INT_MAX && tokens * top_k <= INT_MAX, "router index range exceeded");

    const c10::cuda::CUDAGuard guard(logits.device());
    auto ids = at::empty({tokens, top_k}, logits.options().dtype(at::kInt));
    auto weights = at::empty({tokens, top_k}, logits.options().dtype(at::kFloat));
    if (tokens == 0) return {ids, weights};
    auto stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
    const int blocks = static_cast<int>((tokens + ROUTER_WARPS - 1) / ROUTER_WARPS);
    const int k = static_cast<int>(top_k), e = static_cast<int>(experts), t = static_cast<int>(tokens);
    if (logits.scalar_type() == at::kHalf)
        router_topk_kernel<at::Half><<<blocks, ROUTER_WARPS * 32, 0, stream>>>(
            logits.data_ptr<at::Half>(), ids.data_ptr<int32_t>(), weights.data_ptr<float>(), t, e, k);
    else if (logits.scalar_type() == at::kBFloat16)
        router_topk_kernel<at::BFloat16><<<blocks, ROUTER_WARPS * 32, 0, stream>>>(
            logits.data_ptr<at::BFloat16>(), ids.data_ptr<int32_t>(), weights.data_ptr<float>(), t, e, k);
    else
        router_topk_kernel<float><<<blocks, ROUTER_WARPS * 32, 0, stream>>>(
            logits.data_ptr<float>(), ids.data_ptr<int32_t>(), weights.data_ptr<float>(), t, e, k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ids, weights};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(dandan_ops, m) {
    m.def("moe_router_topk(Tensor logits, int top_k) -> Tensor[]");
}
TORCH_LIBRARY_IMPL(dandan_ops, CUDA, m) {
    m.impl("moe_router_topk", &router_topk);
}