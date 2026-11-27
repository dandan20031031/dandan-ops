// GDN decode launchers. Validate, guard, stream, launch; no __global__ here.
// conv_state and recurrent state are updated in place (documented in Python).
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <dandan_ops/gdn/kernel/gdn_decode.cuh>
#include <dandan_ops/gdn/kernel/gdn_prefill.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <climits>

namespace {
using dandan_gdn::gdn_conv_update_kernel;
using dandan_gdn::gdn_recurrent_kernel;
using dandan_gdn::gdn_causal_conv_kernel;

at::Tensor gdn_conv_update(const at::Tensor& qkv, const at::Tensor& state, const at::Tensor& weight) {
    TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous() && qkv.dim() == 2
                && qkv.scalar_type() == at::kBFloat16, "qkv must be [B,C] BF16 CUDA");
    TORCH_CHECK(state.is_cuda() && state.is_contiguous() && state.dim() == 3
                && state.scalar_type() == at::kBFloat16, "conv_state must be [B,C,K-1] BF16 CUDA");
    TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.dim() == 2
                && weight.scalar_type() == at::kBFloat16, "weight must be [C,K] BF16 CUDA");
    const int64_t B = qkv.size(0), C = qkv.size(1), K = weight.size(1);
    TORCH_CHECK(weight.size(0) == C && state.size(0) == B && state.size(1) == C
                && state.size(2) == K - 1 && K >= 2, "conv shape mismatch");
    TORCH_CHECK(B * C <= INT_MAX, "conv index range exceeded");
    const c10::cuda::CUDAGuard guard(qkv.device());
    auto out = at::empty_like(qkv);
    if (B * C == 0) return out;
    auto stream = c10::cuda::getCurrentCUDAStream(qkv.get_device()).stream();
    const int64_t total = B * C;
    const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 65535));
    gdn_conv_update_kernel<at::BFloat16><<<blocks, 256, 0, stream>>>(
        qkv.data_ptr<at::BFloat16>(), state.data_ptr<at::BFloat16>(), weight.data_ptr<at::BFloat16>(),
        out.data_ptr<at::BFloat16>(), total, static_cast<int>(C), static_cast<int>(K));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor gdn_recurrent(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                         const at::Tensor& b, const at::Tensor& a, const at::Tensor& A_log,
                         const at::Tensor& dt_bias, const at::Tensor& state) {
    TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.dim() == 3 && q.scalar_type() == at::kBFloat16,
                "q must be [B,Hk,D] BF16 CUDA");
    TORCH_CHECK(k.is_cuda() && k.is_contiguous() && k.sizes() == q.sizes() && k.scalar_type() == at::kBFloat16,
                "k must match q [B,Hk,D] BF16");
    TORCH_CHECK(v.is_cuda() && v.is_contiguous() && v.dim() == 3 && v.scalar_type() == at::kBFloat16,
                "v must be [B,Hv,D] BF16 CUDA");
    TORCH_CHECK(state.is_cuda() && state.is_contiguous() && state.dim() == 4
                && state.scalar_type() == at::kFloat, "state must be [B,Hv,D,D] FP32 CUDA");
    TORCH_CHECK(A_log.is_cuda() && A_log.scalar_type() == at::kFloat && A_log.dim() == 1,
                "A_log must be [Hv] FP32");
    TORCH_CHECK(dt_bias.is_cuda() && dt_bias.scalar_type() == at::kFloat && dt_bias.dim() == 1,
                "dt_bias must be [Hv] FP32");
    const int64_t B = q.size(0), Hk = q.size(1), D = q.size(2), Hv = v.size(1);
    TORCH_CHECK(v.size(0) == B && v.size(2) == D, "v shape mismatch");
    TORCH_CHECK(Hv % Hk == 0, "num_v_heads must be a multiple of num_k_heads");
    TORCH_CHECK(state.sizes() == at::IntArrayRef({B, Hv, D, D}), "state shape mismatch");
    TORCH_CHECK(b.is_cuda() && b.is_contiguous() && b.scalar_type() == at::kBFloat16
                && b.sizes() == at::IntArrayRef({B, Hv}), "b must be [B,Hv] BF16");
    TORCH_CHECK(a.is_cuda() && a.is_contiguous() && a.scalar_type() == at::kBFloat16
                && a.sizes() == at::IntArrayRef({B, Hv}), "a must be [B,Hv] BF16");
    TORCH_CHECK(A_log.numel() == Hv && dt_bias.numel() == Hv, "A_log/dt_bias size mismatch");
    TORCH_CHECK(D == 128 || D == 64, "GDN recurrent head_dim must be 64 or 128 (smem-resident state)");
    TORCH_CHECK(D <= 256 && B * Hv <= INT_MAX, "GDN index range exceeded");

    const c10::cuda::CUDAGuard guard(q.device());
    auto out = at::empty_like(v);
    if (B * Hv == 0) return out;
    auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    const int warps = static_cast<int>(D) / 32;
    const int smem = static_cast<int>((D * D + 3 * D + 2 * warps) * sizeof(float));
    auto kernel = gdn_recurrent_kernel<at::BFloat16>;
    static int configured_smem = 0;
    if (smem > configured_smem) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        configured_smem = smem;
    }
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));
    kernel<<<static_cast<int>(B * Hv), static_cast<int>(D), smem, stream>>>(
        q.data_ptr<at::BFloat16>(), k.data_ptr<at::BFloat16>(), v.data_ptr<at::BFloat16>(),
        b.data_ptr<at::BFloat16>(), a.data_ptr<at::BFloat16>(), A_log.data_ptr<float>(),
        dt_bias.data_ptr<float>(), state.data_ptr<float>(), out.data_ptr<at::BFloat16>(),
        static_cast<int>(Hv), static_cast<int>(Hk), static_cast<int>(D), q_scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor gdn_causal_conv(const at::Tensor& qkv, const at::Tensor& weight, const at::Tensor& cu_seqlens) {
    TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous() && qkv.dim() == 2
                && qkv.scalar_type() == at::kBFloat16, "qkv must be [total_T,C] BF16 CUDA");
    TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.dim() == 2
                && weight.scalar_type() == at::kBFloat16, "weight must be [C,K] BF16 CUDA");
    TORCH_CHECK(cu_seqlens.is_cuda() && cu_seqlens.is_contiguous() && cu_seqlens.dim() == 1
                && cu_seqlens.scalar_type() == at::kInt, "cu_seqlens must be [B+1] int32 CUDA");
    const int64_t T = qkv.size(0), C = qkv.size(1), K = weight.size(1);
    const int64_t B = cu_seqlens.numel() - 1;
    TORCH_CHECK(weight.size(0) == C && K >= 1 && B >= 1, "causal conv shape mismatch");
    TORCH_CHECK(T * C <= INT_MAX, "causal conv index range exceeded");
    const c10::cuda::CUDAGuard guard(qkv.device());
    auto out = at::empty_like(qkv);
    if (T * C == 0) return out;
    auto stream = c10::cuda::getCurrentCUDAStream(qkv.get_device()).stream();
    const int64_t total = T * C;
    const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 65535));
    gdn_causal_conv_kernel<at::BFloat16><<<blocks, 256, 0, stream>>>(
        qkv.data_ptr<at::BFloat16>(), weight.data_ptr<at::BFloat16>(), cu_seqlens.data_ptr<int32_t>(),
        out.data_ptr<at::BFloat16>(), total, static_cast<int>(C), static_cast<int>(K), static_cast<int>(B));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(dandan_ops, m) {
    m.def("gdn_conv_update(Tensor qkv, Tensor state, Tensor weight) -> Tensor");
    m.def("gdn_recurrent(Tensor q, Tensor k, Tensor v, Tensor b, Tensor a, Tensor A_log, Tensor dt_bias, Tensor state) -> Tensor");
    m.def("gdn_causal_conv(Tensor qkv, Tensor weight, Tensor cu_seqlens) -> Tensor");
}
TORCH_LIBRARY_IMPL(dandan_ops, CUDA, m) {
    m.impl("gdn_conv_update", &gdn_conv_update);
    m.impl("gdn_recurrent", &gdn_recurrent);
    m.impl("gdn_causal_conv", &gdn_causal_conv);
}