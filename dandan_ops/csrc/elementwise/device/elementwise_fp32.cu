#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include "elementwise_checks.h"
#include <dandan_ops/elementwise/kernel/softmax_v5_twopass.cuh>
#include <dandan_ops/elementwise/kernel/rmsnorm_v3_float4.cuh>
#include <dandan_ops/elementwise/kernel/layernorm_v2_warpshuffle.cuh>
#include <dandan_ops/elementwise/kernel/batchnorm_v2_rowblock.cuh>

namespace {

at::Tensor softmax(const at::Tensor& x) {
    check_elementwise(x);
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat,
                "softmax CUDA backend expects CUDA FP32");
    TORCH_CHECK(x.dim() == 2 && x.size(1) <= INT_MAX, "softmax expects [M,N]");
    auto y = at::empty_like(x);
    if (x.numel() == 0) return y;
    c10::cuda::CUDAGuard guard(x.device());
    dim3 grid(static_cast<unsigned>(x.size(0)));
    softmax_v5_twopass<<<grid, 256, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), static_cast<int>(x.size(0)),
        static_cast<int>(x.size(1)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

at::Tensor rms_norm(const at::Tensor& x, const at::Tensor& weight, double eps) {
    check_norm(x, weight, eps);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
                "FP32 RMSNorm requires 16-byte alignment");
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "rms_norm expects CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat,
                "rms_norm expects FP32 tensors");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 1 && x.size(1) == weight.size(0) &&
                    x.size(1) % 4 == 0, "invalid RMSNorm shape");
    auto y = at::empty_like(x);
    c10::cuda::CUDAGuard guard(x.device());
    if (x.numel() == 0) return y;
    rmsnorm_v3_float4<<<static_cast<unsigned>(x.size(0)), 256, 0,
                        c10::cuda::getCurrentCUDAStream().stream()>>>(
        x.data_ptr<float>(), weight.data_ptr<float>(), y.data_ptr<float>(),
        static_cast<int>(x.size(0)), static_cast<int>(x.size(1)), static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

at::Tensor layer_norm(const at::Tensor& x, const at::Tensor& weight,
                      const at::Tensor& bias, double eps) {
    check_norm(x, weight, eps);
    check_elementwise(x, {bias});
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "layer_norm expects CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat &&
                    bias.scalar_type() == at::kFloat, "layer_norm expects FP32 tensors");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 1 && bias.dim() == 1 &&
                    x.size(1) == weight.size(0) && weight.sizes() == bias.sizes(),
                "invalid LayerNorm shape");
    auto y = at::empty_like(x);
    c10::cuda::CUDAGuard guard(x.device());
    if (x.numel() == 0) return y;
    layernorm_v2_warpshuffle<<<static_cast<unsigned>(x.size(0)), 256, 0,
                               c10::cuda::getCurrentCUDAStream().stream()>>>(
        x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), y.data_ptr<float>(),
        static_cast<int>(x.size(0)), static_cast<int>(x.size(1)), static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

at::Tensor batch_norm_infer(const at::Tensor& x, const at::Tensor& a,
                            const at::Tensor& b) {
    check_norm(x, a, 0.0);
    check_elementwise(x, {b});
    TORCH_CHECK(x.is_cuda() && a.is_cuda() && b.is_cuda(),
                "batch_norm_infer expects CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat && a.scalar_type() == at::kFloat &&
                    b.scalar_type() == at::kFloat, "batch_norm_infer expects FP32 tensors");
    TORCH_CHECK(x.dim() == 2 && a.dim() == 1 && b.dim() == 1 &&
                    x.size(1) == a.size(0) && a.sizes() == b.sizes(), "invalid BatchNorm shape");
    auto y = at::empty_like(x);
    c10::cuda::CUDAGuard guard(x.device());
    if (x.numel() == 0) return y;
    batchnorm_v2_rowblock<<<static_cast<unsigned>(x.size(0)), 256, 0,
                            c10::cuda::getCurrentCUDAStream().stream()>>>(
        x.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(), y.data_ptr<float>(),
        static_cast<int>(x.size(0)), static_cast<int>(x.size(1)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

} // namespace

TORCH_LIBRARY_FRAGMENT(dandan_ops, m) {
    m.def("softmax(Tensor x) -> Tensor");
    m.def("rms_norm(Tensor x, Tensor weight, float eps) -> Tensor");
    m.def("layer_norm(Tensor x, Tensor weight, Tensor bias, float eps) -> Tensor");
    m.def("batch_norm_infer(Tensor x, Tensor a, Tensor b) -> Tensor");
}
TORCH_LIBRARY_IMPL(dandan_ops, CUDA, m) {
    m.impl("softmax", &softmax);
    m.impl("rms_norm", &rms_norm);
    m.impl("layer_norm", &layer_norm);
    m.impl("batch_norm_infer", &batch_norm_infer);
}
