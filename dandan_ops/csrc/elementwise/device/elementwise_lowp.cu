// Adapted from myvllm mini_engine/kernels/csrc/elementwise.cu.
// Source SHA256: 4938fc3c30b73cf79bca27d33a595e94685f16381de01d39b8ff2e9ebe3220c8
// Preserve Qwen3 FP16/BF16 rounding; no dependency on the engine checkout.
#include <ATen/ATen.h>
#include <torch/library.h>
#include "elementwise_checks.h"
#include <dandan_ops/elementwise/kernel/fused_lowp.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <cstdint>

namespace {
using dandan_elementwise::THREADS;
using dandan_elementwise::Vec4;
using dandan_elementwise::norm_kernel;
using dandan_elementwise::norm_vec8_kernel;
using dandan_elementwise::norm_vec8_large_kernel;
using dandan_elementwise::pointwise_kernel;
using dandan_elementwise::pointwise_vec4_kernel;

inline void check_launch_capture_safe(cudaStream_t) { C10_CUDA_KERNEL_LAUNCH_CHECK(); }

inline uintptr_t addr(const at::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()); }

template <typename scalar_t, bool RESIDUAL>
void launch_norm(const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight,
                  at::Tensor& output, at::Tensor& summed, float eps, cudaStream_t stream) {
    const int rows = static_cast<int>(x.numel() / x.size(-1));
    const int64_t hidden = x.size(-1);
    const scalar_t* xp = x.data_ptr<scalar_t>();
    const scalar_t* rp = RESIDUAL ? residual.data_ptr<scalar_t>() : nullptr;
    const scalar_t* wp = weight.data_ptr<scalar_t>();
    scalar_t* op = output.data_ptr<scalar_t>();
    scalar_t* sp = RESIDUAL ? summed.data_ptr<scalar_t>() : nullptr;
    const bool aligned16 = (hidden % 8 == 0)
        && (addr(x) % 16 == 0) && (addr(weight) % 16 == 0) && (addr(output) % 16 == 0)
        && (!RESIDUAL || (addr(residual) % 16 == 0 && addr(summed) % 16 == 0));
    if (aligned16 && hidden <= 2048) {
        norm_vec8_kernel<scalar_t, RESIDUAL, 1><<<rows, THREADS, 0, stream>>>(
            xp, rp, wp, op, sp, hidden, eps);
    } else if (aligned16 && hidden <= 4096) {
        norm_vec8_kernel<scalar_t, RESIDUAL, 2><<<rows, THREADS, 0, stream>>>(
            xp, rp, wp, op, sp, hidden, eps);
    } else if (aligned16) {
        norm_vec8_large_kernel<scalar_t, RESIDUAL><<<rows, THREADS, 0, stream>>>(
            xp, rp, wp, op, sp, hidden, eps);
    } else {
        norm_kernel<scalar_t, RESIDUAL><<<rows, THREADS, 0, stream>>>(
            xp, rp, wp, op, sp, hidden, eps);
    }
    check_launch_capture_safe(stream);
}

template <typename scalar_t, bool SILU>
void launch_pointwise(const at::Tensor& x, const at::Tensor& other, at::Tensor& output, cudaStream_t stream) {
    const bool vectorized = x.numel() % 4 == 0
        && reinterpret_cast<uintptr_t>(x.data_ptr()) % 8 == 0
        && reinterpret_cast<uintptr_t>(other.data_ptr()) % 8 == 0;
    const int64_t work = vectorized ? x.numel() / 4 : x.numel();
    const int blocks = static_cast<int>(std::min<int64_t>((work + THREADS - 1) / THREADS, 65535));
    if (vectorized) {
        pointwise_vec4_kernel<scalar_t, SILU><<<blocks, THREADS, 0, stream>>>(
            reinterpret_cast<const Vec4<scalar_t>*>(x.data_ptr<scalar_t>()),
            reinterpret_cast<const Vec4<scalar_t>*>(other.data_ptr<scalar_t>()),
            reinterpret_cast<Vec4<scalar_t>*>(output.data_ptr<scalar_t>()), work);
    } else {
        pointwise_kernel<scalar_t, SILU><<<blocks, THREADS, 0, stream>>>(
            x.data_ptr<scalar_t>(), other.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), x.numel());
    }
    check_launch_capture_safe(stream);
}
} // namespace

at::Tensor rms_norm_cuda(const at::Tensor& x, const at::Tensor& weight, double eps) {
    check_norm(x, weight, eps);
    check_lowp(x);
    const c10::cuda::CUDAGuard guard(x.device());
    auto output = at::empty_like(x);
    if (x.numel() == 0) return output;
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    at::Tensor unused;
    if (x.scalar_type() == at::kHalf)
        launch_norm<at::Half, false>(x, unused, weight, output, unused, static_cast<float>(eps), stream);
    else launch_norm<at::BFloat16, false>(x, unused, weight, output, unused, static_cast<float>(eps), stream);
    return output;
}

std::vector<at::Tensor> residual_rms_norm_cuda(const at::Tensor& x, const at::Tensor& residual,
                                              const at::Tensor& weight, double eps) {
    check_norm(x, weight, eps);
    check_elementwise(x, {residual});
    check_lowp(x);
    TORCH_CHECK(x.sizes() == residual.sizes(), "residual shape mismatch");
    const c10::cuda::CUDAGuard guard(x.device());
    auto output = at::empty_like(x);
    auto summed = at::empty_like(x);
    if (x.numel() == 0) return {output, summed};
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    if (x.scalar_type() == at::kHalf)
        launch_norm<at::Half, true>(x, residual, weight, output, summed, static_cast<float>(eps), stream);
    else launch_norm<at::BFloat16, true>(x, residual, weight, output, summed, static_cast<float>(eps), stream);
    return {output, summed};
}

at::Tensor silu_and_mul_cuda(const at::Tensor& gate, const at::Tensor& up) {
    check_elementwise(gate, {up});
    check_lowp(gate);
    TORCH_CHECK(gate.sizes() == up.sizes(), "gate/up shape mismatch");
    const c10::cuda::CUDAGuard guard(gate.device());
    auto output = at::empty_like(gate);
    if (gate.numel() == 0) return output;
    auto stream = c10::cuda::getCurrentCUDAStream(gate.get_device()).stream();
    if (gate.scalar_type() == at::kHalf) launch_pointwise<at::Half, true>(gate, up, output, stream);
    else launch_pointwise<at::BFloat16, true>(gate, up, output, stream);
    return output;
}


TORCH_LIBRARY_FRAGMENT(dandan_ops, m) {
    m.def("rms_norm_lowp(Tensor x, Tensor weight, float eps) -> Tensor");
    m.def("residual_rms_norm(Tensor x, Tensor residual, Tensor weight, float eps) -> Tensor[]");
    m.def("silu_and_mul(Tensor gate, Tensor up) -> Tensor");
}
TORCH_LIBRARY_IMPL(dandan_ops, CUDA, m) {
    m.impl("rms_norm_lowp", &rms_norm_cuda);
    m.impl("residual_rms_norm", &residual_rms_norm_cuda);
    m.impl("silu_and_mul", &silu_and_mul_cuda);
}
