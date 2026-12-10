// Qwen3.6 (qwen3_5_moe) fused normalization and gating launchers.
// Rounding contracts live in the kernel header; this TU only validates tensors,
// guards the device, takes the current stream and launches. No __global__ here.
#include <ATen/ATen.h>
#include <torch/library.h>
#include "elementwise_checks.h"
#include <dandan_ops/elementwise/kernel/fused_qwen36.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <cstdint>

namespace {
using dandan_qwen36::THREADS;
using dandan_qwen36::Vec8;
using dandan_qwen36::Vec4;
using dandan_qwen36::norm_zc_vec;
using dandan_qwen36::norm_gated_vec;
using dandan_qwen36::norm_gated_vec_large;
using dandan_qwen36::norm_zc_scalar;
using dandan_qwen36::norm_gated_scalar;
using dandan_qwen36::sigmoid_mul_vec;
using dandan_qwen36::sigmoid_mul_scalar;

inline uintptr_t addr(const at::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()); }

template <typename scalar_t, bool RESIDUAL>
void launch_norm_zc(const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight,
                    at::Tensor& output, at::Tensor& summed, float eps, cudaStream_t stream) {
    const int M = static_cast<int>(x.numel() / x.size(-1));
    const int D = static_cast<int>(x.size(-1));
    const scalar_t* xp = x.data_ptr<scalar_t>();
    const scalar_t* wp = weight.data_ptr<scalar_t>();
    scalar_t* op = output.data_ptr<scalar_t>();
    const scalar_t* rp = RESIDUAL ? residual.data_ptr<scalar_t>() : nullptr;
    scalar_t* sp = RESIDUAL ? summed.data_ptr<scalar_t>() : nullptr;
    const bool aligned = addr(x) % 16 == 0 && addr(weight) % 16 == 0 && addr(output) % 16 == 0
        && (!RESIDUAL || (addr(residual) % 16 == 0 && addr(summed) % 16 == 0));
    if (D % 8 == 0 && aligned && D <= 256) {
        norm_zc_vec<scalar_t, RESIDUAL, 32, 1><<<(M + 7) / 8, THREADS, 0, stream>>>(
            xp, rp, wp, op, sp, M, D, eps);
    } else if (D % 8 == 0 && aligned && D <= 2048) {
        norm_zc_vec<scalar_t, RESIDUAL, 256, 1><<<M, THREADS, 0, stream>>>(
            xp, rp, wp, op, sp, M, D, eps);
    } else if (D % 8 == 0 && aligned && D <= 4096) {
        norm_zc_vec<scalar_t, RESIDUAL, 256, 2><<<M, THREADS, 0, stream>>>(
            xp, rp, wp, op, sp, M, D, eps);
    } else {
        norm_zc_scalar<scalar_t, RESIDUAL><<<M, THREADS, 0, stream>>>(
            xp, rp, wp, op, sp, x.size(-1), eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void launch_norm_gated(const at::Tensor& x, const at::Tensor& gate, const at::Tensor& weight,
                       at::Tensor& output, float eps, cudaStream_t stream) {
    const int M = static_cast<int>(x.numel() / x.size(-1));
    const int D = static_cast<int>(x.size(-1));
    const scalar_t* xp = x.data_ptr<scalar_t>();
    const scalar_t* gp = gate.data_ptr<scalar_t>();
    const scalar_t* wp = weight.data_ptr<scalar_t>();
    scalar_t* op = output.data_ptr<scalar_t>();
    const bool aligned = addr(x) % 16 == 0 && addr(gate) % 16 == 0
        && addr(weight) % 16 == 0 && addr(output) % 16 == 0;
    if (D % 8 == 0 && aligned && D <= 256) {
        norm_gated_vec<scalar_t, 32, 1><<<(M + 7) / 8, THREADS, 0, stream>>>(xp, gp, wp, op, M, D, eps);
    } else if (D % 8 == 0 && aligned && D <= 2048) {
        norm_gated_vec<scalar_t, 256, 1><<<M, THREADS, 0, stream>>>(xp, gp, wp, op, M, D, eps);
    } else if (D % 8 == 0 && aligned && D <= 4096) {
        norm_gated_vec<scalar_t, 256, 2><<<M, THREADS, 0, stream>>>(xp, gp, wp, op, M, D, eps);
    } else if (D % 8 == 0 && aligned) {
        norm_gated_vec_large<scalar_t><<<M, THREADS, 0, stream>>>(xp, gp, wp, op, M, D, eps);
    } else {
        norm_gated_scalar<scalar_t><<<M, THREADS, 0, stream>>>(xp, gp, wp, op, x.size(-1), eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void launch_sigmoid_mul(const at::Tensor& x, const at::Tensor& gate, at::Tensor& output,
                        cudaStream_t stream) {
    const int64_t n = x.numel();
    const bool vec8 = n % 8 == 0 && addr(x) % 16 == 0 && addr(gate) % 16 == 0 && addr(output) % 16 == 0;
    const bool vec4 = n % 4 == 0 && addr(x) % 8 == 0 && addr(gate) % 8 == 0;
    if (vec8) {
        const int64_t work = n / 8;
        const int blocks = static_cast<int>(std::min<int64_t>((work + THREADS - 1) / THREADS, 65535));
        sigmoid_mul_vec<scalar_t, Vec8<scalar_t>><<<blocks, THREADS, 0, stream>>>(
            reinterpret_cast<const Vec8<scalar_t>*>(x.data_ptr<scalar_t>()),
            reinterpret_cast<const Vec8<scalar_t>*>(gate.data_ptr<scalar_t>()),
            reinterpret_cast<Vec8<scalar_t>*>(output.data_ptr<scalar_t>()), work);
    } else if (vec4) {
        const int64_t work = n / 4;
        const int blocks = static_cast<int>(std::min<int64_t>((work + THREADS - 1) / THREADS, 65535));
        sigmoid_mul_vec<scalar_t, Vec4<scalar_t>><<<blocks, THREADS, 0, stream>>>(
            reinterpret_cast<const Vec4<scalar_t>*>(x.data_ptr<scalar_t>()),
            reinterpret_cast<const Vec4<scalar_t>*>(gate.data_ptr<scalar_t>()),
            reinterpret_cast<Vec4<scalar_t>*>(output.data_ptr<scalar_t>()), work);
    } else {
        const int blocks = static_cast<int>(std::min<int64_t>((n + THREADS - 1) / THREADS, 65535));
        sigmoid_mul_scalar<scalar_t><<<blocks, THREADS, 0, stream>>>(
            x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), n);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

at::Tensor rms_norm_zero_centered_cuda(const at::Tensor& x, const at::Tensor& weight, double eps) {
    check_norm(x, weight, eps);
    check_lowp(x);
    const c10::cuda::CUDAGuard guard(x.device());
    auto output = at::empty_like(x);
    if (x.numel() == 0) return output;
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    at::Tensor unused;
    if (x.scalar_type() == at::kHalf)
        launch_norm_zc<at::Half, false>(x, unused, weight, output, unused, static_cast<float>(eps), stream);
    else
        launch_norm_zc<at::BFloat16, false>(x, unused, weight, output, unused, static_cast<float>(eps), stream);
    return output;
}

std::vector<at::Tensor> residual_rms_norm_zero_centered_cuda(const at::Tensor& x, const at::Tensor& residual,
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
        launch_norm_zc<at::Half, true>(x, residual, weight, output, summed, static_cast<float>(eps), stream);
    else
        launch_norm_zc<at::BFloat16, true>(x, residual, weight, output, summed, static_cast<float>(eps), stream);
    return {output, summed};
}

at::Tensor rms_norm_gated_cuda(const at::Tensor& x, const at::Tensor& gate, const at::Tensor& weight, double eps) {
    check_norm(x, weight, eps);
    check_elementwise(x, {gate});
    check_lowp(x);
    TORCH_CHECK(x.sizes() == gate.sizes(), "gate shape mismatch");
    const c10::cuda::CUDAGuard guard(x.device());
    auto output = at::empty_like(x);
    if (x.numel() == 0) return output;
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    if (x.scalar_type() == at::kHalf)
        launch_norm_gated<at::Half>(x, gate, weight, output, static_cast<float>(eps), stream);
    else
        launch_norm_gated<at::BFloat16>(x, gate, weight, output, static_cast<float>(eps), stream);
    return output;
}

at::Tensor sigmoid_mul_cuda(const at::Tensor& x, const at::Tensor& gate) {
    check_elementwise(x, {gate});
    check_lowp(x);
    TORCH_CHECK(x.sizes() == gate.sizes(), "x/gate shape mismatch");
    const c10::cuda::CUDAGuard guard(x.device());
    auto output = at::empty_like(x);
    if (x.numel() == 0) return output;
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    if (x.scalar_type() == at::kHalf) launch_sigmoid_mul<at::Half>(x, gate, output, stream);
    else launch_sigmoid_mul<at::BFloat16>(x, gate, output, stream);
    return output;
}

TORCH_LIBRARY_FRAGMENT(dandan_ops, m) {
    m.def("rms_norm_zero_centered(Tensor x, Tensor weight, float eps) -> Tensor");
    m.def("residual_rms_norm_zero_centered(Tensor x, Tensor residual, Tensor weight, float eps) -> Tensor[]");
    m.def("rms_norm_gated(Tensor x, Tensor gate, Tensor weight, float eps) -> Tensor");
    m.def("sigmoid_mul(Tensor x, Tensor gate) -> Tensor");
}
TORCH_LIBRARY_IMPL(dandan_ops, CUDA, m) {
    m.impl("rms_norm_zero_centered", &rms_norm_zero_centered_cuda);
    m.impl("residual_rms_norm_zero_centered", &residual_rms_norm_zero_centered_cuda);
    m.impl("rms_norm_gated", &rms_norm_gated_cuda);
    m.impl("sigmoid_mul", &sigmoid_mul_cuda);
}