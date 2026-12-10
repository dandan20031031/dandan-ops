// Adapted from myvllm mini_engine/kernels/csrc/elementwise.cu.
// Source SHA256: 4938fc3c30b73cf79bca27d33a595e94685f16381de01d39b8ff2e9ebe3220c8
// Preserve Qwen3 FP16/BF16 rounding; no dependency on the engine checkout.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace dandan_elementwise {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

template <typename scalar_t>
struct alignas(16) Vec8 {
    scalar_t value[8];
};

template <typename scalar_t>
struct alignas(8) Vec4 {
    scalar_t value[4];
};

__device__ __forceinline__ float block_sum(float value, float* scratch) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    value = threadIdx.x < WARPS ? scratch[lane] : 0.f;
    if (warp == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            value += __shfl_xor_sync(0xffffffffu, value, offset);
        if (lane == 0) scratch[0] = value;
    }
    __syncthreads();
    return scratch[0];
}

// Single-pass 16B-vectorized RMSNorm / Residual-RMSNorm for D <= THREADS * 8 * ITEMS.
// Holds rounded values in registers to eliminate the second global read pass.
template <typename scalar_t, bool RESIDUAL, int ITEMS>
__global__ void norm_vec8_kernel(const scalar_t* __restrict__ x,
                                 const scalar_t* __restrict__ residual,
                                 const scalar_t* __restrict__ weight,
                                 scalar_t* __restrict__ output,
                                 scalar_t* __restrict__ summed,
                                 int64_t hidden, float eps) {
    const int64_t base = static_cast<int64_t>(blockIdx.x) * hidden;
    const int nv = static_cast<int>(hidden >> 3);
    const Vec8<scalar_t>* __restrict__ xv = reinterpret_cast<const Vec8<scalar_t>*>(x + base);
    const Vec8<scalar_t>* __restrict__ rv = RESIDUAL ? reinterpret_cast<const Vec8<scalar_t>*>(residual + base) : nullptr;
    const Vec8<scalar_t>* __restrict__ wv = reinterpret_cast<const Vec8<scalar_t>*>(weight);
    Vec8<scalar_t>* __restrict__ ov = reinterpret_cast<Vec8<scalar_t>*>(output + base);
    Vec8<scalar_t>* __restrict__ sv = RESIDUAL ? reinterpret_cast<Vec8<scalar_t>*>(summed + base) : nullptr;

    __shared__ float scratch[WARPS];
    Vec8<scalar_t> cached[ITEMS];
    float sum = 0.f;
    #pragma unroll
    for (int it = 0; it < ITEMS; ++it) {
        const int idx = int(threadIdx.x) + it * THREADS;
        if (idx < nv) {
            Vec8<scalar_t> a = xv[idx];
            if constexpr (RESIDUAL) {
                const Vec8<scalar_t> r = rv[idx];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const scalar_t rounded = static_cast<scalar_t>(
                        static_cast<float>(a.value[j]) + static_cast<float>(r.value[j]));
                    a.value[j] = rounded;
                    const float fv = static_cast<float>(rounded);
                    sum += fv * fv;
                }
                sv[idx] = a;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float fv = static_cast<float>(a.value[j]);
                    sum += fv * fv;
                }
            }
            cached[it] = a;
        }
    }
    const float inverse = rsqrtf(block_sum(sum, scratch) / static_cast<float>(hidden) + eps);
    #pragma unroll
    for (int it = 0; it < ITEMS; ++it) {
        const int idx = int(threadIdx.x) + it * THREADS;
        if (idx < nv) {
            const Vec8<scalar_t> w = wv[idx];
            Vec8<scalar_t> o;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const scalar_t normalized = static_cast<scalar_t>(
                    static_cast<float>(cached[it].value[j]) * inverse);
                o.value[j] = static_cast<scalar_t>(
                    static_cast<float>(normalized) * static_cast<float>(w.value[j]));
            }
            ov[idx] = o;
        }
    }
}

// Two-pass 16B-vectorized RMSNorm for large aligned hidden sizes (D > 4096).
template <typename scalar_t, bool RESIDUAL>
__global__ void norm_vec8_large_kernel(const scalar_t* __restrict__ x,
                                       const scalar_t* __restrict__ residual,
                                       const scalar_t* __restrict__ weight,
                                       scalar_t* __restrict__ output,
                                       scalar_t* __restrict__ summed,
                                       int64_t hidden, float eps) {
    const int64_t base = static_cast<int64_t>(blockIdx.x) * hidden;
    const int nv = static_cast<int>(hidden >> 3);
    const Vec8<scalar_t>* __restrict__ xv = reinterpret_cast<const Vec8<scalar_t>*>(x + base);
    const Vec8<scalar_t>* __restrict__ rv = RESIDUAL ? reinterpret_cast<const Vec8<scalar_t>*>(residual + base) : nullptr;
    const Vec8<scalar_t>* __restrict__ wv = reinterpret_cast<const Vec8<scalar_t>*>(weight);
    Vec8<scalar_t>* __restrict__ ov = reinterpret_cast<Vec8<scalar_t>*>(output + base);
    Vec8<scalar_t>* __restrict__ sv = RESIDUAL ? reinterpret_cast<Vec8<scalar_t>*>(summed + base) : nullptr;

    __shared__ float scratch[WARPS];
    float sum = 0.f;
    for (int idx = int(threadIdx.x); idx < nv; idx += THREADS) {
        Vec8<scalar_t> a = xv[idx];
        if constexpr (RESIDUAL) {
            const Vec8<scalar_t> r = rv[idx];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const scalar_t rounded = static_cast<scalar_t>(
                    static_cast<float>(a.value[j]) + static_cast<float>(r.value[j]));
                a.value[j] = rounded;
                const float fv = static_cast<float>(rounded);
                sum += fv * fv;
            }
            sv[idx] = a;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float fv = static_cast<float>(a.value[j]);
                sum += fv * fv;
            }
        }
    }
    const float inverse = rsqrtf(block_sum(sum, scratch) / static_cast<float>(hidden) + eps);
    for (int idx = int(threadIdx.x); idx < nv; idx += THREADS) {
        const Vec8<scalar_t> a = RESIDUAL ? sv[idx] : xv[idx];
        const Vec8<scalar_t> w = wv[idx];
        Vec8<scalar_t> o;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const scalar_t normalized = static_cast<scalar_t>(
                static_cast<float>(a.value[j]) * inverse);
            o.value[j] = static_cast<scalar_t>(
                static_cast<float>(normalized) * static_cast<float>(w.value[j]));
        }
        ov[idx] = o;
    }
}

template <typename scalar_t, bool RESIDUAL>
__global__ void norm_kernel(const scalar_t* x, const scalar_t* residual,
    const scalar_t* weight, scalar_t* output, scalar_t* summed, int64_t hidden, float eps) {
    const int64_t base = static_cast<int64_t>(blockIdx.x) * hidden;
    __shared__ float scratch[WARPS];
    float sum = 0.f;
    for (int64_t d = threadIdx.x; d < hidden; d += THREADS) {
        float value = static_cast<float>(x[base + d]);
        if (RESIDUAL) {
            // Eager residual_add returns a low-precision tensor before norm.
            scalar_t rounded = static_cast<scalar_t>(value + static_cast<float>(residual[base + d]));
            summed[base + d] = rounded;
            value = static_cast<float>(rounded);
        }
        sum += value * value;
    }
    const float inverse = rsqrtf(block_sum(sum, scratch) / static_cast<float>(hidden) + eps);
    for (int64_t d = threadIdx.x; d < hidden; d += THREADS) {
        float value = RESIDUAL ? static_cast<float>(summed[base + d]) : static_cast<float>(x[base + d]);
        // Qwen3 casts normalized activation before multiplying the weight.
        scalar_t normalized = static_cast<scalar_t>(value * inverse);
        output[base + d] = static_cast<scalar_t>(static_cast<float>(normalized) * static_cast<float>(weight[d]));
    }
}

template <typename scalar_t, bool SILU>
__global__ void pointwise_kernel(const scalar_t* x, const scalar_t* other,
                                 scalar_t* output, int64_t elements) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < elements; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float value = static_cast<float>(x[index]);
        if (SILU) {
            // Match torch.silu(gate) * up: round SiLU before multiplication.
            scalar_t activated = static_cast<scalar_t>(value / (1.f + expf(-value)));
            output[index] = static_cast<scalar_t>(static_cast<float>(activated) * static_cast<float>(other[index]));
        } else {
            output[index] = static_cast<scalar_t>(value + static_cast<float>(other[index]));
        }
    }
}

template <typename scalar_t, bool SILU>
__global__ void pointwise_vec4_kernel(const Vec4<scalar_t>* x, const Vec4<scalar_t>* other,
                                      Vec4<scalar_t>* output, int64_t vectors) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < vectors; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        Vec4<scalar_t> a = x[index], b = other[index], result;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float value = static_cast<float>(a.value[i]);
            if (SILU) {
                scalar_t activated = static_cast<scalar_t>(value / (1.f + expf(-value)));
                result.value[i] = static_cast<scalar_t>(static_cast<float>(activated) * static_cast<float>(b.value[i]));
            } else {
                result.value[i] = static_cast<scalar_t>(value + static_cast<float>(b.value[i]));
            }
        }
        output[index] = result;
    }
}

} // namespace dandan_elementwise
