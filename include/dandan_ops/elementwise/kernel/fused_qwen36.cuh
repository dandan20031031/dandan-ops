#pragma once

// Qwen3.6 (qwen3_5_moe) fused normalization and gating kernels.
//
// Rounding contracts anchored to transformers modeling_qwen3_5_moe.py:
//   * RMSNorm is zero-centered: norm(x) * (1 + weight), multiplied in FP32 and
//     rounded once at the store (unlike Qwen3 dense, which rounds before weight).
//   * RMSNormGated: norm(x) rounded, * weight (rounded), * silu(gate) in FP32,
//     rounded once at the store.
//   * sigmoid_mul: x * sigmoid(gate), sigmoid rounded to the input dtype first.
//
// Memory-bound design: 16-byte (Vec8) vector loads/stores, x read once into
// registers, FP32 reduction. ROW_THREADS selects the row mapping: 32 = one warp
// per row (small D, avoids idle threads and block reduction), 256 = one block per
// row (large D). A scalar fallback covers unaligned / non-multiple-of-8 / huge D.
// Only arch/detail dependencies are allowed; no other operator family is included.

#include <cuda_runtime.h>
#include <cstdint>

namespace dandan_qwen36 {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int kMaxPerThread = 8;  // scalar register cache covers D <= 2048

template <typename scalar_t>
struct alignas(16) Vec8 { scalar_t v[8]; };

template <typename scalar_t>
struct alignas(8) Vec4 { scalar_t v[4]; };

__device__ __forceinline__ float warp_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    return value;
}

__device__ __forceinline__ float block_sum(float value, float* scratch) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    value = warp_sum(value);
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    value = threadIdx.x < WARPS ? scratch[lane] : 0.f;
    if (warp == 0) {
        value = warp_sum(value);
        if (lane == 0) scratch[0] = value;
    }
    __syncthreads();
    return scratch[0];
}

__device__ __forceinline__ float silu_f(float v) { return v / (1.f + expf(-v)); }
__device__ __forceinline__ float sigmoid_f(float v) { return 1.f / (1.f + expf(-v)); }

// Vectorized zero-centered RMSNorm. Requires D % 8 == 0, D <= ROW_THREADS*8 and
// 16-byte alignment of x/weight/residual/output. Each thread owns one Vec8.
template <typename scalar_t, bool RESIDUAL, int ROW_THREADS>
__global__ void norm_zc_vec(const scalar_t* __restrict__ x,
                            const scalar_t* __restrict__ residual,
                            const scalar_t* __restrict__ weight,
                            scalar_t* __restrict__ output,
                            scalar_t* __restrict__ summed,
                            int M, int D, float eps) {
    constexpr int RPB = THREADS / ROW_THREADS;
    const int row = blockIdx.x * RPB + threadIdx.x / ROW_THREADS;
    const int tid = threadIdx.x % ROW_THREADS;
    if (row >= M) return;
    const int64_t base = static_cast<int64_t>(row) * D;
    const int nv = D >> 3;
    __shared__ float scratch[WARPS];
    float vals[8];
    float sum = 0.f;
    if (tid < nv) {
        const Vec8<scalar_t> a = reinterpret_cast<const Vec8<scalar_t>*>(x + base)[tid];
        Vec8<scalar_t> r;
        if (RESIDUAL) r = reinterpret_cast<const Vec8<scalar_t>*>(residual + base)[tid];
        Vec8<scalar_t> rs;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = static_cast<float>(a.v[j]);
            if (RESIDUAL) {
                scalar_t rounded = static_cast<scalar_t>(v + static_cast<float>(r.v[j]));
                rs.v[j] = rounded;
                v = static_cast<float>(rounded);
            }
            vals[j] = v;
            sum += v * v;
        }
        if (RESIDUAL) reinterpret_cast<Vec8<scalar_t>*>(summed + base)[tid] = rs;
    }
    const float total = (ROW_THREADS == 32) ? warp_sum(sum) : block_sum(sum, scratch);
    const float scale = rsqrtf(total / static_cast<float>(D) + eps);
    if (tid < nv) {
        const Vec8<scalar_t> w = reinterpret_cast<const Vec8<scalar_t>*>(weight)[tid];
        Vec8<scalar_t> o;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            o.v[j] = static_cast<scalar_t>(vals[j] * scale * (1.f + static_cast<float>(w.v[j])));
        reinterpret_cast<Vec8<scalar_t>*>(output + base)[tid] = o;
    }
}

// Vectorized gated RMSNorm (GDN output). Same alignment/mapping requirements.
template <typename scalar_t, int ROW_THREADS>
__global__ void norm_gated_vec(const scalar_t* __restrict__ x,
                               const scalar_t* __restrict__ gate,
                               const scalar_t* __restrict__ weight,
                               scalar_t* __restrict__ output,
                               int M, int D, float eps) {
    constexpr int RPB = THREADS / ROW_THREADS;
    const int row = blockIdx.x * RPB + threadIdx.x / ROW_THREADS;
    const int tid = threadIdx.x % ROW_THREADS;
    if (row >= M) return;
    const int64_t base = static_cast<int64_t>(row) * D;
    const int nv = D >> 3;
    __shared__ float scratch[WARPS];
    float vals[8], gates[8];
    float sum = 0.f;
    if (tid < nv) {
        const Vec8<scalar_t> a = reinterpret_cast<const Vec8<scalar_t>*>(x + base)[tid];
        const Vec8<scalar_t> g = reinterpret_cast<const Vec8<scalar_t>*>(gate + base)[tid];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            vals[j] = static_cast<float>(a.v[j]);
            gates[j] = static_cast<float>(g.v[j]);
            sum += vals[j] * vals[j];
        }
    }
    const float total = (ROW_THREADS == 32) ? warp_sum(sum) : block_sum(sum, scratch);
    const float scale = rsqrtf(total / static_cast<float>(D) + eps);
    if (tid < nv) {
        const Vec8<scalar_t> w = reinterpret_cast<const Vec8<scalar_t>*>(weight)[tid];
        Vec8<scalar_t> o;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const scalar_t normalized = static_cast<scalar_t>(vals[j] * scale);
            const scalar_t weighted = static_cast<scalar_t>(
                static_cast<float>(normalized) * static_cast<float>(w.v[j]));
            o.v[j] = static_cast<scalar_t>(static_cast<float>(weighted) * silu_f(gates[j]));
        }
        reinterpret_cast<Vec8<scalar_t>*>(output + base)[tid] = o;
    }
}

// Scalar fallback: single-pass register cache for D <= 2048, two-pass otherwise.
template <typename scalar_t, bool RESIDUAL>
__global__ void norm_zc_scalar(const scalar_t* __restrict__ x,
                               const scalar_t* __restrict__ residual,
                               const scalar_t* __restrict__ weight,
                               scalar_t* __restrict__ output,
                               scalar_t* __restrict__ summed,
                               int64_t hidden, float eps) {
    const int64_t base = static_cast<int64_t>(blockIdx.x) * hidden;
    __shared__ float scratch[WARPS];
    float sum = 0.f;
    if (hidden <= THREADS * kMaxPerThread) {
        float vals[kMaxPerThread];
        #pragma unroll
        for (int s = 0; s < kMaxPerThread; ++s) {
            const int64_t i = threadIdx.x + s * THREADS;
            float v = 0.f;
            if (i < hidden) {
                v = static_cast<float>(x[base + i]);
                if (RESIDUAL) {
                    scalar_t rounded = static_cast<scalar_t>(v + static_cast<float>(residual[base + i]));
                    summed[base + i] = rounded;
                    v = static_cast<float>(rounded);
                }
                sum += v * v;
            }
            vals[s] = v;
        }
        const float scale = rsqrtf(block_sum(sum, scratch) / static_cast<float>(hidden) + eps);
        #pragma unroll
        for (int s = 0; s < kMaxPerThread; ++s) {
            const int64_t i = threadIdx.x + s * THREADS;
            if (i < hidden)
                output[base + i] = static_cast<scalar_t>(vals[s] * scale * (1.f + static_cast<float>(weight[i])));
        }
    } else {
        for (int64_t i = threadIdx.x; i < hidden; i += THREADS) {
            float v = static_cast<float>(x[base + i]);
            if (RESIDUAL) {
                scalar_t rounded = static_cast<scalar_t>(v + static_cast<float>(residual[base + i]));
                summed[base + i] = rounded;
                v = static_cast<float>(rounded);
            }
            sum += v * v;
        }
        const float scale = rsqrtf(block_sum(sum, scratch) / static_cast<float>(hidden) + eps);
        for (int64_t i = threadIdx.x; i < hidden; i += THREADS) {
            const float v = RESIDUAL ? static_cast<float>(summed[base + i]) : static_cast<float>(x[base + i]);
            output[base + i] = static_cast<scalar_t>(v * scale * (1.f + static_cast<float>(weight[i])));
        }
    }
}

template <typename scalar_t>
__global__ void norm_gated_scalar(const scalar_t* __restrict__ x,
                                  const scalar_t* __restrict__ gate,
                                  const scalar_t* __restrict__ weight,
                                  scalar_t* __restrict__ output,
                                  int64_t hidden, float eps) {
    const int64_t base = static_cast<int64_t>(blockIdx.x) * hidden;
    __shared__ float scratch[WARPS];
    float sum = 0.f;
    if (hidden <= THREADS * kMaxPerThread) {
        float vals[kMaxPerThread], gates[kMaxPerThread];
        #pragma unroll
        for (int s = 0; s < kMaxPerThread; ++s) {
            const int64_t i = threadIdx.x + s * THREADS;
            float v = 0.f, g = 0.f;
            if (i < hidden) {
                v = static_cast<float>(x[base + i]);
                g = static_cast<float>(gate[base + i]);
                sum += v * v;
            }
            vals[s] = v;
            gates[s] = g;
        }
        const float scale = rsqrtf(block_sum(sum, scratch) / static_cast<float>(hidden) + eps);
        #pragma unroll
        for (int s = 0; s < kMaxPerThread; ++s) {
            const int64_t i = threadIdx.x + s * THREADS;
            if (i < hidden) {
                const scalar_t normalized = static_cast<scalar_t>(vals[s] * scale);
                const scalar_t weighted = static_cast<scalar_t>(
                    static_cast<float>(normalized) * static_cast<float>(weight[i]));
                output[base + i] = static_cast<scalar_t>(static_cast<float>(weighted) * silu_f(gates[s]));
            }
        }
    } else {
        for (int64_t i = threadIdx.x; i < hidden; i += THREADS) {
            const float v = static_cast<float>(x[base + i]);
            sum += v * v;
        }
        const float scale = rsqrtf(block_sum(sum, scratch) / static_cast<float>(hidden) + eps);
        for (int64_t i = threadIdx.x; i < hidden; i += THREADS) {
            const scalar_t normalized = static_cast<scalar_t>(static_cast<float>(x[base + i]) * scale);
            const scalar_t weighted = static_cast<scalar_t>(
                static_cast<float>(normalized) * static_cast<float>(weight[i]));
            output[base + i] = static_cast<scalar_t>(
                static_cast<float>(weighted) * silu_f(static_cast<float>(gate[base + i])));
        }
    }
}

// x * sigmoid(gate), sigmoid rounded to scalar_t before the multiply.
template <typename scalar_t>
__global__ void sigmoid_mul_scalar(const scalar_t* __restrict__ x,
                                   const scalar_t* __restrict__ gate,
                                   scalar_t* __restrict__ output, int64_t elements) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const scalar_t sig = static_cast<scalar_t>(sigmoid_f(static_cast<float>(gate[i])));
        output[i] = static_cast<scalar_t>(static_cast<float>(x[i]) * static_cast<float>(sig));
    }
}

template <typename scalar_t, typename Vec>
__global__ void sigmoid_mul_vec(const Vec* __restrict__ x, const Vec* __restrict__ gate,
                                Vec* __restrict__ output, int64_t vectors) {
    constexpr int N = sizeof(Vec) / sizeof(scalar_t);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vectors; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const Vec a = x[i], b = gate[i];
        Vec r;
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const scalar_t sig = static_cast<scalar_t>(sigmoid_f(static_cast<float>(b.v[j])));
            r.v[j] = static_cast<scalar_t>(static_cast<float>(a.v[j]) * static_cast<float>(sig));
        }
        output[i] = r;
    }
}

}  // namespace dandan_qwen36