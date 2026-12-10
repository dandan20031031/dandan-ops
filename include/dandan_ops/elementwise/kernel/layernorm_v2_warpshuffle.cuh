#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <math.h>

// Centered variance avoids cancellation in E[x*x] - E[x]*E[x].
// Preserves the one-block-per-row FP32 inference interface while using 16B
// float4 vectorization and single-pass register caching for D <= 4096.
__device__ __forceinline__ float layernorm_block_sum(float value, float* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    value = threadIdx.x < (blockDim.x >> 5) ? scratch[lane] : 0.f;
    if (warp == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_xor_sync(0xffffffffu, value, offset);
        if (lane == 0) scratch[0] = value;
    }
    __syncthreads();
    return scratch[0];
}

__global__ void layernorm_v2_warpshuffle(
    const float* __restrict__ x, const float* __restrict__ gamma,
    const float* __restrict__ beta, float* __restrict__ y, int M, int D, float eps) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const size_t base = static_cast<size_t>(row) * D;
    __shared__ float scratch[32];

    const bool vec4_ok = ((D & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(x + base) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(gamma) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(beta) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(y + base) & 15) == 0);

    if (vec4_ok) {
        const int nv = D >> 2;
        const float4* __restrict__ xv = reinterpret_cast<const float4*>(x + base);
        const float4* __restrict__ gv = reinterpret_cast<const float4*>(gamma);
        const float4* __restrict__ bv = reinterpret_cast<const float4*>(beta);
        float4* __restrict__ yv = reinterpret_cast<float4*>(y + base);

        if (nv <= 1024 && blockDim.x == 256) {
            // Single-pass register cache for D <= 4096 (up to 4 float4s per thread).
            float4 vals[4];
            float sum = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = int(threadIdx.x) + i * 256;
                if (idx < nv) {
                    const float4 v = xv[idx];
                    vals[i] = v;
                    sum += v.x + v.y + v.z + v.w;
                }
            }
            const float mean = layernorm_block_sum(sum, scratch) / static_cast<float>(D);
            __syncthreads();
            float squares = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = int(threadIdx.x) + i * 256;
                if (idx < nv) {
                    const float d0 = vals[i].x - mean;
                    const float d1 = vals[i].y - mean;
                    const float d2 = vals[i].z - mean;
                    const float d3 = vals[i].w - mean;
                    squares += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                }
            }
            const float inverse = rsqrtf(layernorm_block_sum(squares, scratch) / static_cast<float>(D) + eps);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = int(threadIdx.x) + i * 256;
                if (idx < nv) {
                    const float4 g = gv[idx];
                    const float4 b = bv[idx];
                    float4 o;
                    o.x = (vals[i].x - mean) * inverse * g.x + b.x;
                    o.y = (vals[i].y - mean) * inverse * g.y + b.y;
                    o.z = (vals[i].z - mean) * inverse * g.z + b.z;
                    o.w = (vals[i].w - mean) * inverse * g.w + b.w;
                    yv[idx] = o;
                }
            }
            return;
        }

        // Large D: vectorized two-pass centered variance + vectorized store.
        float sum = 0.f;
        for (int idx = int(threadIdx.x); idx < nv; idx += blockDim.x) {
            const float4 v = xv[idx];
            sum += v.x + v.y + v.z + v.w;
        }
        const float mean = layernorm_block_sum(sum, scratch) / static_cast<float>(D);
        __syncthreads();
        float squares = 0.f;
        for (int idx = int(threadIdx.x); idx < nv; idx += blockDim.x) {
            const float4 v = xv[idx];
            const float d0 = v.x - mean;
            const float d1 = v.y - mean;
            const float d2 = v.z - mean;
            const float d3 = v.w - mean;
            squares += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
        const float inverse = rsqrtf(layernorm_block_sum(squares, scratch) / static_cast<float>(D) + eps);
        for (int idx = int(threadIdx.x); idx < nv; idx += blockDim.x) {
            const float4 v = xv[idx];
            const float4 g = gv[idx];
            const float4 b = bv[idx];
            float4 o;
            o.x = (v.x - mean) * inverse * g.x + b.x;
            o.y = (v.y - mean) * inverse * g.y + b.y;
            o.z = (v.z - mean) * inverse * g.z + b.z;
            o.w = (v.w - mean) * inverse * g.w + b.w;
            yv[idx] = o;
        }
        return;
    }

    // Scalar fallback for unaligned or non-multiple-of-4 rows.
    float sum = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sum += x[base + d];
    const float mean = layernorm_block_sum(sum, scratch) / D;
    __syncthreads();
    float squares = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float centered = x[base + d] - mean;
        squares += centered * centered;
    }
    const float inverse = rsqrtf(layernorm_block_sum(squares, scratch) / D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        y[base + d] = (x[base + d] - mean) * inverse * gamma[d] + beta[d];
}
