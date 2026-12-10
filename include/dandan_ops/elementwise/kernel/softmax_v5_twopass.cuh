#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <math.h>

__device__ __forceinline__ float softmax_block_max(float val, float* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));
    if (lane == 0) scratch[warp] = val;
    __syncthreads();
    val = threadIdx.x < (blockDim.x >> 5) ? scratch[lane] : -INFINITY;
    if (warp == 0) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));
        if (lane == 0) scratch[0] = val;
    }
    __syncthreads();
    return scratch[0];
}

__device__ __forceinline__ float softmax_block_sum(float val, float* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_xor_sync(0xffffffffu, val, off);
    if (lane == 0) scratch[warp] = val;
    __syncthreads();
    val = threadIdx.x < (blockDim.x >> 5) ? scratch[lane] : 0.f;
    if (warp == 0) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            val += __shfl_xor_sync(0xffffffffu, val, off);
        if (lane == 0) scratch[0] = val;
    }
    __syncthreads();
    return scratch[0];
}

__global__ void softmax_v5_twopass(float const* __restrict__ input, float* __restrict__ output, int M, int N) {
    const int row = int(blockIdx.x);
    if (row >= M) return;
    const size_t base = static_cast<size_t>(row) * N;
    __shared__ float scratch[32];

    const bool vec4_ok = ((N & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(input + base) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(output + base) & 15) == 0);

    if (vec4_ok) {
        const int nv = N >> 2;
        const float4* __restrict__ iv = reinterpret_cast<const float4*>(input + base);
        float4* __restrict__ ov = reinterpret_cast<float4*>(output + base);

        if (nv <= 1024 && blockDim.x == 256) {
            // Single-pass register cache for N <= 4096: 1 global read, 1 expf per element.
            float4 vals[4];
            float max_val = -INFINITY;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = int(threadIdx.x) + i * 256;
                if (idx < nv) {
                    const float4 v = iv[idx];
                    vals[i] = v;
                    max_val = fmaxf(max_val, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
                }
            }
            const float row_max = softmax_block_max(max_val, scratch);
            __syncthreads();
            float sum = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = int(threadIdx.x) + i * 256;
                if (idx < nv) {
                    vals[i].x = expf(vals[i].x - row_max);
                    vals[i].y = expf(vals[i].y - row_max);
                    vals[i].z = expf(vals[i].z - row_max);
                    vals[i].w = expf(vals[i].w - row_max);
                    sum += vals[i].x + vals[i].y + vals[i].z + vals[i].w;
                }
            }
            const float inv_sum = 1.f / softmax_block_sum(sum, scratch);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = int(threadIdx.x) + i * 256;
                if (idx < nv) {
                    float4 o;
                    o.x = vals[i].x * inv_sum;
                    o.y = vals[i].y * inv_sum;
                    o.z = vals[i].z * inv_sum;
                    o.w = vals[i].w * inv_sum;
                    ov[idx] = o;
                }
            }
            return;
        }

        float max_val = -INFINITY;
        for (int idx = int(threadIdx.x); idx < nv; idx += blockDim.x) {
            const float4 v = iv[idx];
            max_val = fmaxf(max_val, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
        const float row_max = softmax_block_max(max_val, scratch);
        __syncthreads();
        float sum = 0.f;
        for (int idx = int(threadIdx.x); idx < nv; idx += blockDim.x) {
            const float4 v = iv[idx];
            sum += expf(v.x - row_max) + expf(v.y - row_max) + expf(v.z - row_max) + expf(v.w - row_max);
        }
        const float inv_sum = 1.f / softmax_block_sum(sum, scratch);
        for (int idx = int(threadIdx.x); idx < nv; idx += blockDim.x) {
            const float4 v = iv[idx];
            float4 o;
            o.x = expf(v.x - row_max) * inv_sum;
            o.y = expf(v.y - row_max) * inv_sum;
            o.z = expf(v.z - row_max) * inv_sum;
            o.w = expf(v.w - row_max) * inv_sum;
            ov[idx] = o;
        }
        return;
    }

    float max_val = -INFINITY;
    for (int i = int(threadIdx.x); i < N; i += int(blockDim.x))
        max_val = fmaxf(max_val, input[base + i]);
    const float row_max = softmax_block_max(max_val, scratch);
    __syncthreads();
    float sum = 0.f;
    for (int i = int(threadIdx.x); i < N; i += int(blockDim.x))
        sum += expf(input[base + i] - row_max);
    const float inv_sum = 1.f / softmax_block_sum(sum, scratch);
    for (int i = int(threadIdx.x); i < N; i += int(blockDim.x))
        output[base + i] = expf(input[base + i] - row_max) * inv_sum;
}
