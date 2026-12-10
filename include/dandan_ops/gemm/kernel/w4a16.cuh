#pragma once

// W4A16 (INT4 weight-only) GEMV and dequantization for Qwen3.6.
//
// Storage contract (quantization.py): packed [N, K/8] int32, word t holds
// k=8t..8t+7 low-nibble-first; scales [N, K/g] FP32; zeros [N, K/g] int32 in
// [0,15]; g a multiple of 8 so each packed word lies in one group.
//
// gemv: one warp/block per output row, decode M<=8. Reads packed weights and
// activations coalesced (16B vector load for x), dequantizes in registers with
// scale/zero hoisted out of the 8-nibble loop, FP32 accumulation.
// dequant: grid-stride expansion to BF16 [N,K] for the prefill path, which then
// reuses the proven BF16 GEMM. Only arch/detail dependencies.

#include <cuda_runtime.h>
#include <cstdint>

#include <dandan_ops/arch/ptx.h>

namespace dandan_w4a16 {

constexpr int W4A16_WARPS = 8;
constexpr int W4A16_MAX_M = 8;

template <typename scalar_t>
struct alignas(16) W4Vec8 {
    scalar_t v[8];
};

__device__ __forceinline__ float w4a16_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off /= 2) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// Expand packed INT4 to BF16/FP16 [N,K]. One thread per packed word (8 values),
// 16-byte vector store. Grid-stride over N*(K/8) words.
template <typename scalar_t>
__global__ void w4a16_dequant_kernel(const int32_t* __restrict__ packed,
                                     const float* __restrict__ scales,
                                     const int32_t* __restrict__ zeros,
                                     scalar_t* __restrict__ out,
                                     int N, int K, int groups, int group_size) {
    const int k_words = K >> 3;
    const int64_t words = static_cast<int64_t>(N) * k_words;
    for (int64_t w = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         w < words; w += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int n = static_cast<int>(w / k_words);
        const int t = static_cast<int>(w % k_words);
        const int k0 = t << 3;
        const int grp = (group_size == 128) ? (k0 >> 7) : (k0 / group_size);
        const float s = scales[static_cast<int64_t>(n) * groups + grp];
        const float z = static_cast<float>(zeros[static_cast<int64_t>(n) * groups + grp]);
        const int32_t word = packed[w];
        alignas(16) scalar_t vals[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = k0 + j;
            const float wv = (static_cast<float>((word >> (4 * j)) & 0xF) - z) * s;
            vals[j] = k < K ? static_cast<scalar_t>(wv) : static_cast<scalar_t>(0.f);
        }
        if (k0 + 8 <= K && (K & 7) == 0) {
            reinterpret_cast<int4*>(out + static_cast<int64_t>(n) * K + k0)[0] =
                *reinterpret_cast<const int4*>(vals);
        } else {
            for (int j = 0; j < 8 && k0 + j < K; ++j)
                out[static_cast<int64_t>(n) * K + k0 + j] = vals[j];
        }
    }
}

__device__ __forceinline__ int w4a16_find_expert(const int32_t* offsets, int experts, int row) {
    int lo = 0, hi = experts;
    while (lo + 1 < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (offsets[mid] <= row) lo = mid; else hi = mid;
    }
    return lo;
}

// Precompute each packed row's GPU cache slot (one binary search per row, not per
// output element). The grouped GEMV then reads row_slot[row] directly.
__global__ void w4a16_row_slot_kernel(const int32_t* __restrict__ offsets,
                                      const int32_t* __restrict__ slot_map,
                                      int32_t* __restrict__ row_slot,
                                      int T, int experts, int slots) {
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < T;
         row += gridDim.x * blockDim.x) {
        const int e = w4a16_find_expert(offsets, experts, row);
        const int slot = slot_map[e];
        dandan_ops::arch::kernel_assert(slot >= 0 && slot < slots);
        row_slot[row] = slot;
    }
}

// Grouped W4A16 GEMV with precomputed per-row slot, 16B vectorized x loads,
// and hoisted scale/zero arithmetic.
template <typename scalar_t>
__global__ void grouped_w4a16_gemv_kernel(const scalar_t* __restrict__ x,
                                          const int32_t* __restrict__ packed_cache,
                                          const float* __restrict__ scales,
                                          const int32_t* __restrict__ zeros,
                                          const int32_t* __restrict__ row_slot,
                                          scalar_t* __restrict__ y,
                                          int T, int N, int K,
                                          int groups, int group_size) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int k_words = K >> 3;
    const bool x_vec_ok = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15) == 0);
    const int64_t total = static_cast<int64_t>(T) * N;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * W4A16_WARPS + warp;
         idx < total; idx += static_cast<int64_t>(gridDim.x) * W4A16_WARPS) {
        const int row = static_cast<int>(idx / N);
        const int n = static_cast<int>(idx % N);
        const int slot = row_slot[row];
        const int64_t wbase = (static_cast<int64_t>(slot) * N + n);
        const int32_t* prow = packed_cache + wbase * k_words;
        const float* srow = scales + wbase * groups;
        const int32_t* zrow = zeros + wbase * groups;
        const scalar_t* xrow = x + static_cast<int64_t>(row) * K;
        float acc = 0.f;
        if (x_vec_ok) {
            const W4Vec8<scalar_t>* xv_row = reinterpret_cast<const W4Vec8<scalar_t>*>(xrow);
            for (int t = lane; t < k_words; t += 32) {
                const int32_t word = prow[t];
                const W4Vec8<scalar_t> xv = xv_row[t];
                const int k0 = t << 3;
                const int grp = (group_size == 128) ? (k0 >> 7) : (k0 / group_size);
                const float s = srow[grp];
                const float z = static_cast<float>(zrow[grp]);
                float sum_qx = 0.f, sum_x = 0.f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float xf = static_cast<float>(xv.v[j]);
                    const float q = static_cast<float>((word >> (4 * j)) & 0xF);
                    sum_qx = fmaf(q, xf, sum_qx);
                    sum_x += xf;
                }
                acc = fmaf(fmaf(-z, sum_x, sum_qx), s, acc);
            }
        } else {
            for (int t = lane; t < k_words; t += 32) {
                const int32_t word = prow[t];
                const int k0 = t << 3;
                const int grp = (group_size == 128) ? (k0 >> 7) : (k0 / group_size);
                const float s = srow[grp];
                const float z = static_cast<float>(zrow[grp]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int k = k0 + j;
                    if (k >= K) break;
                    const float w = (static_cast<float>((word >> (4 * j)) & 0xF) - z) * s;
                    acc += static_cast<float>(xrow[k]) * w;
                }
            }
        }
        const float sum = w4a16_warp_sum(acc);
        if (lane == 0) y[idx] = static_cast<scalar_t>(sum);
    }
}

// Block-per-row GEMV: 256 threads cooperate on one output row. Weight words are
// read coalesced (4B/thread); x is read coalesced 16B per word (8 values).
// FP32 accumulation, block reduction. M templated for the decode M=1..8 case.
template <typename scalar_t, int M>
__global__ void w4a16_gemv_block(const scalar_t* __restrict__ x,
                                 const int32_t* __restrict__ packed,
                                 const float* __restrict__ scales,
                                 const int32_t* __restrict__ zeros,
                                 scalar_t* __restrict__ y,
                                 int N, int K, int groups, int group_size) {
    const int n = blockIdx.x;
    const int t = threadIdx.x;
    const int k_words = K >> 3;
    const bool x_vec_ok = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15) == 0);
    const int32_t* prow = packed + static_cast<int64_t>(n) * k_words;
    const float* srow = scales + static_cast<int64_t>(n) * groups;
    const int32_t* zrow = zeros + static_cast<int64_t>(n) * groups;
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    if (x_vec_ok) {
        for (int w = t; w < k_words; w += blockDim.x) {
            const int32_t word = prow[w];
            const int k0 = w << 3;
            const int grp = (group_size == 128) ? (k0 >> 7) : (k0 / group_size);
            const float s = srow[grp];
            const float z = static_cast<float>(zrow[grp]);
            float qv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) qv[j] = static_cast<float>((word >> (4 * j)) & 0xF);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const W4Vec8<scalar_t> xv =
                    reinterpret_cast<const W4Vec8<scalar_t>*>(x + static_cast<int64_t>(m) * K)[w];
                float sum_qx = 0.f, sum_x = 0.f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float xf = static_cast<float>(xv.v[j]);
                    sum_qx = fmaf(qv[j], xf, sum_qx);
                    sum_x += xf;
                }
                acc[m] = fmaf(fmaf(-z, sum_x, sum_qx), s, acc[m]);
            }
        }
    } else {
        for (int w = t; w < k_words; w += blockDim.x) {
            const int32_t word = prow[w];
            const int k0 = w << 3;
            const int grp = (group_size == 128) ? (k0 >> 7) : (k0 / group_size);
            const float s = srow[grp];
            const float z = static_cast<float>(zrow[grp]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int k = k0 + j;
                if (k >= K) break;
                const float wv = (static_cast<float>((word >> (4 * j)) & 0xF) - z) * s;
                #pragma unroll
                for (int m = 0; m < M; ++m)
                    acc[m] += static_cast<float>(x[static_cast<int64_t>(m) * K + k]) * wv;
            }
        }
    }
    __shared__ float red[M][8];
    const int lane = t % 32, warp = t / 32, warps = blockDim.x / 32;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off /= 2) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) red[m][warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = lane < warps ? red[m][lane] : 0.f;
            #pragma unroll
            for (int off = 16; off > 0; off /= 2) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) y[static_cast<int64_t>(m) * N + n] = static_cast<scalar_t>(v);
        }
    }
}

}  // namespace dandan_w4a16
