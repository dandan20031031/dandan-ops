#pragma once
#include <math.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <dandan_ops/detail/numeric.h>

namespace dandan_flash {

using dandan_ops::detail::as_float;
using dandan_ops::detail::from_float;
// Split KV into 256-token chunks. Four warps scan disjoint tokens and
// combine FP32 online-softmax states without materializing scores.
template<typename T, int D, bool PAGED, int QK = D, bool INDEXED = false>
__global__ void decode(const T* q, const T* k, const T* v, T* out, float* scratch,
    int Hq, int Hkv, int K, int visible, int splits, float scale, int window,
    float softcap, const int* tables, const int* lengths, int width, int block_size,
    int num_blocks, const int* indices = nullptr, int topk = 0,
    int queries = 1, int query_start = 0) {
    constexpr int CHUNK = 256, R = D / 32;
    const int row = blockIdx.x, split = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int QR = QK / 32;
    const int hq = row % Hq, query_row = row / Hq;
    const int batch = INDEXED && !PAGED ? query_row / queries : query_row;
    const int hkv = hq / (Hq / Hkv);
    if constexpr (INDEXED && !PAGED) visible = query_start + query_row % queries + 1;
    if constexpr (PAGED) {
        visible = lengths[batch];
        if (visible < 0 || visible > K || visible > int64_t(width) * block_size) visible = 0;
    }
    const int lower = window > 0 ? max(0, visible - window) : 0;
    const int begin = INDEXED ? split * CHUNK : max(split * CHUNK, lower);
    const int end = INDEXED ? (splits == 1 ? topk : min((split + 1) * CHUNK, topk))
                            : min((split + 1) * CHUNK, visible);
    // Split counts follow the plan's max_context so graphs replay, but a row may
    // be shorter than the longest one. Splits entirely past `visible` are empty
    // and their scratch slots are not read by merge_decode_ranged (same window
    // arithmetic), so skip them before touching memory.
    if constexpr (PAGED) {
        if (splits > 1 && split > 0 && begin >= end && window <= 0) return;
    }
    float qf[QR], acc[R] = {}, m = -INFINITY, l = 0.0f;
    #pragma unroll
    for (int i = 0; i < QR; ++i) qf[i] = as_float(q[size_t(row) * QK + lane + 32 * i]);
    for (int slot = begin + warp; slot < end; slot += 4) {
        int token = slot;
        if constexpr (INDEXED) {
            token = indices[size_t(query_row) * topk + slot];
            if (token < 0 || token >= visible) continue;
        }
        size_t base;
        if constexpr (PAGED) {
            const int page = tables[size_t(batch) * width + token / block_size];
            if (page < 0 || page >= num_blocks) continue;
            base = ((size_t(page) * block_size + token % block_size) * Hkv + hkv) * QK;
        } else base = ((size_t(batch) * Hkv + hkv) * K + token) * QK;
        float score = 0.0f;
        #pragma unroll
        for (int i = 0; i < QR; ++i) score += qf[i] * as_float(k[base + lane + 32 * i]);
        #pragma unroll
        for (int offset = 16; offset; offset /= 2) score += __shfl_xor_sync(0xffffffff, score, offset);
        score *= scale;
        if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
        const float next_m = fmaxf(m, score);
        const float correction = expf(m - next_m), p = expf(score - next_m);
        l = l * correction + p;
        #pragma unroll
        for (int i = 0; i < R; ++i) acc[i] = acc[i] * correction + p * as_float(v[base + lane + 32 * i]);
        m = next_m;
    }
    __shared__ float warp_acc[4][D], warp_max[4], warp_sum[4];
    #pragma unroll
    for (int i = 0; i < R; ++i) warp_acc[warp][lane + 32 * i] = acc[i];
    if (lane == 0) { warp_max[warp] = m; warp_sum[warp] = l; }
    __syncthreads();
    float max_all = -INFINITY, denominator = 0.0f;
    float weights[4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) max_all = fmaxf(max_all, warp_max[w]);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        weights[w] = warp_sum[w] > 0.0f ? expf(warp_max[w] - max_all) : 0.0f;
        denominator += warp_sum[w] * weights[w];
    }
    const size_t off = (size_t(row) * splits + split) * (D + 2);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float numerator = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) numerator += warp_acc[w][d] * weights[w];
        if (splits == 1) out[size_t(row) * D + d] = from_float<T>(denominator > 0 ? numerator / denominator : 0.0f);
        else scratch[off + d] = numerator;
    }
    if (splits > 1 && threadIdx.x == 0) {
        scratch[off + D] = max_all; scratch[off + D + 1] = denominator;
    }
}

template<typename T, int D>
__global__ void merge_decode(const float* scratch, T* out, int splits) {
    const size_t base = size_t(blockIdx.x) * splits * (D + 2);
    float m = -INFINITY;
    for (int s = 0; s < splits; ++s) m = fmaxf(m, scratch[base + s * (D + 2) + D]);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float numerator = 0.0f, denominator = 0.0f;
        for (int s = 0; s < splits; ++s) {
            const size_t off = base + s * (D + 2);
            const float correction = scratch[off + D + 1] > 0 ? expf(scratch[off + D] - m) : 0.0f;
            numerator += scratch[off + d] * correction;
            denominator += scratch[off + D + 1] * correction;
        }
        out[size_t(blockIdx.x) * D + d] = from_float<T>(denominator > 0 ? numerator / denominator : 0.0f);
    }
}

// Paged rows share the plan's split count (fixed at graph capture), so a short
// row only fills ceil(visible/CHUNK) splits. Merge only those: every skipped
// split is empty, keeps the same ascending order for max/sum and the same
// correction, so results are bitwise identical to merge_decode.
// Launched with 128 threads; the shared reduction assumes that block size.
template<typename T, int D>
__global__ void merge_decode_ranged(const float* scratch, T* out, int splits,
    const int* lengths, int Hq, int K, int width, int block_size) {
    constexpr int CHUNK = 256;
    const int row = blockIdx.x;
    int visible = lengths[row / Hq];
    if (visible < 0 || visible > K || visible > int64_t(width) * block_size) visible = 0;
    const int used = min(splits, max(1, (visible + CHUNK - 1) / CHUNK));
    const size_t base = size_t(row) * splits * (D + 2);
    extern __shared__ float s_corr[];
    __shared__ float s_reduce[128], s_max, s_den;
    float local = -INFINITY;
    for (int s = threadIdx.x; s < used; s += blockDim.x)
        local = fmaxf(local, scratch[base + s * (D + 2) + D]);
    s_reduce[threadIdx.x] = local;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset)
            s_reduce[threadIdx.x] = fmaxf(s_reduce[threadIdx.x], s_reduce[threadIdx.x + offset]);
        __syncthreads();
    }
    if (threadIdx.x == 0) s_max = s_reduce[0];
    __syncthreads();
    const float m = s_max;
    for (int s = threadIdx.x; s < used; s += blockDim.x) {
        const float sum = scratch[base + s * (D + 2) + D + 1];
        s_corr[s] = sum > 0 ? expf(scratch[base + s * (D + 2) + D] - m) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float denominator = 0.0f;
        for (int s = 0; s < used; ++s)
            denominator += scratch[base + s * (D + 2) + D + 1] * s_corr[s];
        s_den = denominator;
    }
    __syncthreads();
    const float denominator = s_den;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float numerator = 0.0f;
        for (int s = 0; s < used; ++s) numerator += scratch[base + s * (D + 2) + d] * s_corr[s];
        out[size_t(row) * D + d] = from_float<T>(denominator > 0 ? numerator / denominator : 0.0f);
    }
}
} // namespace dandan_flash
