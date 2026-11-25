#pragma once

#include "sm80_prefill.cuh"

namespace dandan_flash {
constexpr int mla_latent = 512;
constexpr int mla_qk = 576;
constexpr int mla_partial_stride = mla_latent + 4;
constexpr int mla_max_splits = 2048 / 64;
constexpr int mla_heads_per_tile = 16;
constexpr int mla_keys_per_tile = 32;
constexpr int mla_stride = mla_qk + 8;
template<int CachedQ>
constexpr int mla_sparse_smem = (mla_heads_per_tile * (mla_stride - CachedQ)
                                 + mla_keys_per_tile * mla_stride) * sizeof(__nv_bfloat16);

__device__ __forceinline__ void mla_ldmatrix_x2(uint32_t& lo, uint32_t& hi, uint32_t address) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(lo), "=r"(hi) : "r"(address));
}

// Each CTA reuses a gathered KV tile across 16 query heads. Warps first
// partition the score columns, then partition the latent output columns.
template<bool Paged, int CachedQ = 0>
__global__ void __launch_bounds__(128) sparse_mla_tensorcore(
    const __nv_bfloat16* q, const __nv_bfloat16* kv, __nv_bfloat16* out, float* partial,
    const int* ids, const int* tables, const int* lengths,
    int heads, int queries, int capacity, int query_start, int topk, int tokens_per_split,
    int width, int page_size, int pages, float scale) {
    using T = __nv_bfloat16;
    constexpr int heads_tile = mla_heads_per_tile, keys_tile = mla_keys_per_tile, stride = mla_stride;
    constexpr int q_stride = stride - CachedQ;
    constexpr int cached_stride = CachedQ + 8;
    constexpr int cached_fragments = CachedQ / 16;
    constexpr int tail_vectors = (mla_qk - CachedQ) / 8;
    constexpr int output_tiles = mla_latent / 4 / 16;
    constexpr int prob_stride = keys_tile + 8;

    const int head_tiles = (heads + heads_tile - 1) / heads_tile;
    const int query = blockIdx.x / head_tiles;
    const int first_head = (blockIdx.x % head_tiles) * heads_tile;
    const int batch = query / queries;
    const int split = blockIdx.y, splits = gridDim.y;
    int visible = query_start + query % queries + 1;
    if constexpr (Paged) {
        visible = lengths[batch];
        if (visible < 0 || visible > capacity) visible = 0;
    }
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row8 = lane % 8, matrix = lane / 8;
    const int row_group = lane / 4, column_pair = lane % 4;

    extern __shared__ __align__(16) unsigned char storage[];
    auto* qs = reinterpret_cast<T*>(storage);
    auto* ks = qs + heads_tile * q_stride;
    __shared__ int64_t offsets[keys_tile];
    __shared__ float logits[heads_tile][keys_tile];
    __shared__ __align__(16) T probabilities[heads_tile][prob_stride];
    __shared__ float running_max[heads_tile], running_sum[heads_tile], correction[heads_tile];

    constexpr int vectors = mla_qk / 8;
    uint32_t q_fragments[cached_fragments > 0 ? cached_fragments : 1][4];
    if constexpr (CachedQ > 0) {
        // Temporarily stage the cached part in the storage later used by KV.
        constexpr int cached_vectors = CachedQ / 8;
        for (int v = tid; v < heads_tile * cached_vectors; v += blockDim.x) {
            const int row = v / cached_vectors, col = (v % cached_vectors) * 8;
            const int head = first_head + row;
            *reinterpret_cast<uint4*>(qs + row * cached_stride + col) = head < heads
                ? *reinterpret_cast<const uint4*>(q + (size_t(query) * heads + head) * mla_qk + col)
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        #pragma unroll
        for (int fragment = 0; fragment < cached_fragments; ++fragment) {
            auto& a = q_fragments[fragment];
            ldmatrix_x4(a[0], a[1], a[2], a[3], shared_address(
                qs + (row8 + (matrix & 1) * 8) * cached_stride + fragment * 16 + (matrix >> 1) * 8));
        }
        __syncthreads();
    }
    for (int v = tid; v < heads_tile * tail_vectors; v += blockDim.x) {
        const int row = v / tail_vectors, col = (v % tail_vectors) * 8;
        const int head = first_head + row;
        *reinterpret_cast<uint4*>(qs + row * q_stride + col) = head < heads
            ? *reinterpret_cast<const uint4*>(q + (size_t(query) * heads + head) * mla_qk + CachedQ + col)
            : make_uint4(0, 0, 0, 0);
    }
    if (tid < heads_tile) {
        running_max[tid] = -INFINITY;
        running_sum[tid] = 0;
    }
    // Two n=8 fragments per output tile, with FP32 accumulation.
    float accum[output_tiles][8] = {};
    const int end = min(topk, (split + 1) * tokens_per_split);
    for (int start = split * tokens_per_split; start < end; start += keys_tile) {
        bool has_token = false;
        if (tid < keys_tile) {
            const int slot = start + tid;
            const int token = slot < end ? ids[size_t(query) * topk + slot] : -1;
            int64_t offset = -1;
            if (token >= 0 && token < visible) {
                if constexpr (Paged) {
                    const int page = tables[size_t(batch) * width + token / page_size];
                    if (page >= 0 && page < pages)
                        offset = (int64_t(page) * page_size + token % page_size) * mla_qk;
                } else {
                    offset = (int64_t(batch) * capacity + token) * mla_qk;
                }
            }
            offsets[tid] = offset;
            has_token = offset >= 0;
        }
        if (!__syncthreads_or(has_token)) continue;

        for (int v = tid; v < keys_tile * vectors; v += blockDim.x) {
            const int row = v / vectors, col = (v % vectors) * 8;
            const int64_t offset = offsets[row];
            __pipeline_memcpy_async(ks + row * stride + col, offset >= 0 ? kv + offset + col : kv,
                                    16, offset >= 0 ? 0 : 16);
        }
        __pipeline_commit();
        __pipeline_wait_prior(0);
        __syncthreads();

        float score[4] = {};
        #pragma unroll
        for (int fragment = 0; fragment < cached_fragments; ++fragment) {
            const auto& a = q_fragments[fragment];
            uint32_t b0, b1;
            mla_ldmatrix_x2(b0, b1, shared_address(
                ks + (warp * 8 + row8) * stride + fragment * 16 + (matrix & 1) * 8));
            mma_m16n8k16<T>(score[0], score[1], score[2], score[3], a[0], a[1], a[2], a[3], b0, b1);
        }
        #pragma unroll 4
        for (int k = CachedQ; k < mla_qk; k += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, shared_address(
                qs + (row8 + (matrix & 1) * 8) * q_stride + k - CachedQ + (matrix >> 1) * 8));
            mla_ldmatrix_x2(b0, b1, shared_address(
                ks + (warp * 8 + row8) * stride + k + (matrix & 1) * 8));
            mma_m16n8k16<T>(score[0], score[1], score[2], score[3], a0, a1, a2, a3, b0, b1);
        }
        constexpr float log2e = 1.4426950408889634f;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int key = warp * 8 + 2 * column_pair + c;
            const bool valid = offsets[key] >= 0;
            logits[row_group][key] = valid ? score[c] * (scale * log2e) : -INFINITY;
            logits[row_group + 8][key] = valid ? score[c + 2] * (scale * log2e) : -INFINITY;
        }
        __syncthreads();

        const int row = tid / 8, sublane = tid % 8;
        float local_max = -INFINITY;
        #pragma unroll
        for (int key = sublane; key < keys_tile; key += 8)
            local_max = fmaxf(local_max, logits[row][key]);
        #pragma unroll
        for (int step = 4; step > 0; step /= 2)
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, step));
        const float previous = __shfl_sync(0xffffffff,
            sublane == 0 ? running_max[row] : 0.0f, lane & ~7);
        const float next = fmaxf(previous, local_max);
        const float adjust = exp2f(previous - next);
        // Every processed tile has at least one valid token for every head.
        float sum = 0;
        #pragma unroll
        for (int key = sublane; key < keys_tile; key += 8) {
            const float p = exp2f(logits[row][key] - next);
            probabilities[row][key] = from_float<T>(p);
            sum += p;
        }
        #pragma unroll
        for (int step = 4; step > 0; step /= 2)
            sum += __shfl_xor_sync(0xffffffff, sum, step);
        if (sublane == 0) {
            running_max[row] = next;
            running_sum[row] = running_sum[row] * adjust + sum;
            correction[row] = adjust;
        }
        __syncthreads();

        const float adjust0 = correction[row_group], adjust1 = correction[row_group + 8];
        #pragma unroll
        for (int n = 0; n < output_tiles; ++n) {
            #pragma unroll
            for (int x = 0; x < 8; ++x) accum[n][x] *= (x % 4 < 2 ? adjust0 : adjust1);
        }
        #pragma unroll
        for (int k = 0; k < keys_tile; k += 16) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, shared_address(
                &probabilities[row8 + (matrix & 1) * 8][k + (matrix >> 1) * 8]));
            #pragma unroll
            for (int n = 0; n < output_tiles; ++n) {
                uint32_t b0, b1, b2, b3;
                const int col = warp * (mla_latent / 4) + n * 16;
                ldmatrix_x4_trans(b0, b1, b2, b3, shared_address(
                    ks + (k + row8 + (matrix & 1) * 8) * stride + col + (matrix >> 1) * 8));
                auto& a = accum[n];
                mma_m16n8k16<T>(a[0], a[1], a[2], a[3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16<T>(a[4], a[5], a[6], a[7], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }

    // Required when topk is zero, before any tile-level barrier executes.
    __syncthreads();
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int row = row_group + h * 8, head = first_head + row;
        if (head >= heads) continue;
        const float denominator = running_sum[row];
        const float inv = denominator > 0 ? 1.0f / denominator : 0;
        const size_t output_row = size_t(query) * heads + head;
        const size_t partial_offset = (output_row * splits + split) * mla_partial_stride;
        #pragma unroll
        for (int n = 0; n < output_tiles; ++n) {
            #pragma unroll
            for (int group = 0; group < 2; ++group) {
                const int col = warp * (mla_latent / 4) + n * 16 + group * 8 + 2 * column_pair;
                const int x = 4 * group + 2 * h;
                if (splits == 1) {
                    out[output_row * mla_latent + col] = from_float<T>(accum[n][x] * inv);
                    out[output_row * mla_latent + col + 1] = from_float<T>(accum[n][x + 1] * inv);
                } else {
                    partial[partial_offset + col] = accum[n][x];
                    partial[partial_offset + col + 1] = accum[n][x + 1];
                }
            }
        }
        if (splits > 1 && warp == 0 && column_pair == 0) {
            partial[partial_offset + mla_latent] = running_max[row];
            partial[partial_offset + mla_latent + 1] = denominator;
        }
    }
}
// Normalize once per split and row, then reduce aligned vector fragments.
__global__ void sparse_mla_merge(const float* partial, __nv_bfloat16* out, int splits) {
    const float* row = partial + size_t(blockIdx.x) * splits * mla_partial_stride;
    __shared__ float split_weights[mla_max_splits];
    const int lane = threadIdx.x % 32;
    if (threadIdx.x < 32) {
        const float* state = row + min(lane, splits - 1) * mla_partial_stride + mla_latent;
        const float maximum = lane < splits ? state[0] : -INFINITY;
        const float count = lane < splits ? state[1] : 0;
        float max_all = maximum;
        #pragma unroll
        for (int step = 16; step > 0; step /= 2)
            max_all = fmaxf(max_all, __shfl_xor_sync(0xffffffff, max_all, step));
        const float weight = count > 0 ? exp2f(maximum - max_all) : 0;
        float normalizer = count * weight;
        #pragma unroll
        for (int step = 16; step > 0; step /= 2)
            normalizer += __shfl_xor_sync(0xffffffff, normalizer, step);
        if (lane < splits) split_weights[lane] = normalizer > 0 ? weight / normalizer : 0;
    }
    __syncthreads();

    const int col = threadIdx.x * 4;
    float4 result = make_float4(0, 0, 0, 0);
    for (int split = 0; split < splits; ++split) {
        const float weight = split_weights[split];
        const auto value = *reinterpret_cast<const float4*>(row + split * mla_partial_stride + col);
        result.x += value.x * weight;
        result.y += value.y * weight;
        result.z += value.z * weight;
        result.w += value.w * weight;
    }
    auto* dst = reinterpret_cast<uint2*>(out + size_t(blockIdx.x) * mla_latent + col);
    *dst = make_uint2(pack_pair<__nv_bfloat16>(result.x, result.y),
                      pack_pair<__nv_bfloat16>(result.z, result.w));
}

} // namespace dandan_flash
