#pragma once

// MoE router top-k for Qwen3.6 (qwen3_5_moe).
//
// HF reference: softmax(logits, FP32) over all E experts -> topk(k) ->
// renormalize the k weights. Because softmax is monotonic, selecting the top-k
// raw logits and applying softmax to just those k is algebraically identical to
// renormalizing the top-k of the full softmax, so the kernel does the latter
// (k exponentials instead of E). Ties resolve to the lowest index and NaN wins;
// tied experts carry equal weight, so their order may differ from torch.topk
// without changing the routed MoE output. Outputs stay on device (int32 ids,
// FP32 weights), so the operator is CUDA Graph safe. One warp per token; E <= 256.

#include <cuda_runtime.h>
#include <cstdint>
#include <climits>

namespace dandan_moe {

constexpr int ROUTER_WARPS = 8;          // tokens per block
constexpr int ROUTER_MAX_PER_LANE = 8;   // E <= 256
constexpr int ROUTER_MAX_K = 32;

__device__ __forceinline__ bool router_better(float v, int i, float bv, int bi) {
    const bool vn = v != v, bn = bv != bv;
    if (vn != bn) return vn;
    if (v != bv) return v > bv;
    return i < bi;
}

__device__ __forceinline__ void router_warp_argmax(float& v, int& i) {
    #pragma unroll
    for (int off = 16; off > 0; off /= 2) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, off);
        const int oi = __shfl_xor_sync(0xffffffffu, i, off);
        if (router_better(ov, oi, v, i)) { v = ov; i = oi; }
    }
}

template <typename scalar_t>
__global__ void router_topk_kernel(const scalar_t* __restrict__ logits,
                                   int32_t* __restrict__ ids,
                                   float* __restrict__ weights,
                                   int tokens, int experts, int top_k) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int token = blockIdx.x * ROUTER_WARPS + warp;
    if (token >= tokens) return;
    const scalar_t* row = logits + static_cast<int64_t>(token) * experts;

    float v[ROUTER_MAX_PER_LANE];
    #pragma unroll
    for (int j = 0; j < ROUTER_MAX_PER_LANE; ++j) {
        const int idx = lane + j * 32;
        v[j] = idx < experts ? static_cast<float>(row[idx]) : -INFINITY;
    }

    float sel[ROUTER_MAX_K];
    for (int it = 0; it < top_k; ++it) {
        float bv = -INFINITY;
        int bi = INT_MAX;
        #pragma unroll
        for (int j = 0; j < ROUTER_MAX_PER_LANE; ++j) {
            const int idx = lane + j * 32;
            if (idx < experts && router_better(v[j], idx, bv, bi)) { bv = v[j]; bi = idx; }
        }
        router_warp_argmax(bv, bi);
        if (lane == 0) {
            ids[static_cast<int64_t>(token) * top_k + it] = bi;
            sel[it] = bv;
        }
        if (bi != INT_MAX && lane == bi % 32) v[bi / 32] = -INFINITY;
    }

    if (lane == 0) {
        float m = -INFINITY;
        for (int it = 0; it < top_k; ++it) m = fmaxf(m, sel[it]);
        float sum = 0.f;
        for (int it = 0; it < top_k; ++it) { sel[it] = expf(sel[it] - m); sum += sel[it]; }
        const float inv = 1.f / sum;
        for (int it = 0; it < top_k; ++it)
            weights[static_cast<int64_t>(token) * top_k + it] = sel[it] * inv;
    }
}

}  // namespace dandan_moe