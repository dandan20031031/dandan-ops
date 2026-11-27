#pragma once

// GDN prefill causal depthwise conv1d (varlen) for Qwen3.6.
// qkv [total_T, C] token-major, weight [C, K], cu_seqlens [B+1] int32.
// out[t,c] = SiLU(sum_i weight[c,i] * qkv[t-(K-1)+i, c]), zero-padded at each
// sequence start (cu_seqlens). Anchored to transformers causal_conv1d_fn.

#include <cuda_runtime.h>
#include <cstdint>

namespace dandan_gdn {

__device__ __forceinline__ float gdn_conv_silu(float v) { return v / (1.f + expf(-v)); }

template <typename scalar_t>
__global__ void gdn_causal_conv_kernel(const scalar_t* __restrict__ qkv,
                                       const scalar_t* __restrict__ weight,
                                       const int32_t* __restrict__ cu_seqlens,
                                       scalar_t* __restrict__ out,
                                       int64_t total, int C, int K, int B) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int t = static_cast<int>(idx / C);
        const int c = static_cast<int>(idx % C);
        int lo = 0, hi = B;
        while (lo + 1 < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (cu_seqlens[mid] <= t) lo = mid; else hi = mid;
        }
        const int start = cu_seqlens[lo];
        const scalar_t* w = weight + static_cast<int64_t>(c) * K;
        float acc = 0.f;
        for (int i = 0; i < K; ++i) {
            const int src = t - (K - 1) + i;
            if (src >= start)
                acc += static_cast<float>(w[i]) * static_cast<float>(qkv[static_cast<int64_t>(src) * C + c]);
        }
        out[idx] = static_cast<scalar_t>(gdn_conv_silu(acc));
    }
}

}  // namespace dandan_gdn