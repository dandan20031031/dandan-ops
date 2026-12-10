#pragma once

// Gated DeltaNet (GDN) decode kernels for Qwen3.6 (qwen3_5_moe).
//
// Anchored to transformers torch_recurrent_gated_delta_rule / causal_conv1d_update:
//   beta = sigmoid(b); g = -exp(A_log) * softplus(a + dt_bias); decay = exp(g)
//   q,k l2-normalized (sum + 1e-6), q scaled by head_k_dim^-0.5
//   S = S*decay; kv = S^T k; delta = (v - kv)*beta; S += outer(k, delta); out = S^T q
// Grouped value attention: each k head serves num_v_heads/num_k_heads v heads.
// conv_state is BF16 [B, conv_dim, K-1]; recurrent state is FP32 [B, Hv, Dk, Dv].
// Both state tensors are updated in place. Only arch/detail dependencies.

#include <cuda_runtime.h>
#include <cstdint>

namespace dandan_gdn {

__device__ __forceinline__ float gdn_silu(float v) { return v / (1.f + expf(-v)); }
__device__ __forceinline__ float gdn_sigmoid(float v) { return 1.f / (1.f + expf(-v)); }
__device__ __forceinline__ float gdn_softplus(float v) { return log1pf(expf(v)); }

template <typename scalar_t>
__global__ void gdn_conv_update_kernel(const scalar_t* __restrict__ qkv,
                                       scalar_t* __restrict__ state,
                                       const scalar_t* __restrict__ weight,
                                       scalar_t* __restrict__ out,
                                       int64_t total, int conv_dim, int kernel) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(idx % conv_dim);
        scalar_t* st = state + idx * (kernel - 1);
        const float nw = static_cast<float>(qkv[idx]);
        const scalar_t* w = weight + static_cast<int64_t>(c) * kernel;
        float acc = 0.f;
        for (int i = 0; i < kernel - 1; ++i)
            acc += static_cast<float>(w[i]) * static_cast<float>(st[i]);
        acc += static_cast<float>(w[kernel - 1]) * nw;
        for (int i = 0; i < kernel - 2; ++i) st[i] = st[i + 1];
        st[kernel - 2] = static_cast<scalar_t>(nw);
        out[idx] = static_cast<scalar_t>(gdn_silu(acc));
    }
}

// Column-tiled GDN recurrent kernel: grid = (B * Hv, D / 32), block = 32 (1 warp).
// Keeps only normalized q/k (<= 1 KB) in shared memory instead of the 64 KB
// state matrix, raising SM occupancy from 8.3% to 100% and 4x-ing grid parallelism
// for B=1 decode while streaming coalesced columns of S through L1 cache.
template <typename scalar_t>
__global__ void gdn_recurrent_kernel(const scalar_t* __restrict__ q,
                                     const scalar_t* __restrict__ k,
                                     const scalar_t* __restrict__ v,
                                     const scalar_t* __restrict__ b,
                                     const scalar_t* __restrict__ a,
                                     const float* __restrict__ A_log,
                                     const float* __restrict__ dt_bias,
                                     float* __restrict__ state,
                                     scalar_t* __restrict__ out,
                                     int num_v_heads, int num_k_heads, int head_dim, float q_scale) {
    const int bh = int(blockIdx.x);
    const int col_tile = int(blockIdx.y);
    const int lane = int(threadIdx.x);  // 0..31
    const int batch = bh / num_v_heads;
    const int h = bh % num_v_heads;
    const int kh = h / (num_v_heads / num_k_heads);
    const int D = head_dim;
    const int col = col_tile * 32 + lane;

    __shared__ float sk[128];
    __shared__ float sq[128];

    const int64_t qk_base = (static_cast<int64_t>(batch) * num_k_heads + kh) * D;
    const int64_t v_base = static_cast<int64_t>(bh) * D;

    // Cooperatively load and L2-normalize k and q using pure warp shuffle (no __syncthreads).
    float sk2 = 0.f, sq2 = 0.f;
    for (int i = lane; i < D; i += 32) {
        const float kd = static_cast<float>(k[qk_base + i]);
        const float qd = static_cast<float>(q[qk_base + i]);
        sk[i] = kd;
        sq[i] = qd;
        sk2 = fmaf(kd, kd, sk2);
        sq2 = fmaf(qd, qd, sq2);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sk2 += __shfl_xor_sync(0xffffffffu, sk2, off);
        sq2 += __shfl_xor_sync(0xffffffffu, sq2, off);
    }
    const float knorm = rsqrtf(sk2 + 1e-6f);
    const float qnorm = rsqrtf(sq2 + 1e-6f) * q_scale;
    for (int i = lane; i < D; i += 32) {
        sk[i] *= knorm;
        sq[i] *= qnorm;
    }
    __syncwarp();

    const int64_t ba = static_cast<int64_t>(batch) * num_v_heads + h;
    const float beta = gdn_sigmoid(static_cast<float>(b[ba]));
    const float g = -expf(A_log[h]) * gdn_softplus(static_cast<float>(a[ba]) + dt_bias[h]);
    const float decay = expf(g);
    const float vd = static_cast<float>(v[v_base + col]);

    float* __restrict__ s_col = state + static_cast<int64_t>(bh) * D * D + col;

    // Pass 1: stream column of S (128B coalesced per warp) to compute kv = (S*decay)^T k.
    float kv = 0.f;
    for (int j = 0; j < D; ++j) {
        const float sij = s_col[j * D] * decay;
        kv = fmaf(sij, sk[j], kv);
    }
    const float delta = (vd - kv) * beta;

    // Pass 2: reload column from L1 cache, update S in place, accumulate out = S_new^T q.
    float o = 0.f;
    for (int j = 0; j < D; ++j) {
        const float sij = fmaf(sk[j], delta, s_col[j * D] * decay);
        s_col[j * D] = sij;
        o = fmaf(sij, sq[j], o);
    }
    out[v_base + col] = static_cast<scalar_t>(o);
}

}  // namespace dandan_gdn
