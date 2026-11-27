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

// One block per (batch, v_head); blockDim = Dv threads, thread d owns column d of
// S[Dk, Dv]. S lives in dynamic shared memory (FP32). Requires Dk == Dv == blockDim.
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
    const int bh = blockIdx.x;
    const int batch = bh / num_v_heads;
    const int h = bh % num_v_heads;
    const int kh = h / (num_v_heads / num_k_heads);
    const int d = threadIdx.x;
    const int D = head_dim;

    extern __shared__ float smem[];
    float* S = smem;                 // [D * D]
    float* sk = S + D * D;           // [D]
    float* sq = sk + D;              // [D]
    float* sv = sq + D;              // [D]
    float* scratch = sv + D;         // [blockDim/32]

    const int64_t sbase = static_cast<int64_t>(bh) * D * D;
    for (int j = 0; j < D; ++j)
        S[j * D + d] = state[sbase + static_cast<int64_t>(j) * D + d];

    const int64_t qk_base = (static_cast<int64_t>(batch) * num_k_heads + kh) * D;
    const int64_t v_base = static_cast<int64_t>(bh) * D;
    const float kd = static_cast<float>(k[qk_base + d]);
    const float qd = static_cast<float>(q[qk_base + d]);
    const float vd = static_cast<float>(v[v_base + d]);

    // block reduction of sum(k^2) and sum(q^2)
    const int lane = d % 32, warp = d / 32, warps = blockDim.x / 32;
    float sk2 = kd * kd, sq2 = qd * qd;
    #pragma unroll
    for (int off = 16; off > 0; off /= 2) {
        sk2 += __shfl_down_sync(0xffffffffu, sk2, off);
        sq2 += __shfl_down_sync(0xffffffffu, sq2, off);
    }
    if (lane == 0) { scratch[warp] = sk2; scratch[warps + warp] = sq2; }
    __syncthreads();
    if (warp == 0) {
        float a1 = lane < warps ? scratch[lane] : 0.f;
        float a2 = lane < warps ? scratch[warps + lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off /= 2) {
            a1 += __shfl_down_sync(0xffffffffu, a1, off);
            a2 += __shfl_down_sync(0xffffffffu, a2, off);
        }
        if (lane == 0) { scratch[0] = a1; scratch[1] = a2; }
    }
    __syncthreads();
    const float knorm = rsqrtf(scratch[0] + 1e-6f);
    const float qnorm = rsqrtf(scratch[1] + 1e-6f) * q_scale;
    sk[d] = kd * knorm;
    sq[d] = qd * qnorm;
    sv[d] = vd;
    __syncthreads();

    const int64_t ba = static_cast<int64_t>(batch) * num_v_heads + h;
    const float beta = gdn_sigmoid(static_cast<float>(b[ba]));
    const float g = -expf(A_log[h]) * gdn_softplus(static_cast<float>(a[ba]) + dt_bias[h]);
    const float decay = expf(g);

    // Each thread owns column d: decay, read kv, delta update, read out.
    float kv = 0.f;
    for (int j = 0; j < D; ++j) {
        float sij = S[j * D + d] * decay;
        S[j * D + d] = sij;
        kv += sij * sk[j];
    }
    const float delta = (sv[d] - kv) * beta;
    float o = 0.f;
    for (int j = 0; j < D; ++j) {
        const float sij = S[j * D + d] + sk[j] * delta;
        S[j * D + d] = sij;
        o += sij * sq[j];
    }
    for (int j = 0; j < D; ++j)
        state[sbase + static_cast<int64_t>(j) * D + d] = S[j * D + d];
    out[v_base + d] = static_cast<scalar_t>(o);
}

}  // namespace dandan_gdn