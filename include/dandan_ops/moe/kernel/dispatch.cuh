#pragma once

// MoE token dispatch (permute) and combine for Qwen3.6.
//
// permute groups the T*top_k routed rows by expert in O(n) (histogram + prefix +
// scatter) instead of a sort. Within an expert the row order is unspecified
// (atomic cursor); rows are independent, so the grouped GEMM and the final
// combine are order-invariant. gather_idx[flat_slot] = packed row, the inverse
// permutation used by combine to gather each token's k rows back.
//
// combine accumulates each token's k expert outputs in FP32 (weights FP32),
// optionally adds a shared-expert tensor, and rounds once to the input dtype.
// All metadata stays on device; both operators are CUDA Graph safe.

#include <cuda_runtime.h>
#include <cstdint>

#include <dandan_ops/arch/ptx.h>

namespace dandan_moe {

constexpr int DISPATCH_THREADS = 256;

template <typename scalar_t>
struct alignas(16) MoeVec8 {
    scalar_t v[8];
};

__global__ void permute_hist_kernel(const int32_t* __restrict__ ids,
                                    int32_t* __restrict__ counts, int n, int experts) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        const int e = ids[i];
        dandan_ops::arch::kernel_assert(e >= 0 && e < experts);
        atomicAdd(&counts[e], 1);
    }
}

// Single block: exclusive prefix sum of counts -> offsets[E+1], cursor[E]=offsets.
__global__ void permute_prefix_kernel(const int32_t* __restrict__ counts,
                                      int32_t* __restrict__ offsets,
                                      int32_t* __restrict__ cursor, int experts) {
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < experts; ++e) {
            offsets[e] = acc;
            cursor[e] = acc;
            acc += counts[e];
        }
        offsets[experts] = acc;
    }
}

// One block per routed slot: claim a packed row, record the inverse map, copy x.
template <typename scalar_t>
__global__ void permute_scatter_kernel(const scalar_t* __restrict__ x,
                                       const int32_t* __restrict__ ids,
                                       scalar_t* __restrict__ packed,
                                       int32_t* __restrict__ gather_idx,
                                       int32_t* __restrict__ cursor,
                                       int K, int top_k) {
    const int slot = blockIdx.x;
    __shared__ int dest;
    if (threadIdx.x == 0) {
        const int e = ids[slot];
        dest = atomicAdd(&cursor[e], 1);
        gather_idx[slot] = dest;
    }
    __syncthreads();
    const int token = slot / top_k;
    const scalar_t* src = x + static_cast<int64_t>(token) * K;
    scalar_t* dst = packed + static_cast<int64_t>(dest) * K;
    if ((K & 7) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
        const int4* s4 = reinterpret_cast<const int4*>(src);
        int4* d4 = reinterpret_cast<int4*>(dst);
        for (int v = threadIdx.x; v < K / 8; v += blockDim.x) d4[v] = s4[v];
    } else {
        for (int d = threadIdx.x; d < K; d += blockDim.x) dst[d] = src[d];
    }
}

// One block per token: cache top_k (row, weight) pairs in smem, gather with 16B
// vector loads, FP32 weighted sum (+ optional shared), 16B vector store.
template <typename scalar_t>
__global__ void combine_kernel(const scalar_t* __restrict__ projected,
                               const float* __restrict__ weights,
                               const int32_t* __restrict__ gather_idx,
                               const scalar_t* __restrict__ shared,
                               scalar_t* __restrict__ output,
                               int K, int top_k) {
    constexpr int kMaxCachedK = 64;
    const int token = blockIdx.x;
    const int64_t out_base = static_cast<int64_t>(token) * K;
    const int64_t w_base = static_cast<int64_t>(token) * top_k;

    __shared__ int s_rows[kMaxCachedK];
    __shared__ float s_weights[kMaxCachedK];
    const bool cached = top_k <= kMaxCachedK;
    if (cached && threadIdx.x < top_k) {
        s_rows[threadIdx.x] = gather_idx[w_base + threadIdx.x];
        s_weights[threadIdx.x] = weights[w_base + threadIdx.x];
    }
    __syncthreads();

    const bool vec8_ok = ((K & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(projected) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(output + out_base) & 15) == 0) &&
        (shared == nullptr || ((reinterpret_cast<uintptr_t>(shared + out_base) & 15) == 0));

    if (vec8_ok && cached) {
        const int nv = K >> 3;
        const MoeVec8<scalar_t>* __restrict__ pv = reinterpret_cast<const MoeVec8<scalar_t>*>(projected);
        const MoeVec8<scalar_t>* __restrict__ sv = shared ? reinterpret_cast<const MoeVec8<scalar_t>*>(shared + out_base) : nullptr;
        MoeVec8<scalar_t>* __restrict__ ov = reinterpret_cast<MoeVec8<scalar_t>*>(output + out_base);
        for (int vi = int(threadIdx.x); vi < nv; vi += blockDim.x) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int j = 0; j < top_k; ++j) {
                const float w = s_weights[j];
                const MoeVec8<scalar_t> p = pv[static_cast<int64_t>(s_rows[j]) * nv + vi];
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    acc[i] = fmaf(w, static_cast<float>(p.v[i]), acc[i]);
            }
            if (sv != nullptr) {
                const MoeVec8<scalar_t> s = sv[vi];
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] += static_cast<float>(s.v[i]);
            }
            MoeVec8<scalar_t> o;
            #pragma unroll
            for (int i = 0; i < 8; ++i) o.v[i] = static_cast<scalar_t>(acc[i]);
            ov[vi] = o;
        }
        return;
    }

    for (int d = threadIdx.x; d < K; d += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < top_k; ++j) {
            const int row = cached ? s_rows[j] : gather_idx[w_base + j];
            const float w = cached ? s_weights[j] : weights[w_base + j];
            acc += w * static_cast<float>(projected[static_cast<int64_t>(row) * K + d]);
        }
        if (shared != nullptr) acc += static_cast<float>(shared[out_base + d]);
        output[out_base + d] = static_cast<scalar_t>(acc);
    }
}

}  // namespace dandan_moe
