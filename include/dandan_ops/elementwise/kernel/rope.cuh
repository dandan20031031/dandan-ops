#pragma once

// Split-half rotary position embedding (RoPE).
//
// Fused Q+K kernel supporting FP32/FP16/BF16 cos/sin tables without host-side
// dtype conversion copies. Dimensions at or past rotary_dim are copied
// unchanged, covering both full and partial rotary embeddings.
#include <cstdint>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <dandan_ops/detail/numeric.h>

namespace dandan_ops {
namespace data {

template <typename T>
__device__ __forceinline__ float rope_to_float(T v) {
  if constexpr (std::is_same<T, float>::value) {
    return v;
  } else {
    return detail::as_float(v);
  }
}

template <typename T>
struct alignas(8) RopeVec4 {
  T v[4];
};

// Fused Q+K vectorized RoPE for aligned rows with (rotary_dim / 2) % 4 == 0
// and rotary_dim == head_dim (the common full-rotary LLM path).
// Each thread processes 4 split-half pairs (8 elements) using 8B vector I/O.
template <typename T, typename CosT>
__global__ void rope_qk_vec4_kernel(
    T* __restrict__ out_q, const T* __restrict__ in_q,
    T* __restrict__ out_k, const T* __restrict__ in_k,
    const CosT* __restrict__ cos_tab, const CosT* __restrict__ sin_tab,
    int tokens, int hq, int hk, int head_dim, int cos_stride) {
  const int half_vec = head_dim >> 3;  // (head_dim / 2) / 4
  const int total_heads = hq + hk;
  const int64_t total_work = int64_t(tokens) * total_heads * half_vec;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_work; idx += int64_t(gridDim.x) * blockDim.x) {
    const int vi = int(idx % half_vec);
    const int64_t ht = idx / half_vec;
    const int head_all = int(ht % total_heads);
    const int token = int(ht / total_heads);

    const bool is_q = head_all < hq;
    const int head = is_q ? head_all : (head_all - hq);
    const int heads = is_q ? hq : hk;
    const T* src = (is_q ? in_q : in_k) + (int64_t(token) * heads + head) * head_dim;
    T* dst = (is_q ? out_q : out_k) + (int64_t(token) * heads + head) * head_dim;

    const int half = head_dim >> 1;
    const RopeVec4<T> v1 = reinterpret_cast<const RopeVec4<T>*>(src)[vi];
    const RopeVec4<T> v2 = reinterpret_cast<const RopeVec4<T>*>(src + half)[vi];
    const CosT* cptr = cos_tab + int64_t(token) * cos_stride + vi * 4;
    const CosT* sptr = sin_tab + int64_t(token) * cos_stride + vi * 4;

    RopeVec4<T> o1, o2;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float x1 = detail::as_float(v1.v[j]);
      const float x2 = detail::as_float(v2.v[j]);
      const float c = rope_to_float(cptr[j]);
      const float s = rope_to_float(sptr[j]);
      o1.v[j] = detail::from_float<T>(x1 * c - x2 * s);
      o2.v[j] = detail::from_float<T>(x1 * s + x2 * c);
    }
    reinterpret_cast<RopeVec4<T>*>(dst)[vi] = o1;
    reinterpret_cast<RopeVec4<T>*>(dst + half)[vi] = o2;
  }
}

// General fused Q+K RoPE covering partial rotary, odd half widths, or unaligned buffers.
template <typename T, typename CosT>
__global__ void rope_qk_kernel(
    T* __restrict__ out_q, const T* __restrict__ in_q,
    T* __restrict__ out_k, const T* __restrict__ in_k,
    const CosT* __restrict__ cos_tab, const CosT* __restrict__ sin_tab,
    int tokens, int hq, int hk, int head_dim, int rotary_dim, int cos_stride) {
  const int head_all = int(blockIdx.x);
  const int token = int(blockIdx.y);
  const bool is_q = head_all < hq;
  const int head = is_q ? head_all : (head_all - hq);
  const int heads = is_q ? hq : hk;
  const int half = rotary_dim >> 1;
  const int64_t base = (int64_t(token) * heads + head) * head_dim;
  const int64_t cos_base = int64_t(token) * cos_stride;
  const T* in = is_q ? in_q : in_k;
  T* out = is_q ? out_q : out_k;

  for (int i = int(threadIdx.x); i < half; i += blockDim.x) {
    const float x1 = detail::as_float(in[base + i]);
    const float x2 = detail::as_float(in[base + i + half]);
    const float c = rope_to_float(cos_tab[cos_base + i]);
    const float s = rope_to_float(sin_tab[cos_base + i]);
    out[base + i] = detail::from_float<T>(x1 * c - x2 * s);
    out[base + i + half] = detail::from_float<T>(x1 * s + x2 * c);
  }
  for (int i = rotary_dim + int(threadIdx.x); i < head_dim; i += blockDim.x) {
    out[base + i] = in[base + i];
  }
}

}  // namespace data
}  // namespace dandan_ops
