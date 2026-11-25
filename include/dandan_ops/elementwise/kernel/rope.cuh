#pragma once

// Split-half rotary position embedding (RoPE).
//
// The caller supplies precomputed cos/sin tables of width rotary_dim/2 for each
// token. Dimensions at or past rotary_dim are copied unchanged, so the same
// kernel covers full rotary and partial rotary (e.g. rotary_dim = head_dim/4).
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <dandan_ops/detail/numeric.h>

namespace dandan_ops {
namespace data {

// One block per (head, token). Threads below half apply the rotation to a pair;
// every thread also helps copy the non-rotated tail.
template <typename T>
__global__ void rope_kernel(T* out, const T* in, const float* cos, const float* sin,
                            int heads, int head_dim, int rotary_dim, int cos_stride) {
  const int head = blockIdx.x;
  const int token = blockIdx.y;
  const int half = rotary_dim >> 1;
  const int64_t base = (int64_t(token) * heads + head) * head_dim;
  const int64_t cos_base = int64_t(token) * cos_stride;
  if (threadIdx.x < half) {
    const int i = threadIdx.x;
    const float x1 = detail::as_float(in[base + i]);
    const float x2 = detail::as_float(in[base + i + half]);
    const float c = cos[cos_base + i];
    const float s = sin[cos_base + i];
    out[base + i] = detail::from_float<T>(x1 * c - x2 * s);
    out[base + i + half] = detail::from_float<T>(x1 * s + x2 * c);
  }
  for (int i = rotary_dim + int(threadIdx.x); i < head_dim; i += blockDim.x) {
    out[base + i] = in[base + i];
  }
}

}  // namespace data
}  // namespace dandan_ops
