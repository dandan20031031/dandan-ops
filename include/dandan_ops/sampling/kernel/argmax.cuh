#pragma once

// Greedy token selection: one block per row, two-level reduction.
//
// Ties resolve to the lowest index and NaN beats any finite value, matching
// torch.argmax. The result stays on the device (int64), so the operator is
// safe inside a CUDA Graph.
#include <cstdint>
#include <limits>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <dandan_ops/detail/numeric.h>

namespace dandan_ops {
namespace sampling {

template <typename T>
__device__ __forceinline__ float to_float(T value) {
  if constexpr (std::is_same<T, float>::value) {
    return value;
  } else {
    return detail::as_float(value);
  }
}

// True when (value, index) is a better maximum than (best_value, best_index).
__device__ __forceinline__ bool better(float value, int index, float best_value,
                                       int best_index) {
  const bool value_nan = value != value;
  const bool best_nan = best_value != best_value;
  if (value_nan != best_nan) return value_nan;
  if (value != best_value) return value > best_value;
  return index < best_index;
}

template <typename T>
__global__ void argmax_kernel(const T* logits, int64_t* out, int vocab) {
  constexpr int kWarps = 8;
  constexpr int kDisabled = std::numeric_limits<int>::max();
  const T* row = logits + int64_t(blockIdx.x) * vocab;

  float best_value = -INFINITY;
  int best_index = kDisabled;
  for (int i = int(threadIdx.x); i < vocab; i += blockDim.x) {
    const float value = to_float(row[i]);
    if (better(value, i, best_value, best_index)) {
      best_value = value;
      best_index = i;
    }
  }

  const int lane = int(threadIdx.x) & 31;
  const int warp = int(threadIdx.x) >> 5;
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other_value = __shfl_down_sync(0xffffffffu, best_value, offset);
    const int other_index = __shfl_down_sync(0xffffffffu, best_index, offset);
    if (better(other_value, other_index, best_value, best_index)) {
      best_value = other_value;
      best_index = other_index;
    }
  }

  __shared__ float warp_value[kWarps];
  __shared__ int warp_index[kWarps];
  const int warps = (blockDim.x + 31) >> 5;
  if (lane == 0) {
    warp_value[warp] = best_value;
    warp_index[warp] = best_index;
  }
  __syncthreads();

  if (warp == 0) {
    best_value = lane < warps ? warp_value[lane] : -INFINITY;
    best_index = lane < warps ? warp_index[lane] : kDisabled;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float other_value = __shfl_down_sync(0xffffffffu, best_value, offset);
      const int other_index = __shfl_down_sync(0xffffffffu, best_index, offset);
      if (better(other_value, other_index, best_value, best_index)) {
        best_value = other_value;
        best_index = other_index;
      }
    }
    if (lane == 0) out[blockIdx.x] = best_index;
  }
}

}  // namespace sampling
}  // namespace dandan_ops
