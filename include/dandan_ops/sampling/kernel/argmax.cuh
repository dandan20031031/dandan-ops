#pragma once

// Greedy token selection: 16B-vectorized single-pass and Split-K two-stage
// reductions.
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
struct alignas(16) Vec16 {
  static constexpr int kElems = 16 / sizeof(T);
  T v[kElems];
};

__device__ __forceinline__ void block_reduce_argmax(float& best_value, int& best_index,
                                                    float* warp_value, int* warp_index) {
  constexpr int kDisabled = std::numeric_limits<int>::max();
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
  }
}

template <typename T>
__device__ __forceinline__ void scan_range(const T* __restrict__ row, int start, int end,
                                           float& best_value, int& best_index) {
  constexpr int kVec = Vec16<T>::kElems;
  const bool aligned = ((reinterpret_cast<uintptr_t>(row + start) & 15) == 0);
  if (aligned) {
    const int count = end - start;
    const int nvec = count / kVec;
    const Vec16<T>* vrow = reinterpret_cast<const Vec16<T>*>(row + start);
    for (int vi = int(threadIdx.x); vi < nvec; vi += blockDim.x) {
      const Vec16<T> pack = vrow[vi];
      const int base_idx = start + vi * kVec;
      #pragma unroll
      for (int j = 0; j < kVec; ++j) {
        const float value = to_float(pack.v[j]);
        const int idx = base_idx + j;
        if (better(value, idx, best_value, best_index)) {
          best_value = value;
          best_index = idx;
        }
      }
    }
    const int tail_start = start + nvec * kVec;
    for (int i = tail_start + int(threadIdx.x); i < end; i += blockDim.x) {
      const float value = to_float(row[i]);
      if (better(value, i, best_value, best_index)) {
        best_value = value;
        best_index = i;
      }
    }
  } else {
    for (int i = start + int(threadIdx.x); i < end; i += blockDim.x) {
      const float value = to_float(row[i]);
      if (better(value, i, best_value, best_index)) {
        best_value = value;
        best_index = i;
      }
    }
  }
}

template <typename T>
__global__ void argmax_kernel(const T* __restrict__ logits, int64_t* __restrict__ out, int vocab) {
  constexpr int kWarps = 8;
  constexpr int kDisabled = std::numeric_limits<int>::max();
  const T* row = logits + int64_t(blockIdx.x) * vocab;

  float best_value = -INFINITY;
  int best_index = kDisabled;
  scan_range<T>(row, 0, vocab, best_value, best_index);

  __shared__ float warp_value[kWarps];
  __shared__ int warp_index[kWarps];
  block_reduce_argmax(best_value, best_index, warp_value, warp_index);
  if (threadIdx.x == 0) out[blockIdx.x] = best_index;
}

// Stage 1 of Split-K argmax: grid = (splits, rows), each block reduces one
// aligned chunk of a row and writes its partial (value, index).
template <typename T>
__global__ void argmax_stage1_kernel(const T* __restrict__ logits,
                                     float* __restrict__ partial_vals,
                                     int* __restrict__ partial_idxs,
                                     int vocab, int splits, int chunk) {
  constexpr int kWarps = 8;
  constexpr int kDisabled = std::numeric_limits<int>::max();
  const int split = int(blockIdx.x);
  const int row_id = int(blockIdx.y);
  const int start = split * chunk;
  const int end = start + chunk < vocab ? start + chunk : vocab;

  float best_value = -INFINITY;
  int best_index = kDisabled;
  if (start < vocab) {
    const T* row = logits + int64_t(row_id) * vocab;
    scan_range<T>(row, start, end, best_value, best_index);
  }

  __shared__ float warp_value[kWarps];
  __shared__ int warp_index[kWarps];
  block_reduce_argmax(best_value, best_index, warp_value, warp_index);
  if (threadIdx.x == 0) {
    const int slot = row_id * splits + split;
    partial_vals[slot] = best_value;
    partial_idxs[slot] = best_index;
  }
}

// Stage 2 of Split-K argmax: grid = rows, reduces the per-split partials.
__global__ void argmax_stage2_kernel(const float* __restrict__ partial_vals,
                                     const int* __restrict__ partial_idxs,
                                     int64_t* __restrict__ out, int splits) {
  constexpr int kWarps = 8;
  constexpr int kDisabled = std::numeric_limits<int>::max();
  const int row_id = int(blockIdx.x);
  const float* pvals = partial_vals + int64_t(row_id) * splits;
  const int* pidxs = partial_idxs + int64_t(row_id) * splits;

  float best_value = -INFINITY;
  int best_index = kDisabled;
  for (int i = int(threadIdx.x); i < splits; i += blockDim.x) {
    const float value = pvals[i];
    const int idx = pidxs[i];
    if (better(value, idx, best_value, best_index)) {
      best_value = value;
      best_index = idx;
    }
  }

  __shared__ float warp_value[kWarps];
  __shared__ int warp_index[kWarps];
  block_reduce_argmax(best_value, best_index, warp_value, warp_index);
  if (threadIdx.x == 0) out[row_id] = best_index;
}

}  // namespace sampling
}  // namespace dandan_ops
