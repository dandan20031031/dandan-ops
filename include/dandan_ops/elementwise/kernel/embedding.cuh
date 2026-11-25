#pragma once

// Row gather used by token embedding lookups: out[t, :] = weight[ids[t], :].
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <dandan_ops/arch/ptx.h>

namespace dandan_ops {
namespace data {

template <typename T>
__global__ void embedding_kernel(const T* weight, const int64_t* ids, T* out, int64_t rows,
                                 int dim) {
  const int64_t id = ids[blockIdx.x];
  dandan_ops::arch::kernel_assert(id >= 0 && id < rows);
  const T* src = weight + id * dim;
  T* dst = out + int64_t(blockIdx.x) * dim;
  constexpr int kVector = 16 / int(sizeof(T));
  // int4 requires both the row stride and the base pointer to be 16-byte
  // aligned; a row width such as 70 FP16 values is not.
  const bool aligned_rows = (dim * int(sizeof(T))) % 16 == 0;
  const int vector_end = aligned_rows ? dim - dim % kVector : 0;
  for (int i = int(threadIdx.x) * kVector; i < vector_end; i += blockDim.x * kVector) {
    *reinterpret_cast<int4*>(dst + i) = *reinterpret_cast<const int4*>(src + i);
  }
  for (int i = vector_end + int(threadIdx.x); i < dim; i += blockDim.x) {
    dst[i] = src[i];
  }
}

}  // namespace data
}  // namespace dandan_ops
