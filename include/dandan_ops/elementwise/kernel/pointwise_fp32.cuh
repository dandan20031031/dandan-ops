#pragma once

// FP32 element-wise add; the FP16/BF16 path reuses the low-precision pointwise
// kernels in fused_lowp.cuh.
#include <cstdint>

#include <cuda_runtime.h>

namespace dandan_elementwise {

__global__ void pointwise_add_fp32(const float* x, const float* other, float* output,
                                   int64_t elements) {
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < elements; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    output[index] = x[index] + other[index];
  }
}

__global__ void pointwise_add_vec4_fp32(const float4* x, const float4* other, float4* output,
                                        int64_t vectors) {
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < vectors; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float4 a = x[index];
    const float4 b = other[index];
    output[index] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
  }
}

}  // namespace dandan_elementwise
