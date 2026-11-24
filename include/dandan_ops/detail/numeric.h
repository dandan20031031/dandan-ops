#pragma once

// Numeric conventions shared by every kernel.
//
// Keeping the conversions here is what makes the per-family rounding contracts
// (FP32 accumulate, round at the documented point) comparable across GEMM,
// attention and the small operators.
#include <cstdint>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace dandan_ops {
namespace detail {

template <typename T>
__device__ __forceinline__ T from_float(float value) {
  static_assert(std::is_same<T, half>::value || std::is_same<T, __nv_bfloat16>::value,
                "from_float supports FP16 and BF16");
  if constexpr (std::is_same<T, half>::value) {
    return __float2half_rn(value);
  } else {
    return __float2bfloat16_rn(value);
  }
}

template <typename T>
__device__ __forceinline__ float as_float(T value) {
  static_assert(std::is_same<T, half>::value || std::is_same<T, __nv_bfloat16>::value,
                "as_float supports FP16 and BF16");
  if constexpr (std::is_same<T, half>::value) {
    return __half2float(value);
  } else {
    return __bfloat162float(value);
  }
}

// Pack two FP32 values into one 32-bit pair of the target dtype.
template <typename T>
__device__ __forceinline__ uint32_t pack_pair(float low, float high) {
  static_assert(std::is_same<T, half>::value || std::is_same<T, __nv_bfloat16>::value,
                "pack_pair supports FP16 and BF16");
  if constexpr (std::is_same<T, half>::value) {
    return uint32_t(__half_as_ushort(__float2half_rn(low))) |
           (uint32_t(__half_as_ushort(__float2half_rn(high))) << 16);
  } else {
    return uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(low))) |
           (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(high))) << 16);
  }
}

// Inference epilogue rounding: FP32 accumulator straight to the operand dtype.
template <typename T>
__device__ __forceinline__ T round_output(float value) {
  return from_float<T>(value);
}

}  // namespace detail
}  // namespace dandan_ops
