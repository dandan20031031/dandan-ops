#pragma once

// SM80 tensor-core primitives: ldmatrix, the 16x8x16 mma.sync shape and the
// 128-byte swizzle used by every cp.async pipeline in this repository.
#include <cstdint>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <dandan_ops/arch/arch.h>

namespace dandan_ops {
namespace arch {

// 128-byte XOR swizzle: row r stores vector v at (v ^ (r & 7)).
__device__ __forceinline__ int swizzle(int row, int vector) {
  return row * 128 + (vector ^ (row & 7)) * 16;
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& low, uint32_t& high,
                                            uint32_t address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(low), "=r"(high)
               : "r"(address));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&reg)[4], uint32_t address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
               : "r"(address));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                            uint32_t& r3, uint32_t address) {
  uint32_t reg[4];
  ldmatrix_x4(reg, address);
  r0 = reg[0];
  r1 = reg[1];
  r2 = reg[2];
  r3 = reg[3];
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&reg)[4], uint32_t address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
               : "r"(address));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                                  uint32_t& r3, uint32_t address) {
  uint32_t reg[4];
  ldmatrix_x4_trans(reg, address);
  r0 = reg[0];
  r1 = reg[1];
  r2 = reg[2];
  r3 = reg[3];
}

// D = A * B + D with FP32 accumulation, row-major A and column-major B
// fragments as produced by ldmatrix.
template <typename T>
__device__ __forceinline__ void mma_m16n8k16(float& d0, float& d1, float& d2, float& d3,
                                             uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
  static_assert(std::is_same<T, half>::value || std::is_same<T, __nv_bfloat16>::value,
                "mma_m16n8k16 supports FP16 and BF16");
  if constexpr (std::is_same<T, half>::value) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
}

// Accumulate one 16x8x16 tile from register fragment arrays.
template <typename T>
__device__ __forceinline__ void mma(const uint32_t* a, const uint32_t* b, float* c) {
  mma_m16n8k16<T>(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b[0], b[1]);
}

}  // namespace arch
}  // namespace dandan_ops
