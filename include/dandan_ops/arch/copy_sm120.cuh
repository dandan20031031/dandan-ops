#pragma once

// SM90+ TMA support: the host-side tensor map and the device bulk copy.
//
// The descriptor helper is deliberately architecture-agnostic on the host: it
// is only the 128-byte-swizzled 2D encoding the current kernels use, in one
// place instead of copy-pasted into every launcher.
#include <cstdint>

#include <cuda.h>
#include <cuda_runtime.h>

#include <dandan_ops/arch/arch.h>

namespace dandan_ops {
namespace arch {

// Describe a contiguous row-major [rows, cols] operand of 16-bit elements with
// a 64-column, 128-byte-swizzled box. Returns the driver result for the caller
// to report with its own error convention.
inline CUresult encode_tma_2d_128b(CUtensorMap* map, const void* base, int rows, int cols,
                                   int box_rows, CUtensorMapDataType dtype) {
  cuuint64_t dims[2] = {cuuint64_t(cols), cuuint64_t(rows)};
  cuuint64_t strides[1] = {cuuint64_t(cols) * 2};
  cuuint32_t box[2] = {64, cuuint32_t(box_rows)};
  cuuint32_t element[2] = {1, 1};
  return cuTensorMapEncodeTiled(map, dtype, 2, const_cast<void*>(base), dims, strides, box,
                                element, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

#if DANDAN_ARCH_HAS_SM90_TMA

__device__ __forceinline__ void tma_load_2d(uint32_t dst_shared, const CUtensorMap* map, int x,
                                            int y, uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%2, %3}], [%4];"
               :
               : "r"(dst_shared), "l"((unsigned long long)map), "r"(x), "r"(y), "r"(barrier)
               : "memory");
}

#endif  // DANDAN_ARCH_HAS_SM90_TMA

}  // namespace arch
}  // namespace dandan_ops
