#pragma once

// SM80 asynchronous copy primitives (cp.async) shared by the GEMM pipelines.
#include <cstdint>

namespace dandan_ops {
namespace arch {

// 16-byte global-to-shared copy. source_bytes == 0 zero-fills the destination,
// which is how the pipelines mask a tail without forming an out-of-range
// source pointer.
__device__ __forceinline__ void cp_async_16(uint32_t dst_shared, const void* source,
                                            int source_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :
               : "r"(dst_shared), "l"(source), "r"(source_bytes)
               : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_group_1() {
  asm volatile("cp.async.wait_group 1;" ::: "memory");
}

}  // namespace arch
}  // namespace dandan_ops
