#pragma once

// SM90 mbarrier primitives used by the TMA pipeline.
#include <cstdint>

#include <dandan_ops/arch/arch.h>

namespace dandan_ops {
namespace arch {

#if DANDAN_ARCH_HAS_SM90_TMA

__device__ __forceinline__ void mbarrier_init(uint32_t barrier, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(barrier), "r"(count));
}

__device__ __forceinline__ void mbarrier_arrive(uint32_t barrier) {
  asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared::cta.b64 st, [%0];\n\t}"
               :
               : "r"(barrier)
               : "memory");
}

__device__ __forceinline__ void mbarrier_expect_tx(uint32_t barrier, int bytes) {
  asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n\t}"
               :
               : "r"(barrier), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbarrier_wait(uint32_t barrier, int phase) {
  asm volatile("{\n\t.reg .pred p;\n"
               "WAIT_%=:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
               "@!p bra WAIT_%=;\n\t}"
               :
               : "r"(barrier), "r"(phase)
               : "memory");
}

#endif  // DANDAN_ARCH_HAS_SM90_TMA

}  // namespace arch
}  // namespace dandan_ops
