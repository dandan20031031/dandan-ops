#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace dandan_ops {
namespace arch {

// Generic shared-memory address for inline PTX operands.
__device__ __forceinline__ uint32_t shared_address(const void* pointer) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

}  // namespace arch
}  // namespace dandan_ops
