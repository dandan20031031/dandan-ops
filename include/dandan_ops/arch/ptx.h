#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace dandan_ops {
namespace arch {

// Generic shared-memory address for inline PTX operands.
__device__ __forceinline__ uint32_t shared_address(const void* pointer) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

// Device-side contract check. The host validates shapes and dtypes; values that
// only exist on the device (token ids, slots, offsets) are checked here so a
// violation becomes a launch error instead of a silent out-of-range access.
__device__ __forceinline__ void kernel_assert(bool condition) {
  if (!condition) {
    __trap();
  }
}

}  // namespace arch
}  // namespace dandan_ops
