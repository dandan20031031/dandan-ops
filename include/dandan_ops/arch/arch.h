#pragma once

// Architecture layer, after CUTLASS's cutlass/arch.
//
// This is the only directory that may encode knowledge about which GPU
// instruction set is available. Kernels include these headers and never test
// __CUDA_ARCH__ themselves; family kernel headers never include each other.
#include <cstdint>

namespace dandan_ops {
namespace arch {

// Architecture tags. Select one at compile time instead of branching on a
// runtime device attribute inside a kernel.
struct Sm80 {
  static constexpr int kSm = 80;
};
struct Sm90 {
  static constexpr int kSm = 90;
};
struct Sm120 {
  static constexpr int kSm = 120;
};

// __CUDA_ARCH__ for the current compilation pass, 0 while compiling host code.
struct DeviceArch {
#if defined(__CUDA_ARCH__)
  static constexpr int value = __CUDA_ARCH__;
#else
  static constexpr int value = 0;
#endif
};

// Whole-function guard for instructions that ptxas only accepts on SM90+.
// A branch is not enough: every inline-asm statement that reaches ptxas must
// belong to the target architecture.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define DANDAN_ARCH_HAS_SM90_TMA 1
#else
#define DANDAN_ARCH_HAS_SM90_TMA 0
#endif

constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }

}  // namespace arch
}  // namespace dandan_ops
