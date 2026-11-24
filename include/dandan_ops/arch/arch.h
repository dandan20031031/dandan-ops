#pragma once

// Architecture layer, after CUTLASS's cutlass/arch.
//
// This is the only directory that may encode knowledge about which GPU
// instruction set is available. Kernels include these headers and never test
// __CUDA_ARCH__ themselves; family kernel headers never include each other.
namespace dandan_ops {
namespace arch {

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
