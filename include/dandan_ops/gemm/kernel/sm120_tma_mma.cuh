#pragma once

#include <cstdint>
#include <type_traits>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <dandan_ops/arch/arch.h>
#include <dandan_ops/arch/barrier.h>
#include <dandan_ops/arch/copy_sm120.cuh>
#include <dandan_ops/arch/mma_sm80.cuh>
#include <dandan_ops/arch/ptx.h>

// Extracted from hgemm_v10_tma.cu; arithmetic and TMA pipeline preserved.
// Inference epilogue rounds FP32 accumulators directly to FP16 or BF16.
// Original SHA256: d5f1860c939cd1ced07be02a66521316fdaf0eedffc52c94c70ad0c1355a4b6a
namespace dandan_tma {

using dandan_ops::arch::cdiv;
using dandan_ops::arch::ldmatrix_x4;
using dandan_ops::arch::mma;

// SM90-only primitives are not declared on other targets, so the name
// injections have to be guarded exactly like the code that uses them.
#if DANDAN_ARCH_HAS_SM90_TMA
using dandan_ops::arch::mbarrier_arrive;
using dandan_ops::arch::mbarrier_expect_tx;
using dandan_ops::arch::mbarrier_init;
using dandan_ops::arch::mbarrier_wait;
using dandan_ops::arch::tma_load_2d;
#endif

// TMA + mbarrier GEMM. Tile shape, launch geometry and the shared-memory
// budget live together, so the launcher cannot disagree with the kernel about
// the box size or the dynamic shared-memory request.
template <typename T, int TBM, int TBN, int TBK, int TWarpM, int TWarpN, int TStages,
          int TSuperM, int TSuperN>
struct Sm120TmaGemm {
  static constexpr int kTileM = TBM;
  static constexpr int kTileN = TBN;
  static constexpr int kTileK = TBK;
  static constexpr int kWarpsM = TWarpM;
  static constexpr int kWarpsN = TWarpN;
  static constexpr int kStages = TStages;
  static constexpr int kSuperM = TSuperM;
  static constexpr int kSuperN = TSuperN;
  static constexpr int kMmaM = 16;
  static constexpr int kMmaN = 8;
  static constexpr int kMmaK = 16;
  static constexpr int kWarpM = kTileM / kWarpsM;
  static constexpr int kWarpN = kTileN / kWarpsN;
  static constexpr int kThreads = kWarpsM * kWarpsN * 32;
  static constexpr int kStageA = kTileM * kTileK * int(sizeof(T));
  static constexpr int kStageB = kTileN * kTileK * int(sizeof(T));
  static constexpr int kBarrierBytes = 2 * kStages * 8;
  // The shared base is rounded up to 1024 bytes, so the request covers the
  // worst-case 1023-byte gap plus the stages and the full/empty mbarriers.
  static constexpr int kSmemBytes =
      ((1023 + kStages * (kStageA + kStageB) + kBarrierBytes + 15) / 16) * 16;

  __device__ static void run(CUtensorMap const& tmap_a, CUtensorMap const& tmap_b, T* c,
                             int M, int N, int K) {
#if DANDAN_ARCH_HAS_SM90_TMA
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;

    constexpr int TWARP_M = kWarpM;
    constexpr int TWARP_N = kWarpN;

    const int grid_m = M / kTileM;
    const int grid_n = N / kTileN;
    constexpr int SB_TILES = kSuperM * kSuperN;
    const int sb_n_count = cdiv(grid_n, kSuperN);
    const int sb_id = blockIdx.x / SB_TILES;
    const int in_id = blockIdx.x % SB_TILES;
    const int sb_m = sb_id / sb_n_count;
    const int sb_n = sb_id % sb_n_count;
    const int bid_m = sb_m * kSuperM + in_id / kSuperN;
    const int bid_n = sb_n * kSuperN + in_id % kSuperN;
    if (bid_m >= grid_m || bid_n >= grid_n) return;
    const int off_m = bid_m * kTileM;
    const int off_n = bid_n * kTileN;

    const int warp_id_m = warp_id / kWarpsN;
    const int warp_id_n = warp_id % kWarpsN;
    c += (off_m + warp_id_m * TWARP_M) * N + (off_n + warp_id_n * TWARP_N);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    const uint32_t raw = dandan_ops::arch::shared_address(smem_raw);
    const uint32_t base = (raw + 1023) & ~uint32_t(1023);
    const uint32_t a0 = base;
    const uint32_t b0 = a0 + kStages * kStageA;
    const uint32_t bar0 = b0 + kStages * kStageB;

    if (tid == 0) {
      for (int s = 0; s < kStages; s++) {
        mbarrier_init(bar0 + s * 8, 1);
        mbarrier_init(bar0 + (kStages + s) * 8, kThreads / 32);
      }
    }
    __syncthreads();

    float acc[TWARP_M / kMmaM][TWARP_N / kMmaN][4] = {};
    uint32_t a_rmem[kTileK / kMmaK][TWARP_M / kMmaM][4];
    uint32_t b_rmem[kTileK / kMmaK][TWARP_N / kMmaN][2];

    const uint32_t a_thr = a0
      + ((warp_id_m * TWARP_M) + (lane_id % 16)) * kTileK * 2
      + (((lane_id / 16) ^ (((warp_id_m * TWARP_M) + (lane_id % 16)) % 8)) * 16);
    const uint32_t b_thr = b0
      + ((warp_id_n * TWARP_N) + (lane_id % 8) + (lane_id / 16) * 8) * kTileK * 2
      + ((((lane_id % 16) / 8) ^ (((warp_id_n * TWARP_N) + (lane_id % 8) +
          (lane_id / 16) * 8) % 8)) * 16);

    const int k_iters = K / kTileK;

    auto issue_tma = [&](int f) {
      const uint32_t s = f % kStages;
      mbarrier_expect_tx(bar0 + s * 8, kStageA + kStageB);
      tma_load_2d(a0 + s * kStageA, &tmap_a, f * kTileK, off_m, bar0 + s * 8);
      tma_load_2d(b0 + s * kStageB, &tmap_b, f * kTileK, off_n, bar0 + s * 8);
    };

    if (tid == 0)
      for (int f = 0; f < (kStages - 1 < k_iters ? kStages - 1 : k_iters); f++)
        issue_tma(f);

    int ph_f[kStages] = {};
    int ph_e[kStages] = {};

    for (int it = 0; it < k_iters; it++) {
      const uint32_t s = it % kStages;

      const int f = it + kStages - 1;
      if (tid == 0 && f < k_iters) {
        if (f >= kStages) {
          const uint32_t se = f % kStages;
          mbarrier_wait(bar0 + (kStages + se) * 8, ph_e[se]);
          ph_e[se] ^= 1;
        }
        issue_tma(f);
      }

      mbarrier_wait(bar0 + s * 8, ph_f[s]);
      ph_f[s] ^= 1;

      for (int k = 0; k < kTileK / kMmaK; k++)
        for (int m_index = 0; m_index < TWARP_M / kMmaM; m_index++) {
          const uint32_t addr = a_thr + s * kStageA + (m_index * kMmaM * kTileK * 2);
          ldmatrix_x4(a_rmem[k][m_index], addr ^ (k * 32));
        }
      for (int k = 0; k < kTileK / kMmaK; k++)
        for (int n_index = 0; n_index < TWARP_N / kMmaN; n_index += 2) {
          const uint32_t addr = b_thr + s * kStageB + (n_index * kMmaN * kTileK * 2);
          uint32_t regs[4];
          ldmatrix_x4(regs, addr ^ (k * 32));
          b_rmem[k][n_index][0] = regs[0];
          b_rmem[k][n_index][1] = regs[1];
          b_rmem[k][n_index + 1][0] = regs[2];
          b_rmem[k][n_index + 1][1] = regs[3];
        }
      for (int k = 0; k < kTileK / kMmaK; k++)
        for (int m_index = 0; m_index < TWARP_M / kMmaM; m_index++)
          for (int n_index = 0; n_index < TWARP_N / kMmaN; n_index++)
            mma<T>(a_rmem[k][m_index], b_rmem[k][n_index], acc[m_index][n_index]);

      if (lane_id == 0)
        mbarrier_arrive(bar0 + (kStages + s) * 8);
    }

    for (int m_index = 0; m_index < TWARP_M / kMmaM; m_index++)
      for (int n_index = 0; n_index < TWARP_N / kMmaN; n_index++) {
        const int row = m_index * kMmaM + (lane_id / 4);
        const int col = n_index * kMmaN + (lane_id % 4) * 2;
        T* p0 = c + row * N + col;
        T* p8 = c + (row + 8) * N + col;
        if constexpr (std::is_same_v<T, half>) {
          *reinterpret_cast<half2*>(p0) = __floats2half2_rn(acc[m_index][n_index][0],
                                                            acc[m_index][n_index][1]);
          *reinterpret_cast<half2*>(p8) = __floats2half2_rn(acc[m_index][n_index][2],
                                                            acc[m_index][n_index][3]);
        } else {
          *reinterpret_cast<__nv_bfloat162*>(p0) =
              __floats2bfloat162_rn(acc[m_index][n_index][0], acc[m_index][n_index][1]);
          *reinterpret_cast<__nv_bfloat162*>(p8) =
              __floats2bfloat162_rn(acc[m_index][n_index][2], acc[m_index][n_index][3]);
        }
      }
#endif  // DANDAN_ARCH_HAS_SM90_TMA
  }
};

}  // namespace dandan_tma
