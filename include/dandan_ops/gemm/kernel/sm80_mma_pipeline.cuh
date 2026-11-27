#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include <dandan_ops/arch/copy_sm80.cuh>
#include <dandan_ops/arch/mma_sm80.cuh>
#include <dandan_ops/arch/ptx.h>
#include <dandan_ops/detail/numeric.h>

// Derived from cuda_code/hgemm/hgemm_v8_sm120_mmasync.cu.
// Retains its 128-byte swizzle, ldmatrix fragment mapping, m16n8k16 MMA,
// FP32 accumulators and two-stage cp.async pipeline. Additions: masked tails,
// small-M tile specializations and FP16/BF16 operands and stores.
namespace dandan_hgemm {

using dandan_ops::arch::cp_async_16;
using dandan_ops::arch::cp_async_commit;
using dandan_ops::arch::cp_async_wait_group_1;
using dandan_ops::arch::ldmatrix_x4;
using dandan_ops::arch::mma;
using dandan_ops::arch::swizzle;
using dandan_ops::detail::from_float;

// Warp split along N: small-M tiles would otherwise leave whole warps idle.
template <int BM>
constexpr int default_warps_n = (BM <= 32) ? 4 : 1;

// Tile shape and launch geometry in one place. The launcher reads the same
// constants, so the thread count and the dynamic shared-memory request cannot
// drift from the kernel that uses them.
template <typename T, int BM, int WARPS_N = default_warps_n<BM>, int BN = 64, int BK = 64,
          int STAGES = 2>
struct Sm80Tile {
  static constexpr int kBlockM = BM;
  static constexpr int kBlockN = BN;
  static constexpr int kBlockK = BK;
  static constexpr int kStages = STAGES;
  static constexpr int kWarpsN = WARPS_N;
  static constexpr int kThreads = (BM / 16) * WARPS_N * 32;
  static constexpr int kStageBytes = (BM + BN) * BK * int(sizeof(T));
  static constexpr int kSmemBytes = STAGES * kStageBytes;
};

template<typename T, int HEIGHT, int THREADS>
__device__ __forceinline__ void load_tile(
    uint32_t dst, const T* src, int rows, int K, int row0, int k0, int tid) {
    for (int index = tid * 8; index < HEIGHT * 64; index += THREADS * 8) {
        const int row = index / 64, col = index % 64;
        const int gr = row0 + row, gk = k0 + col;
        const uint32_t addr = dst + swizzle(row, col / 8);
        if (K % 8 == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
            // cp.async zfill for complete invalid vectors. Do not form an OOB
            // source pointer: the source is unused when source_bytes is zero.
            const bool valid = gr < rows && gk < K;
            const T* ptr = valid ? src + int64_t(gr) * K + gk : src;
            cp_async_16(addr, ptr, valid ? 16 : 0);
        } else {
            T* ptr = reinterpret_cast<T*>(__cvta_shared_to_generic(addr));
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                ptr[j] = (gr < rows && gk + j < K)
                    ? src[int64_t(gr) * K + gk + j] : from_float<T>(0.0f);
        }
    }
}

template<typename T, int BM, int WARPS_N, typename Pipeline>
__device__ __forceinline__ void compute_tile_pipeline(
    T* C, int M, int N, int K, int off_m, int off_n, uint32_t base, Pipeline launch) {
    constexpr int BN = Pipeline::kBlockN, BK = Pipeline::kBlockK;
    constexpr int WM = 16;
    constexpr int WN = BN / WARPS_N;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
    const int warp_m = warp / WARPS_N, warp_n = warp % WARPS_N;
    const uint32_t a_shared = base, b_shared = base + BM * BK * int(sizeof(T));
    const uint32_t a_thread = a_shared + swizzle(warp_m * WM + lane % 16, lane / 16);
    const uint32_t b_thread = b_shared +
        swizzle(warp_n * WN + lane % 8 + (lane / 16) * 8, (lane % 16) / 8);
    float acc[WN / 8][4] = {};
    uint32_t af[BK / 16][4], bf[BK / 16][WN / 8][2];
    const int stages = (K + BK - 1) / BK;

    launch.begin(stages);
    for (int stage = 0; stage < stages; ++stage) {
        launch.advance(stage, stages);
        const uint32_t offset = launch.stage_offset(stage);
        #pragma unroll
        for (int k = 0; k < BK / 16; ++k) {
            ldmatrix_x4(af[k], (a_thread + offset) ^ (k * 32));
            #pragma unroll
            for (int n = 0; n < WN / 8; n += 2) {
                // The original writes four registers through a two-register
                // subarray. Keep its mapping, with explicit bounds here.
                uint32_t regs[4];
                ldmatrix_x4(regs, (b_thread + offset + n * 8 * BK * int(sizeof(T))) ^ (k * 32));
                bf[k][n][0] = regs[0]; bf[k][n][1] = regs[1];
                bf[k][n + 1][0] = regs[2]; bf[k][n + 1][1] = regs[3];
            }
        }
        #pragma unroll
        for (int k = 0; k < BK / 16; ++k)
            #pragma unroll
            for (int n = 0; n < WN / 8; ++n) mma<T>(af[k], bf[k][n], acc[n]);
        launch.finish(stage);
    }
    #pragma unroll
    for (int n = 0; n < WN / 8; ++n) {
        const int row = off_m + warp_m * WM + lane / 4;
        const int col = off_n + warp_n * WN + n * 8 + (lane % 4) * 2;
        if constexpr (Pipeline::kPackedStore) {
            // This path is used only for BF16 and complete, even-width N tiles.
            if (row < M)
                *reinterpret_cast<__nv_bfloat162*>(C + int64_t(row) * N + col) =
                    __floats2bfloat162_rn(acc[n][0], acc[n][1]);
            if (row + 8 < M)
                *reinterpret_cast<__nv_bfloat162*>(C + int64_t(row + 8) * N + col) =
                    __floats2bfloat162_rn(acc[n][2], acc[n][3]);
        } else {
            if (row < M && col < N) C[int64_t(row) * N + col] = from_float<T>(acc[n][0]);
            if (row < M && col + 1 < N) C[int64_t(row) * N + col + 1] = from_float<T>(acc[n][1]);
            if (row + 8 < M && col < N) C[int64_t(row + 8) * N + col] = from_float<T>(acc[n][2]);
            if (row + 8 < M && col + 1 < N) C[int64_t(row + 8) * N + col + 1] = from_float<T>(acc[n][3]);
        }
    }
}

template<typename T, int BM, int WARPS_N = default_warps_n<BM>>
struct AsyncTilePipeline {
    using Tile = Sm80Tile<T, BM, WARPS_N>;
    static constexpr int kBlockN = Tile::kBlockN;
    static constexpr int kBlockK = Tile::kBlockK;
    static constexpr int kStages = Tile::kStages;
    static constexpr bool kPackedStore = false;
    static constexpr int kStageBytes = Tile::kStageBytes;
    static constexpr int threads = Tile::kThreads;
    const T* a;
    const T* b;
    int m, n, k, off_m, off_n;
    uint32_t base;

    __device__ __forceinline__ uint32_t stage_offset(int stage) const {
        return (stage % kStages) * kStageBytes;
    }

    __device__ __forceinline__ void load(int stage) const {
        const uint32_t offset = base + stage_offset(stage);
        load_tile<T, BM, threads>(offset, a, m, k, off_m, stage * kBlockK, threadIdx.x);
        load_tile<T, kBlockN, threads>(
            offset + BM * kBlockK * int(sizeof(T)), b, n, k, off_n, stage * kBlockK, threadIdx.x);
        cp_async_commit();
    }

    __device__ __forceinline__ void begin(int) const { load(0); }

    __device__ __forceinline__ void advance(int stage, int stages) const {
        if (stage + 1 < stages) load(stage + 1);
        else cp_async_commit();
        cp_async_wait_group_1();
        __syncthreads();
    }

    __device__ __forceinline__ void finish(int) const { __syncthreads(); }
};

template<typename T, int BM, int WARPS_N = default_warps_n<BM>>
__device__ __forceinline__ void compute_tile(
    const T* A, const T* B, T* C, int M, int N, int K, int off_m, int off_n, uint32_t base) {
    compute_tile_pipeline<T, BM, WARPS_N>(
        C, M, N, K, off_m, off_n, base,
        AsyncTilePipeline<T, BM, WARPS_N>{A, B, M, N, K, off_m, off_n, base});
}

template<typename T, int BM>
__global__ __launch_bounds__(Sm80Tile<T, BM>::kThreads)
void pipeline_kernel(const T* a, const T* b, T* c, int m, int n, int k) {
    constexpr int BN = Sm80Tile<T, BM>::kBlockN;
    extern __shared__ __align__(16) unsigned char smem[];
    const int tiles_n = (n + BN - 1) / BN;
    compute_tile<T, BM>(a, b, c, m, n, k,
        (blockIdx.x / tiles_n) * BM, (blockIdx.x % tiles_n) * BN,
        dandan_ops::arch::shared_address(smem));
}

// --- Fused W4A16 GEMM: dequantize the B tile into swizzled smem, then mma ---
// Reuses compute_tile_pipeline; only the B load differs (INT4 -> BF16 in smem),
// avoiding the global dequant round-trip of the separate dequant+GEMM path.
template<typename T, int BN, int BK, int THREADS>
__device__ __forceinline__ void load_tile_w4a16(
    uint32_t dst, const int32_t* packed, const float* scales, const int32_t* zeros,
    int N, int K, int groups, int group_size, int off_n, int k0, int tid) {
    const int k_words = K >> 3;
    for (int index = tid * 8; index < BN * BK; index += THREADS * 8) {
        const int row = index / BK, col = index % BK;
        const int gn = off_n + row, gk = k0 + col;
        const uint32_t addr = dst + swizzle(row, col / 8);
        T* ptr = reinterpret_cast<T*>(__cvta_shared_to_generic(addr));
        if (gn < N && gk < K) {
            const int32_t word = packed[int64_t(gn) * k_words + (gk >> 3)];
            const int grp = gk / group_size;
            const float s = scales[int64_t(gn) * groups + grp];
            const float z = static_cast<float>(zeros[int64_t(gn) * groups + grp]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int k = gk + j;
                ptr[j] = k < K ? from_float<T>((static_cast<float>((word >> (4 * j)) & 0xF) - z) * s)
                               : from_float<T>(0.0f);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) ptr[j] = from_float<T>(0.0f);
        }
    }
}

template<typename T, int BM, int WARPS_N = default_warps_n<BM>>
struct W4A16Pipeline {
    using Tile = Sm80Tile<T, BM, WARPS_N>;
    static constexpr int kBlockN = Tile::kBlockN;
    static constexpr int kBlockK = Tile::kBlockK;
    static constexpr int kStages = Tile::kStages;
    static constexpr bool kPackedStore = false;
    static constexpr int kStageBytes = Tile::kStageBytes;
    static constexpr int threads = Tile::kThreads;
    const T* a;
    const int32_t* packed;
    const float* scales;
    const int32_t* zeros;
    int m, n, k, groups, group_size, off_m, off_n;
    uint32_t base;

    __device__ __forceinline__ uint32_t stage_offset(int stage) const {
        return (stage % kStages) * kStageBytes;
    }
    __device__ __forceinline__ void load(int stage) const {
        const uint32_t offset = base + stage_offset(stage);
        load_tile<T, BM, threads>(offset, a, m, k, off_m, stage * kBlockK, threadIdx.x);
        load_tile_w4a16<T, kBlockN, kBlockK, threads>(
            offset + BM * kBlockK * int(sizeof(T)), packed, scales, zeros,
            n, k, groups, group_size, off_n, stage * kBlockK, threadIdx.x);
        cp_async_commit();
    }
    __device__ __forceinline__ void begin(int) const { load(0); }
    __device__ __forceinline__ void advance(int stage, int stages) const {
        if (stage + 1 < stages) load(stage + 1);
        else cp_async_commit();
        cp_async_wait_group_1();
        __syncthreads();
    }
    __device__ __forceinline__ void finish(int) const { __syncthreads(); }
};

template<typename T, int BM, int WARPS_N = default_warps_n<BM>>
__global__ __launch_bounds__(Sm80Tile<T, BM, WARPS_N>::kThreads)
void w4a16_gemm_kernel(const T* a, const int32_t* packed, const float* scales, const int32_t* zeros,
                       T* c, int m, int n, int k, int groups, int group_size) {
    constexpr int BN = Sm80Tile<T, BM, WARPS_N>::kBlockN;
    extern __shared__ __align__(16) unsigned char smem[];
    const int tiles_n = (n + BN - 1) / BN;
    const int off_m = (blockIdx.x / tiles_n) * BM;
    const int off_n = (blockIdx.x % tiles_n) * BN;
    const uint32_t base = dandan_ops::arch::shared_address(smem);
    compute_tile_pipeline<T, BM, WARPS_N>(
        c, m, n, k, off_m, off_n, base,
        W4A16Pipeline<T, BM, WARPS_N>{a, packed, scales, zeros, m, n, k, groups, group_size, off_m, off_n, base});
}

} // namespace dandan_hgemm
