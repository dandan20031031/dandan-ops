#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <climits>
#include <dandan_ops/arch/barrier.h>
#include <dandan_ops/arch/copy_sm120.cuh>
#include <dandan_ops/gemm/kernel/sm80_mma_pipeline.cuh>

namespace {
using LargeTile = dandan_hgemm::Sm80Tile<__nv_bfloat16, 32, 2>;
using SmallTile = dandan_hgemm::Sm80Tile<__nv_bfloat16, 16, 4>;

constexpr int small_m = SmallTile::kBlockM;
constexpr int large_m = LargeTile::kBlockM;
constexpr int BN = LargeTile::kBlockN;
constexpr int BK = LargeTile::kBlockK;
constexpr int threads = LargeTile::kThreads;
constexpr int shared_bytes = LargeTile::kSmemBytes;
static_assert(SmallTile::kSmemBytes <= LargeTile::kSmemBytes,
              "the small-M tile must fit the large-M shared-memory allocation");

template<int TileM>
__global__ void prepare_tiles(const int32_t* offsets, int32_t* tile_offsets,
                              int experts, int rows) {
    // N is shared by all experts, so scan only the number of row tiles.
    const bool endpoints_valid = offsets[0] == 0 && offsets[experts] == rows;
    CUDA_KERNEL_ASSERT(endpoints_valid && "expert offsets must start at 0 and end at T");
    if (!endpoints_valid) {
        tile_offsets[experts] = 0;
        return;
    }

    int tiles = 0;
    tile_offsets[0] = 0;
    for (int e = 0; e < experts; ++e) {
        const int lo = offsets[e], hi = offsets[e + 1];
        const bool interval_valid = lo <= hi && hi <= rows;
        CUDA_KERNEL_ASSERT(interval_valid && "expert offsets must be nondecreasing and in range");
        if (!interval_valid) {
            tile_offsets[experts] = 0;
            return;
        }
        tiles += (hi - lo + TileM - 1) / TileM;
        tile_offsets[e + 1] = tiles;
    }
}

__device__ __forceinline__ int find_expert(const int32_t* tile_offsets, int experts, int row_tile) {
    int lo = 0, hi = experts;
    while (lo + 1 < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (tile_offsets[mid] <= row_tile) lo = mid;
        else hi = mid;
    }
    return lo;
}

__global__ __launch_bounds__(threads)
void grouped_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
                    const int32_t* offsets, const int32_t* tile_offsets,
                    int experts, int n, int k, int tiles_n) {
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t base = dandan_ops::arch::shared_address(smem);
    // Validation bounds total_tiles to INT_MAX, leaving room for the final stride.
    const unsigned int total_tiles = tile_offsets[experts] * tiles_n;
    for (unsigned int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int row_tile = int(tile / tiles_n);
        const int col = int(tile % tiles_n) * BN;
        const int expert = find_expert(tile_offsets, experts, row_tile);
        const int row = offsets[expert];
        const int rows = offsets[expert + 1] - row;
        const int local_row = (row_tile - tile_offsets[expert]) * large_m;
        const auto* x_expert = x + int64_t(row) * k;
        const auto* w_expert = w + int64_t(expert) * n * k;
        auto* y_expert = y + int64_t(row) * n;
        if (rows - local_row <= small_m) {
            dandan_hgemm::compute_tile<__nv_bfloat16, small_m, SmallTile::kWarpsN>(
                x_expert, w_expert, y_expert, rows, n, k, local_row, col, base);
        } else {
            dandan_hgemm::compute_tile<__nv_bfloat16, large_m, LargeTile::kWarpsN>(
                x_expert, w_expert, y_expert, rows, n, k, local_row, col, base);
        }
        // compute_tile's final barrier finishes all shared-memory reads before reuse.
    }
}

#if DANDAN_ARCH_HAS_SM90_TMA
template<int BM, int TileN, int Stages, int Consumers>
struct TmaTilePipeline {
    static constexpr int kBlockN = TileN;
    static constexpr int kBlockK = BK;
    static constexpr bool kPackedStore = true;
    static constexpr int kStageBytes = (BM + TileN) * BK * sizeof(__nv_bfloat16);
    static constexpr int a_bytes = BM * BK * sizeof(__nv_bfloat16);
    const CUtensorMap* a;
    const CUtensorMap* b;
    int row, col;
    uint32_t base;
    int first_stage;

    __device__ __forceinline__ uint32_t barrier(int slot) const {
        return base + Stages * kStageBytes + slot * sizeof(uint64_t);
    }

    __device__ __forceinline__ uint32_t stage_offset(int stage) const {
        return ((first_stage + stage) % Stages) * kStageBytes;
    }

    __device__ __forceinline__ void issue(int stage) const {
        const int slot = (first_stage + stage) % Stages;
        const uint32_t dst = base + stage_offset(stage);
        dandan_ops::arch::mbarrier_expect_tx(barrier(slot), kStageBytes);
        dandan_ops::arch::tma_load_2d(dst, a, stage * BK, row, barrier(slot));
        dandan_ops::arch::tma_load_2d(dst + a_bytes, b, stage * BK, col, barrier(slot));
    }

    __device__ __forceinline__ void prepare() const {
        if (threadIdx.x == Consumers) {
            for (int slot = 0; slot < Stages; ++slot) {
                dandan_ops::arch::mbarrier_init(barrier(slot), 1);
                dandan_ops::arch::mbarrier_init(barrier(Stages + slot), Consumers / 32);
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
    }

    __device__ __forceinline__ void produce(int stages, bool has_previous_tile) const {
        if (threadIdx.x != Consumers) return;
        for (int stage = 0; stage < stages; ++stage) {
            const int phase = first_stage + stage;
            if (has_previous_tile || stage >= Stages)
                dandan_ops::arch::mbarrier_wait(
                    barrier(Stages + phase % Stages), 1 ^ ((phase / Stages) & 1));
            issue(stage);
        }
    }

    __device__ __forceinline__ void begin(int) const {}

    __device__ __forceinline__ void advance(int stage, int) const {
        const int phase = first_stage + stage;
        dandan_ops::arch::mbarrier_wait(barrier(phase % Stages), (phase / Stages) & 1);
    }

    __device__ __forceinline__ void finish(int stage) const {
        __syncwarp();
        if (threadIdx.x % 32 == 0)
            dandan_ops::arch::mbarrier_arrive(barrier(Stages + (first_stage + stage) % Stages));
    }
};
#endif

template<int BM, int TileN, int WarpsN, int Stages>
__global__ __launch_bounds__((BM / 16 * WarpsN + 1) * 32)
void grouped_tma_kernel(const __grid_constant__ CUtensorMap map_a,
                        const __grid_constant__ CUtensorMap map_b, __nv_bfloat16* y,
                        const int32_t* offsets, const int32_t* tile_offsets,
                        int experts, int n, int k, int tiles_n) {
#if DANDAN_ARCH_HAS_SM90_TMA
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t base = (dandan_ops::arch::shared_address(smem) + 1023u) & ~1023u;
    const unsigned int total_tiles = tile_offsets[experts] * tiles_n;
    if (blockIdx.x >= total_tiles) return;
    constexpr int consumers = BM / 16 * WarpsN * 32;
    const int stages = k / BK;
    TmaTilePipeline<BM, TileN, Stages, consumers> pipeline{&map_a, &map_b, 0, 0, base, 0};
    pipeline.prepare();
    for (unsigned int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int row_tile = int(tile / tiles_n);
        const int col = int(tile % tiles_n) * TileN;
        const int lo = find_expert(tile_offsets, experts, row_tile);
        const int row = offsets[lo] + (row_tile - tile_offsets[lo]) * BM;
        const int rows = offsets[lo + 1] - row;
        // A rows past this expert may be read by TMA, but each output row is
        // independent and the epilogue writes only rows owned by this expert.
        pipeline.row = row;
        pipeline.col = lo * n + col;
        if (threadIdx.x < consumers)
            dandan_hgemm::compute_tile_pipeline<__nv_bfloat16, BM, WarpsN>(
                y + int64_t(row) * n, rows, n, k, 0, col, base, pipeline);
        else
            pipeline.produce(stages, tile != blockIdx.x);
        pipeline.first_stage = (pipeline.first_stage + stages) % (2 * Stages);
    }
#endif
}

constexpr int tma_n = 128;
constexpr int tma_warps_n = 2;
constexpr int tma_stages = 2;

void encode_map(CUtensorMap& map, const at::Tensor& tensor, int rows, int k, int box_rows) {
    const auto status = dandan_ops::arch::encode_tma_2d_128b(
        &map, tensor.const_data_ptr(), rows, k, box_rows, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16);
    TORCH_CHECK(status == CUDA_SUCCESS, "grouped GEMM tensor map encoding failed: ", int(status));
}

void launch_tma(const at::Tensor& x, const at::Tensor& w, at::Tensor& y,
                const at::Tensor& offsets, int sm_count, cudaStream_t stream) {
    constexpr int threads_per_block = (large_m / 16 * tma_warps_n + 1) * 32;
    constexpr int shared = 1024 + tma_stages * ((large_m + tma_n) * BK * sizeof(__nv_bfloat16) + 2 * sizeof(uint64_t));
    const int m = int(x.size(0)), n = int(w.size(1)), k = int(x.size(1)), experts = int(w.size(0));
    const int tiles_n = n / tma_n;
    alignas(64) CUtensorMap map_a, map_b;
    encode_map(map_a, x, m, k, large_m);
    encode_map(map_b, w, experts * n, k, tma_n);
    auto tile_offsets = at::empty_like(offsets);
    prepare_tiles<large_m><<<1, 1, 0, stream>>>(offsets.const_data_ptr<int32_t>(),
        tile_offsets.mutable_data_ptr<int32_t>(), experts, m);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int64_t bound = (int64_t(m) + (large_m - 1) * int64_t(std::min(m, experts))) / large_m;
    const int blocks = std::min<int64_t>(sm_count * 2, bound * tiles_n);
    auto kernel = grouped_tma_kernel<large_m, tma_n, tma_warps_n, tma_stages>;
    static_assert(shared <= 48 * 1024, "TMA tile must fit default dynamic shared memory");
    kernel<<<blocks, threads_per_block, shared, stream>>>(map_a, map_b,
        static_cast<__nv_bfloat16*>(y.mutable_data_ptr()), offsets.const_data_ptr<int32_t>(),
        tile_offsets.const_data_ptr<int32_t>(), experts, n, k, tiles_n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor grouped_gemm(const at::Tensor& x, const at::Tensor& w, const at::Tensor& offsets) {
    TORCH_CHECK(x.is_cuda() && x.device() == w.device() && x.device() == offsets.device(),
                "grouped_gemm expects all tensors on the same CUDA device");
    TORCH_CHECK(x.dim() == 2 && w.dim() == 3 && x.size(1) == w.size(2),
                "grouped_gemm expects x=[T,K] and weight=[E,N,K]");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16,
                "grouped_gemm expects BF16 x and weight");
    const int64_t rows = x.size(0), experts = w.size(0), n = w.size(1), k = w.size(2);
    TORCH_CHECK(experts > 0 && experts < INT_MAX && n > 0 && n <= INT_MAX - BN &&
                k > 0 && k <= INT_MAX - BK && rows <= INT_MAX - large_m &&
                rows * n <= INT_MAX, "invalid grouped_gemm dimensions");
    TORCH_CHECK(offsets.dim() == 1 && offsets.numel() == experts + 1 &&
                offsets.scalar_type() == at::kInt, "expert_offsets must be int32 [E+1]");
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && offsets.is_contiguous(),
                "grouped_gemm expects contiguous tensors");

    const c10::cuda::CUDAGuard guard(x.device());
    int major, sm_count;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, x.get_device()));
    TORCH_CHECK(major >= 8, "grouped_gemm requires SM80 or newer");
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, x.get_device()));
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto out = at::empty({rows, n}, x.options());
    // Local SM120 measurements favor TMA for cache-resident weights and enough
    // routed rows to amortize the wide tile. Other shapes keep the masked path.
    if (major == 12 && rows >= 64 * experts && k >= 1024 && k % BK == 0 &&
            n % tma_n == 0 && experts * n <= INT_MAX &&
            (rows / large_m) * (n / tma_n) >= 2 * sm_count &&
            uintptr_t(x.const_data_ptr()) % 16 == 0 &&
            uintptr_t(w.const_data_ptr()) % 16 == 0) {
        int minor, l2_bytes;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, x.get_device()));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, x.get_device()));
        if (minor == 0 && w.nbytes() <= size_t(l2_bytes)) {
            launch_tma(x, w, out, offsets, sm_count, stream);
            return out;
        }
    }
    auto tile_offsets = at::empty_like(offsets);
    const int tiles_n = (int(n) + BN - 1) / BN;
    prepare_tiles<large_m><<<1, 1, 0, stream>>>(offsets.const_data_ptr<int32_t>(),
        tile_offsets.mutable_data_ptr<int32_t>(), int(experts), int(rows));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (rows == 0) return out;

    // Each nonempty expert contributes at most large_m-1 padding rows.
    const int64_t active_bound = std::min(rows, experts);
    const int64_t row_tile_bound = std::min(rows, (rows + (large_m - 1) * active_bound) / large_m);
    const int blocks = std::min<int64_t>(sm_count * 4, row_tile_bound * tiles_n);
    grouped_kernel<<<blocks, threads, shared_bytes, stream>>>(
        static_cast<const __nv_bfloat16*>(x.const_data_ptr()),
        static_cast<const __nv_bfloat16*>(w.const_data_ptr()),
        static_cast<__nv_bfloat16*>(out.mutable_data_ptr()), offsets.const_data_ptr<int32_t>(),
        tile_offsets.const_data_ptr<int32_t>(), int(experts), int(n), int(k), tiles_n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
} // namespace

TORCH_LIBRARY_FRAGMENT(dandan_ops, m) {
    m.def("grouped_gemm(Tensor x, Tensor weight, Tensor expert_offsets) -> Tensor");
}
TORCH_LIBRARY_IMPL(dandan_ops, CUDA, m) {
    m.impl("grouped_gemm", &grouped_gemm);
}
