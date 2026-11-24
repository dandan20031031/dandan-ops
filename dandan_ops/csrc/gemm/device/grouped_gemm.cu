#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <climits>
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
        tiles += (hi - lo + large_m - 1) / large_m;
        tile_offsets[e + 1] = tiles;
    }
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
        int lo = 0, hi = experts;
        while (lo + 1 < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (tile_offsets[mid] <= row_tile) lo = mid;
            else hi = mid;
        }
        const int expert = lo;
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
    auto tile_offsets = at::empty_like(offsets);
    const int tiles_n = (int(n) + BN - 1) / BN;
    prepare_tiles<<<1, 1, 0, stream>>>(offsets.const_data_ptr<int32_t>(),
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
