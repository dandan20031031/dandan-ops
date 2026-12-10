// W4A16 GEMV / dequant launchers. Validate, guard, stream, launch; no __global__.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <dandan_ops/gemm/kernel/w4a16.cuh>
#include <dandan_ops/gemm/kernel/sm80_mma_pipeline.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>

namespace {
using dandan_w4a16::W4A16_WARPS;
using dandan_w4a16::W4A16_MAX_M;
using dandan_w4a16::w4a16_gemv_block;
using dandan_w4a16::w4a16_dequant_kernel;
using dandan_w4a16::grouped_w4a16_gemv_kernel;

void check_w4a16(const at::Tensor& packed, const at::Tensor& scales, const at::Tensor& zeros,
                 int64_t K, int64_t group_size) {
    TORCH_CHECK(packed.is_cuda() && packed.is_contiguous() && packed.dim() == 2
                && packed.scalar_type() == at::kInt, "packed must be [N,K/8] int32 CUDA");
    TORCH_CHECK(scales.is_cuda() && scales.is_contiguous() && scales.dim() == 2
                && scales.scalar_type() == at::kFloat, "scales must be [N,K/g] FP32 CUDA");
    TORCH_CHECK(zeros.is_cuda() && zeros.is_contiguous() && zeros.dim() == 2
                && zeros.scalar_type() == at::kInt, "zeros must be [N,K/g] int32 CUDA");
    TORCH_CHECK(group_size > 0 && group_size % 8 == 0, "group_size must be a positive multiple of 8");
    TORCH_CHECK(K > 0 && K <= INT_MAX, "invalid K");
    const int64_t N = packed.size(0);
    const int64_t groups = (K + group_size - 1) / group_size;
    TORCH_CHECK(packed.size(1) == (K + 7) / 8, "packed K/8 mismatch");
    TORCH_CHECK(scales.sizes() == at::IntArrayRef({N, groups})
                && zeros.sizes() == at::IntArrayRef({N, groups}), "scales/zeros shape mismatch");
    TORCH_CHECK(packed.device() == scales.device() && packed.device() == zeros.device(),
                "W4A16 tensors must share a device");
    TORCH_CHECK(!c10::GradMode::is_enabled() || !packed.requires_grad(), "W4A16 is inference-only");
}

template <typename scalar_t, int M>
void launch_gemv(const at::Tensor& x, const at::Tensor& packed, const at::Tensor& scales,
                 const at::Tensor& zeros, at::Tensor& y, int N, int K, int groups, int g,
                 cudaStream_t stream) {
    auto kernel = w4a16_gemv_block<scalar_t, M>;
    kernel<<<N, 256, 0, stream>>>(
        x.data_ptr<scalar_t>(), packed.data_ptr<int32_t>(), scales.data_ptr<float>(),
        zeros.data_ptr<int32_t>(), y.data_ptr<scalar_t>(), N, K, groups, g);
}

template <typename scalar_t>
void dispatch_gemv(const at::Tensor& x, const at::Tensor& packed, const at::Tensor& scales,
                   const at::Tensor& zeros, at::Tensor& y, int M, int N, int K, int groups, int g,
                   cudaStream_t stream) {
#define GEMV_CASE(M) case M: launch_gemv<scalar_t, M>(x, packed, scales, zeros, y, N, K, groups, g, stream); break;
    switch (M) {
        GEMV_CASE(1) GEMV_CASE(2) GEMV_CASE(3) GEMV_CASE(4)
        GEMV_CASE(5) GEMV_CASE(6) GEMV_CASE(7) GEMV_CASE(8)
        default: TORCH_CHECK(false, "w4a16_gemv M must be 1..8");
    }
#undef GEMV_CASE
}

at::Tensor w4a16_gemv(const at::Tensor& x, const at::Tensor& packed, const at::Tensor& scales,
                      const at::Tensor& zeros, int64_t group_size) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2, "x must be [M,K] CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16, "x must be FP16/BF16");
    const int64_t M = x.size(0), K = x.size(1), N = packed.size(0);
    TORCH_CHECK(M <= W4A16_MAX_M, "w4a16_gemv supports M <= 8");
    check_w4a16(packed, scales, zeros, K, group_size);
    TORCH_CHECK(x.device() == packed.device(), "x and weights must share a device");
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = at::empty({M, N}, x.options());
    if (M == 0 || N == 0) return y;
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const int groups = static_cast<int>((K + group_size - 1) / group_size);
    if (x.scalar_type() == at::kHalf)
        dispatch_gemv<at::Half>(x, packed, scales, zeros, y, static_cast<int>(M), static_cast<int>(N),
                                static_cast<int>(K), groups, static_cast<int>(group_size), stream);
    else
        dispatch_gemv<at::BFloat16>(x, packed, scales, zeros, y, static_cast<int>(M), static_cast<int>(N),
                                    static_cast<int>(K), groups, static_cast<int>(group_size), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

at::Tensor w4a16_dequant(const at::Tensor& packed, const at::Tensor& scales, const at::Tensor& zeros,
                         int64_t original_k, int64_t group_size) {
    check_w4a16(packed, scales, zeros, original_k, group_size);
    const int64_t N = packed.size(0), K = original_k;
    const c10::cuda::CUDAGuard guard(packed.device());
    auto out = at::empty({N, K}, packed.options().dtype(at::kBFloat16));
    if (N == 0 || K == 0) return out;
    auto stream = c10::cuda::getCurrentCUDAStream(packed.get_device()).stream();
    const int64_t total = N * K;
    const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 65535));
    const int groups = static_cast<int>((K + group_size - 1) / group_size);
    w4a16_dequant_kernel<at::BFloat16><<<blocks, 256, 0, stream>>>(
        packed.data_ptr<int32_t>(), scales.data_ptr<float>(), zeros.data_ptr<int32_t>(),
        out.data_ptr<at::BFloat16>(), static_cast<int>(N), static_cast<int>(K), groups,
        static_cast<int>(group_size));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor grouped_w4a16_gemv(const at::Tensor& x, const at::Tensor& packed_cache,
                              const at::Tensor& scales, const at::Tensor& zeros,
                              const at::Tensor& offsets, const at::Tensor& slot_map, int64_t group_size) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2, "x must be [T,K] CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16, "x must be FP16/BF16");
    TORCH_CHECK(packed_cache.is_cuda() && packed_cache.is_contiguous() && packed_cache.dim() == 3
                && packed_cache.scalar_type() == at::kInt, "packed_cache must be [S,N,K/8] int32 CUDA");
    TORCH_CHECK(scales.is_cuda() && scales.is_contiguous() && scales.dim() == 3
                && scales.scalar_type() == at::kFloat, "scales must be [S,N,K/g] FP32 CUDA");
    TORCH_CHECK(zeros.is_cuda() && zeros.is_contiguous() && zeros.dim() == 3
                && zeros.scalar_type() == at::kInt, "zeros must be [S,N,K/g] int32 CUDA");
    TORCH_CHECK(offsets.is_cuda() && offsets.is_contiguous() && offsets.dim() == 1
                && offsets.scalar_type() == at::kInt, "offsets must be [E+1] int32 CUDA");
    TORCH_CHECK(slot_map.is_cuda() && slot_map.is_contiguous() && slot_map.dim() == 1
                && slot_map.scalar_type() == at::kInt, "slot_map must be [E] int32 CUDA");
    TORCH_CHECK(group_size > 0 && group_size % 8 == 0, "group_size must be a positive multiple of 8");
    const int64_t T = x.size(0), K = x.size(1), S = packed_cache.size(0), N = packed_cache.size(1);
    const int64_t E = offsets.numel() - 1;
    TORCH_CHECK(E >= 1 && slot_map.numel() == E, "offsets/slot_map expert count mismatch");
    const int64_t groups = (K + group_size - 1) / group_size;
    TORCH_CHECK(packed_cache.size(2) == (K + 7) / 8, "packed_cache K/8 mismatch");
    TORCH_CHECK(scales.sizes() == at::IntArrayRef({S, N, groups})
                && zeros.sizes() == at::IntArrayRef({S, N, groups}), "scales/zeros shape mismatch");
    TORCH_CHECK(T * N <= INT_MAX && T * K <= INT_MAX, "grouped W4A16 index range exceeded");
    TORCH_CHECK(!c10::GradMode::is_enabled() || !x.requires_grad(), "grouped W4A16 is inference-only");
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = at::empty({T, N}, x.options());
    if (T == 0 || N == 0) return y;
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    auto row_slot = at::empty({T}, x.options().dtype(at::kInt));
    const int rs_blocks = static_cast<int>(std::min<int64_t>((T + 255) / 256, 65535));
    dandan_w4a16::w4a16_row_slot_kernel<<<rs_blocks, 256, 0, stream>>>(
        offsets.const_data_ptr<int32_t>(), slot_map.const_data_ptr<int32_t>(),
        row_slot.mutable_data_ptr<int32_t>(), static_cast<int>(T), static_cast<int>(E), static_cast<int>(S));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int64_t total = T * N;
    const int blocks = static_cast<int>(std::min<int64_t>((total + W4A16_WARPS - 1) / W4A16_WARPS, 65535));
    const int g = static_cast<int>(groups), gs = static_cast<int>(group_size);
    if (x.scalar_type() == at::kHalf)
        grouped_w4a16_gemv_kernel<at::Half><<<blocks, W4A16_WARPS * 32, 0, stream>>>(
            x.data_ptr<at::Half>(), packed_cache.data_ptr<int32_t>(), scales.data_ptr<float>(),
            zeros.data_ptr<int32_t>(), row_slot.data_ptr<int32_t>(),
            y.data_ptr<at::Half>(), static_cast<int>(T), static_cast<int>(N), static_cast<int>(K), g, gs);
    else
        grouped_w4a16_gemv_kernel<at::BFloat16><<<blocks, W4A16_WARPS * 32, 0, stream>>>(
            x.data_ptr<at::BFloat16>(), packed_cache.data_ptr<int32_t>(), scales.data_ptr<float>(),
            zeros.data_ptr<int32_t>(), row_slot.data_ptr<int32_t>(),
            y.data_ptr<at::BFloat16>(), static_cast<int>(T), static_cast<int>(N), static_cast<int>(K), g, gs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

template <typename T, int BM, int WARPS_N = dandan_hgemm::default_warps_n<BM>, int BN = 64>
void launch_w4a16_mma(const at::Tensor& x, const at::Tensor& packed, const at::Tensor& scales,
                      const at::Tensor& zeros, at::Tensor& y, int groups, int g, cudaStream_t stream) {
    using Tile = dandan_hgemm::Sm80Tile<T, BM, WARPS_N, BN>;
    const int m = static_cast<int>(x.size(0)), k = static_cast<int>(x.size(1)), n = static_cast<int>(packed.size(0));
    const int base_grid = ((m + BM - 1) / BM) * ((n + BN - 1) / BN);
    const int shared = Tile::kSmemBytes;
    auto kernel = dandan_hgemm::w4a16_gemm_kernel<T, BM, WARPS_N, BN>;
    if (shared > 48 * 1024)
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    kernel<<<base_grid, Tile::kThreads, shared, stream>>>(
        static_cast<const T*>(x.const_data_ptr()), packed.const_data_ptr<int32_t>(),
        scales.const_data_ptr<float>(), zeros.const_data_ptr<int32_t>(),
        static_cast<T*>(y.mutable_data_ptr()), m, n, k, groups, g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor w4a16_gemm_mma(const at::Tensor& x, const at::Tensor& packed, const at::Tensor& scales,
                          const at::Tensor& zeros, int64_t group_size) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2, "x must be [M,K] CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16, "x must be FP16/BF16");
    const int64_t M = x.size(0), K = x.size(1), N = packed.size(0);
    check_w4a16(packed, scales, zeros, K, group_size);
    TORCH_CHECK(K % 8 == 0, "fused W4A16 GEMM requires K multiple of 8");
    TORCH_CHECK(x.device() == packed.device(), "x and weights must share a device");
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = at::empty({M, N}, x.options());
    if (M == 0 || N == 0) return y;
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const int groups = static_cast<int>((K + group_size - 1) / group_size);
    const int g = static_cast<int>(group_size);
    // Small M uses BN=32 (2x N-tiles, half smem, higher occupancy) while keeping
    // exact K-reduction order identical to hgemm.
    if (x.scalar_type() == at::kHalf) {
        if (M <= 16) launch_w4a16_mma<half, 16, 2, 32>(x, packed, scales, zeros, y, groups, g, stream);
        else if (M <= 64) launch_w4a16_mma<half, 32, 2, 32>(x, packed, scales, zeros, y, groups, g, stream);
        else launch_w4a16_mma<half, 128, 1, 64>(x, packed, scales, zeros, y, groups, g, stream);
    } else {
        if (M <= 16) launch_w4a16_mma<__nv_bfloat16, 16, 2, 32>(x, packed, scales, zeros, y, groups, g, stream);
        else if (M <= 64) launch_w4a16_mma<__nv_bfloat16, 32, 2, 32>(x, packed, scales, zeros, y, groups, g, stream);
        else launch_w4a16_mma<__nv_bfloat16, 128, 1, 64>(x, packed, scales, zeros, y, groups, g, stream);
    }
    return y;
}
}  // namespace

template <typename T>
void launch_grouped_w4a16_mma(const at::Tensor& x, const at::Tensor& packed_cache, const at::Tensor& scales,
                              const at::Tensor& zeros, const at::Tensor& offsets, const at::Tensor& slot_map,
                              const at::Tensor& tile_offsets, at::Tensor& y, int M, int N, int K, int E,
                              int groups, int g, int S, cudaStream_t stream) {
    constexpr int BM = 32;
    using Tile = dandan_hgemm::Sm80Tile<T, BM>;
    const int tiles_n = (N + Tile::kBlockN - 1) / Tile::kBlockN;
    dandan_hgemm::w4a16_prepare_tiles<BM><<<1, 32, 0, stream>>>(
        offsets.const_data_ptr<int32_t>(), tile_offsets.mutable_data_ptr<int32_t>(), E);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int grid = ((M + BM - 1) / BM + E) * tiles_n;
    auto kernel = dandan_hgemm::grouped_w4a16_mma_kernel<T, BM>;
    const int shared = Tile::kSmemBytes;
    if (shared > 48 * 1024)
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    kernel<<<grid, Tile::kThreads, shared, stream>>>(
        static_cast<const T*>(x.const_data_ptr()), packed_cache.const_data_ptr<int32_t>(),
        scales.const_data_ptr<float>(), zeros.const_data_ptr<int32_t>(),
        offsets.const_data_ptr<int32_t>(), slot_map.const_data_ptr<int32_t>(),
        tile_offsets.const_data_ptr<int32_t>(), static_cast<T*>(y.mutable_data_ptr()),
        N, K, E, groups, g, S);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor grouped_w4a16_mma(const at::Tensor& x, const at::Tensor& packed_cache, const at::Tensor& scales,
                             const at::Tensor& zeros, const at::Tensor& offsets, const at::Tensor& slot_map,
                             int64_t group_size) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2, "x must be [T,K] CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16, "x must be FP16/BF16");
    TORCH_CHECK(packed_cache.is_cuda() && packed_cache.is_contiguous() && packed_cache.dim() == 3
                && packed_cache.scalar_type() == at::kInt, "packed_cache must be [S,N,K/8] int32");
    TORCH_CHECK(scales.is_cuda() && scales.is_contiguous() && scales.dim() == 3 && scales.scalar_type() == at::kFloat,
                "scales must be [S,N,K/g] FP32");
    TORCH_CHECK(zeros.is_cuda() && zeros.is_contiguous() && zeros.dim() == 3 && zeros.scalar_type() == at::kInt,
                "zeros must be [S,N,K/g] int32");
    TORCH_CHECK(offsets.is_cuda() && offsets.is_contiguous() && offsets.dim() == 1 && offsets.scalar_type() == at::kInt,
                "offsets must be [E+1] int32");
    TORCH_CHECK(slot_map.is_cuda() && slot_map.is_contiguous() && slot_map.dim() == 1 && slot_map.scalar_type() == at::kInt,
                "slot_map must be [E] int32");
    TORCH_CHECK(group_size > 0 && group_size % 8 == 0 && x.size(1) % 8 == 0, "invalid group_size/K");
    const int64_t T = x.size(0), K = x.size(1), S = packed_cache.size(0), N = packed_cache.size(1);
    const int64_t E = offsets.numel() - 1;
    TORCH_CHECK(E >= 1 && slot_map.numel() == E, "expert count mismatch");
    const int64_t groups = (K + group_size - 1) / group_size;
    TORCH_CHECK(packed_cache.size(2) == (K + 7) / 8, "packed_cache K/8 mismatch");
    TORCH_CHECK(scales.sizes() == at::IntArrayRef({S, N, groups}) && zeros.sizes() == at::IntArrayRef({S, N, groups}),
                "scales/zeros shape mismatch");
    TORCH_CHECK(T * N <= INT_MAX, "grouped W4A16 MMA index range exceeded");
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = at::empty({T, N}, x.options());
    if (T == 0 || N == 0) return y;
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    auto tile_offsets = at::empty({E + 1}, x.options().dtype(at::kInt));
    const int g = static_cast<int>(group_size), gr = static_cast<int>(groups);
    if (x.scalar_type() == at::kHalf)
        launch_grouped_w4a16_mma<half>(x, packed_cache, scales, zeros, offsets, slot_map, tile_offsets, y,
                                       (int)T, (int)N, (int)K, (int)E, gr, g, (int)S, stream);
    else
        launch_grouped_w4a16_mma<__nv_bfloat16>(x, packed_cache, scales, zeros, offsets, slot_map, tile_offsets, y,
                                                (int)T, (int)N, (int)K, (int)E, gr, g, (int)S, stream);
    return y;
}

TORCH_LIBRARY_FRAGMENT(dandan_ops, m) {
    m.def("w4a16_gemv(Tensor x, Tensor packed, Tensor scales, Tensor zeros, int group_size) -> Tensor");
    m.def("w4a16_dequant(Tensor packed, Tensor scales, Tensor zeros, int original_k, int group_size) -> Tensor");
    m.def("grouped_w4a16_gemv(Tensor x, Tensor packed_cache, Tensor scales, Tensor zeros, Tensor offsets, Tensor slot_map, int group_size) -> Tensor");
    m.def("w4a16_gemm_mma(Tensor x, Tensor packed, Tensor scales, Tensor zeros, int group_size) -> Tensor");
    m.def("grouped_w4a16_mma(Tensor x, Tensor packed_cache, Tensor scales, Tensor zeros, Tensor offsets, Tensor slot_map, int group_size) -> Tensor");
}
TORCH_LIBRARY_IMPL(dandan_ops, CUDA, m) {
    m.impl("w4a16_gemv", &w4a16_gemv);
    m.impl("w4a16_dequant", &w4a16_dequant);
    m.impl("grouped_w4a16_gemv", &grouped_w4a16_gemv);
    m.impl("w4a16_gemm_mma", &w4a16_gemm_mma);
    m.impl("grouped_w4a16_mma", &grouped_w4a16_mma);
}