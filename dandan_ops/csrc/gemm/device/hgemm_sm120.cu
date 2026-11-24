#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <dandan_ops/arch/copy_sm120.cuh>
#include <dandan_ops/gemm/kernel/sm120_tma_mma.cuh>

namespace {
// The single instantiation for this operator: descriptor boxes, launch
// geometry, shared-memory request and kernel body all read it.
template <typename T>
using TmaTile = dandan_tma::Sm120TmaGemm<T, 128, 64, 64, 8, 1, 2, 16, 2>;

template <typename T>
__global__ __launch_bounds__(TmaTile<T>::kThreads)
void tma_gemm_kernel(const __grid_constant__ CUtensorMap map_a,
                     const __grid_constant__ CUtensorMap map_b,
                     T* c, int m, int n, int k) {
    TmaTile<T>::run(map_a, map_b, c, m, n, k);
}

template <typename T>
void run_tma(const at::Tensor& a, const at::Tensor& b, at::Tensor& out,
             CUtensorMapDataType dtype, int M, int N, int K) {
    using Tile = TmaTile<T>;
    alignas(64) CUtensorMap map_a, map_b;
    const auto status_a = dandan_ops::arch::encode_tma_2d_128b(
        &map_a, a.const_data_ptr(), M, K, Tile::kTileM, dtype);
    TORCH_CHECK(status_a == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed for A: ", int(status_a));
    const auto status_b = dandan_ops::arch::encode_tma_2d_128b(
        &map_b, b.const_data_ptr(), N, K, Tile::kTileN, dtype);
    TORCH_CHECK(status_b == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed for B: ", int(status_b));

    auto kernel = tma_gemm_kernel<T>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        Tile::kSmemBytes));
    const int blocks = ((M / Tile::kTileM + Tile::kSuperM - 1) / Tile::kSuperM)
                     * ((N / Tile::kTileN + Tile::kSuperN - 1) / Tile::kSuperN)
                     * (Tile::kSuperM * Tile::kSuperN);
    kernel<<<blocks, Tile::kThreads, Tile::kSmemBytes,
              c10::cuda::getCurrentCUDAStream().stream()>>>(
        map_a, map_b, static_cast<T*>(out.mutable_data_ptr()), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor hgemm_tma(const at::Tensor& a, const at::Tensor& bt) {
    TORCH_CHECK(a.is_cuda() && bt.is_cuda() && a.device() == bt.device(),
                "TMA expects tensors on the same CUDA device");
    TORCH_CHECK(a.dim() == 2 && bt.dim() == 2 && a.size(1) == bt.size(1),
                "TMA expects A=[M,K], weight=[N,K]");
    TORCH_CHECK((a.scalar_type() == at::kHalf || a.scalar_type() == at::kBFloat16) &&
                a.scalar_type() == bt.scalar_type() &&
                a.is_contiguous() && bt.is_contiguous(), "TMA expects contiguous matching FP16 or BF16 tensors");
    const int64_t M = a.size(0), N = bt.size(0), K = a.size(1);
    TORCH_CHECK(M > 0 && M % 128 == 0 && N > 0 && N % 64 == 0 && K > 0 && K % 64 == 0 &&
                a.numel() <= INT_MAX && bt.numel() <= INT_MAX && M * N <= INT_MAX,
                "TMA requires M%128=0, N%64=0, K%64=0 and 32-bit index range");
    TORCH_CHECK((uintptr_t(a.const_data_ptr()) & 15) == 0 && (uintptr_t(bt.const_data_ptr()) & 15) == 0,
                "TMA requires 16-byte aligned inputs");
    c10::cuda::CUDAGuard guard(a.device());
    int major;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, a.get_device()));
    TORCH_CHECK(major == 12, "TMA backend currently validated only on SM120");
    const bool fp16 = a.scalar_type() == at::kHalf;
    const auto dtype = fp16 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT16 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    auto out = at::empty({M, N}, a.options());
    if (fp16) run_tma<half>(a, bt, out, dtype, int(M), int(N), int(K));
    else run_tma<__nv_bfloat16>(a, bt, out, dtype, int(M), int(N), int(K));
    return out;
}
}
TORCH_LIBRARY_FRAGMENT(dandan_ops, m) { m.def("hgemm_tma(Tensor a, Tensor weight) -> Tensor"); }
TORCH_LIBRARY_IMPL(dandan_ops, CUDA, m) { m.impl("hgemm_tma", &hgemm_tma); }
