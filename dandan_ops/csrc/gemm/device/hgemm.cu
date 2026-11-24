#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <dandan_ops/gemm/kernel/sm80_mma_pipeline.cuh>

namespace {
void check_hgemm(const at::Tensor& a, const at::Tensor& bt) {
    TORCH_CHECK(a.is_cuda() && bt.is_cuda() && a.device() == bt.device(),
                "hgemm expects tensors on the same CUDA device");
    TORCH_CHECK(a.dim() == 2 && bt.dim() == 2 && a.size(1) == bt.size(1),
                "hgemm expects A=[M,K], weight=[N,K]");
    TORCH_CHECK((a.scalar_type() == at::kHalf || a.scalar_type() == at::kBFloat16) &&
                a.scalar_type() == bt.scalar_type(),
                "hgemm expects matching FP16 or BF16 tensors");
    TORCH_CHECK(a.is_contiguous() && bt.is_contiguous(), "hgemm expects contiguous tensors");
    TORCH_CHECK(a.size(0) > 0 && a.size(1) > 0 && bt.size(0) > 0 &&
                a.size(0) <= INT_MAX - 128 && a.size(1) <= INT_MAX - 64 && bt.size(0) <= INT_MAX - 64 &&
                a.numel() <= INT_MAX && bt.numel() <= INT_MAX && a.size(0) * bt.size(0) <= INT_MAX,
                "invalid hgemm dimensions");
}

template<typename T, int BM>
void launch(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    using Tile = dandan_hgemm::Sm80Tile<T, BM>;
    constexpr int threads = Tile::kThreads;
    constexpr int shared = Tile::kSmemBytes;
    const int m = int(a.size(0)), k = int(a.size(1)), n = int(b.size(0));
    auto kernel = dandan_hgemm::pipeline_kernel<T, BM>;
    if (shared > 48 * 1024)
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    kernel<<<((m + BM - 1) / BM) * ((n + Tile::kBlockN - 1) / Tile::kBlockN), threads, shared,
              c10::cuda::getCurrentCUDAStream().stream()>>>(
        static_cast<const T*>(a.const_data_ptr()), static_cast<const T*>(b.const_data_ptr()),
        static_cast<T*>(c.mutable_data_ptr()), m, n, k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<typename T>
void run_pipeline(const at::Tensor& a, const at::Tensor& b, at::Tensor& c) {
    if (a.size(0) <= 16) launch<T, 16>(a, b, c);
    else if (a.size(0) <= 32) launch<T, 32>(a, b, c);
    else launch<T, 128>(a, b, c);
}

at::Tensor hgemm(const at::Tensor& a, const at::Tensor& bt) {
    check_hgemm(a, bt);
    c10::cuda::CUDAGuard guard(a.device());
    int major;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, a.get_device()));
    TORCH_CHECK(major >= 8, "hgemm pipeline requires SM80 or newer");
    auto c = at::empty({a.size(0), bt.size(0)}, a.options());
    if (a.scalar_type() == at::kHalf) run_pipeline<half>(a, bt, c);
    else run_pipeline<__nv_bfloat16>(a, bt, c);
    return c;
}
} // namespace

TORCH_LIBRARY_FRAGMENT(dandan_ops, m) {
    m.def("hgemm(Tensor a, Tensor weight) -> Tensor");
}
TORCH_LIBRARY_IMPL(dandan_ops, CUDA, m) {
    m.impl("hgemm", &hgemm);
}
