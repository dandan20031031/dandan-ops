#include <ATen/Functions.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

namespace {

at::Tensor gemm(const at::Tensor& a, const at::Tensor& b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "gemm expects CUDA tensors");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "gemm expects 2D tensors");
    TORCH_CHECK((a.scalar_type() == at::kHalf || a.scalar_type() == at::kBFloat16) &&
                a.scalar_type() == b.scalar_type(),
                "gemm expects matching FP16 or BF16 tensors");
    TORCH_CHECK(a.size(1) == b.size(0), "incompatible GEMM dimensions");
    TORCH_CHECK(a.device() == b.device(), "gemm tensors must be on the same device");
    c10::cuda::CUDAGuard guard(a.device());
    return at::matmul(a.contiguous(), b.contiguous());
}

} // namespace

TORCH_LIBRARY_FRAGMENT(dandan_ops, m) {
    m.def("gemm(Tensor a, Tensor b) -> Tensor");
}
TORCH_LIBRARY_IMPL(dandan_ops, CUDA, m) {
    m.impl("gemm", &gemm);
}
