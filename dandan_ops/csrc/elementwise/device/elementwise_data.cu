// Shape-preserving data operators: row gather, rotary embedding, residual add.
//
// These live with the elementwise family because each output element depends on
// at most one input element pair; reductions live in the sampling family.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <climits>
#include <vector>
#include <dandan_ops/elementwise/kernel/embedding.cuh>
#include <dandan_ops/elementwise/kernel/fused_lowp.cuh>
#include <dandan_ops/elementwise/kernel/pointwise_fp32.cuh>
#include <dandan_ops/elementwise/kernel/rope.cuh>

namespace {

using dandan_ops::data::embedding_kernel;
using dandan_ops::data::rope_qk_kernel;
using dandan_ops::data::rope_qk_vec4_kernel;
using dandan_elementwise::pointwise_add_fp32;
using dandan_elementwise::pointwise_add_vec4_fp32;
using dandan_elementwise::pointwise_kernel;
using dandan_elementwise::pointwise_vec4_kernel;
using dandan_elementwise::THREADS;
using dandan_elementwise::Vec4;

// PyTorch only instantiates Tensor::data_ptr<T> for its own scalar aliases, so
// the CUDA scalar types (half, __nv_bfloat16) go through the void* accessor.
template <typename T>
const T* const_ptr(const at::Tensor& tensor) {
    return reinterpret_cast<const T*>(tensor.const_data_ptr());
}

template <typename T>
T* mut_ptr(at::Tensor& tensor) {
    return reinterpret_cast<T*>(tensor.mutable_data_ptr());
}

void check_layout(const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(tensor.numel() <= INT_MAX, name, " exceeds the 32-bit index range");
}

at::Tensor embedding(const at::Tensor& weight, const at::Tensor& ids) {
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) > 0 && weight.size(1) > 0,
                "embedding weight must be a non-empty [rows, dim] tensor");
    TORCH_CHECK(ids.dim() == 1, "embedding ids must be a 1D tensor");
    TORCH_CHECK(ids.scalar_type() == at::kLong || ids.scalar_type() == at::kInt,
                "embedding ids must be int32 or int64");
    check_layout(weight, "embedding weight");
    TORCH_CHECK(ids.is_cuda() && ids.device() == weight.device(),
                "embedding ids must be on the weight device");
    TORCH_CHECK(weight.size(0) <= INT_MAX && weight.size(1) <= INT_MAX,
                "embedding weight exceeds the 32-bit index range");
    const c10::cuda::CUDAGuard guard(weight.device());
    auto index = ids.scalar_type() == at::kLong ? ids.contiguous()
                                                : ids.to(at::kLong).contiguous();
    auto out = at::empty({ids.numel(), weight.size(1)}, weight.options());
    if (ids.numel() == 0) return out;
    const int64_t rows = weight.size(0);
    const int dim = int(weight.size(1));
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const int blocks = int(ids.numel());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, weight.scalar_type(),
                                    "embedding_cuda", [&] {
        embedding_kernel<scalar_t><<<blocks, THREADS, 0, stream>>>(
            const_ptr<scalar_t>(weight), const_ptr<int64_t>(index), mut_ptr<scalar_t>(out),
            rows, dim);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<at::Tensor> rope(const at::Tensor& q, const at::Tensor& k, const at::Tensor& cos,
                             const at::Tensor& sin, int64_t rotary_dim) {
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3, "rope expects q=[tokens, heads, dim]");
    TORCH_CHECK(q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16,
                "rope CUDA supports FP16/BF16");
    TORCH_CHECK(k.scalar_type() == q.scalar_type(), "rope q and k must share a dtype");
    TORCH_CHECK(q.size(0) == k.size(0) && q.size(2) == k.size(2),
                "rope q and k must share tokens and head_dim");
    TORCH_CHECK(cos.scalar_type() == sin.scalar_type() &&
                (cos.scalar_type() == at::kFloat || cos.scalar_type() == at::kHalf ||
                 cos.scalar_type() == at::kBFloat16),
                "rope cos/sin must share dtype (FP32/FP16/BF16)");
    TORCH_CHECK(cos.dim() == 2 && cos.sizes() == sin.sizes() && cos.size(0) == q.size(0),
                "rope cos/sin must be [tokens, rotary_dim/2]");
    TORCH_CHECK(k.device() == q.device() && cos.device() == q.device() &&
                sin.device() == q.device(), "rope tensors must share a device");
    check_layout(q, "rope q");
    check_layout(k, "rope k");
    const int64_t head_dim = q.size(2);
    const int64_t rotary = rotary_dim < 0 ? head_dim : rotary_dim;
    TORCH_CHECK(rotary > 0 && rotary % 2 == 0 && rotary <= head_dim,
                "rotary_dim must be a positive even value no larger than head_dim");
    TORCH_CHECK(head_dim <= 1024, "rope head_dim must be at most 1024");
    TORCH_CHECK(cos.size(1) * 2 == rotary, "cos/sin width must equal rotary_dim/2");
    TORCH_CHECK(q.size(0) <= INT_MAX && head_dim <= INT_MAX &&
                (q.size(1) + k.size(1)) <= INT_MAX,
                "rope dimensions exceed the 32-bit index range");
    const c10::cuda::CUDAGuard guard(q.device());
    auto cos_table = cos.contiguous();
    auto sin_table = sin.contiguous();
    auto out_q = at::empty_like(q);
    auto out_k = at::empty_like(k);
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const int pairs = int(rotary / 2);
    const int cos_stride = int(cos_table.stride(0));
    const int tokens = int(q.size(0));
    const int hq = int(q.size(1));
    const int hk = int(k.size(1));
    if (tokens == 0 || (hq + hk) == 0) return {out_q, out_k};

    const bool can_vec4 = (rotary == head_dim) && (head_dim % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(q.const_data_ptr()) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(k.const_data_ptr()) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(out_q.mutable_data_ptr()) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(out_k.mutable_data_ptr()) % 8 == 0);

    auto launch_with_cos = [&](auto q_type, auto cos_type) {
        using scalar_t = decltype(q_type);
        using cos_t = decltype(cos_type);
        if (can_vec4) {
            const int64_t total_work = int64_t(tokens) * (hq + hk) * (head_dim / 8);
            const int blocks = int(std::min<int64_t>((total_work + THREADS - 1) / THREADS, 65535));
            rope_qk_vec4_kernel<scalar_t, cos_t><<<blocks, THREADS, 0, stream>>>(
                mut_ptr<scalar_t>(out_q), const_ptr<scalar_t>(q),
                mut_ptr<scalar_t>(out_k), const_ptr<scalar_t>(k),
                const_ptr<cos_t>(cos_table), const_ptr<cos_t>(sin_table),
                tokens, hq, hk, int(head_dim), cos_stride);
        } else {
            const dim3 grid(hq + hk, tokens);
            const int threads = std::min(256, std::max(32, ((pairs + 31) / 32) * 32));
            rope_qk_kernel<scalar_t, cos_t><<<grid, threads, 0, stream>>>(
                mut_ptr<scalar_t>(out_q), const_ptr<scalar_t>(q),
                mut_ptr<scalar_t>(out_k), const_ptr<scalar_t>(k),
                const_ptr<cos_t>(cos_table), const_ptr<cos_t>(sin_table),
                tokens, hq, hk, int(head_dim), int(rotary), cos_stride);
        }
    };
    auto launch = [&](auto q_type) {
        if (cos_table.scalar_type() == at::kFloat) launch_with_cos(q_type, float{});
        else if (cos_table.scalar_type() == at::kHalf) launch_with_cos(q_type, half{});
        else launch_with_cos(q_type, __nv_bfloat16{});
    };
    if (q.scalar_type() == at::kHalf) launch(half{});
    else launch(__nv_bfloat16{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_q, out_k};
}

at::Tensor residual_add(const at::Tensor& x, const at::Tensor& residual) {
    TORCH_CHECK(x.sizes() == residual.sizes() && x.scalar_type() == residual.scalar_type(),
                "residual_add expects matching shape and dtype");
    TORCH_CHECK(x.device() == residual.device(), "residual_add inputs must share a device");
    check_layout(x, "residual_add x");
    check_layout(residual, "residual_add residual");
    const c10::cuda::CUDAGuard guard(x.device());
    auto out = at::empty_like(x);
    const int64_t elements = x.numel();
    if (elements == 0) return out;
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    // Vec4<scalar_t> is 8-byte aligned; float4 needs 16 bytes.
    const uintptr_t alignment = x.scalar_type() == at::kFloat ? 16 : 8;
    const bool vectorized = elements % 4 == 0
        && reinterpret_cast<uintptr_t>(x.data_ptr()) % alignment == 0
        && reinterpret_cast<uintptr_t>(residual.data_ptr()) % alignment == 0;
    const int64_t work = vectorized ? elements / 4 : elements;
    const int blocks = int(std::min<int64_t>((work + THREADS - 1) / THREADS, 65535));
    if (x.scalar_type() == at::kFloat) {
        if (vectorized) {
            pointwise_add_vec4_fp32<<<blocks, THREADS, 0, stream>>>(
                reinterpret_cast<const float4*>(x.const_data_ptr()),
                reinterpret_cast<const float4*>(residual.const_data_ptr()),
                reinterpret_cast<float4*>(out.mutable_data_ptr()), work);
        } else {
            pointwise_add_fp32<<<blocks, THREADS, 0, stream>>>(
                const_ptr<float>(x), const_ptr<float>(residual), mut_ptr<float>(out), elements);
        }
    } else {
        TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                    "residual_add supports FP16, BF16 or FP32");
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(),
                                        "residual_add_cuda", [&] {
            if (vectorized) {
                pointwise_vec4_kernel<scalar_t, false><<<blocks, THREADS, 0, stream>>>(
                    reinterpret_cast<const Vec4<scalar_t>*>(x.const_data_ptr()),
                    reinterpret_cast<const Vec4<scalar_t>*>(residual.const_data_ptr()),
                    reinterpret_cast<Vec4<scalar_t>*>(out.mutable_data_ptr()), work);
            } else {
                pointwise_kernel<scalar_t, false><<<blocks, THREADS, 0, stream>>>(
                    const_ptr<scalar_t>(x), const_ptr<scalar_t>(residual),
                    mut_ptr<scalar_t>(out), elements);
            }
        });
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
} // namespace

TORCH_LIBRARY_FRAGMENT(dandan_ops, m) {
    m.def("embedding(Tensor weight, Tensor ids) -> Tensor");
    m.def("rope(Tensor q, Tensor k, Tensor cos, Tensor sin, int rotary_dim=-1) -> Tensor[]");
    m.def("residual_add(Tensor x, Tensor residual) -> Tensor");
}
TORCH_LIBRARY_IMPL(dandan_ops, CUDA, m) {
    m.impl("embedding", &embedding);
    m.impl("rope", &rope);
    m.impl("residual_add", &residual_add);
}
