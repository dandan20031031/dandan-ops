#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/GradMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <dandan_ops/attention/kernel/decode.cuh>
#include <dandan_ops/attention/kernel/sparse_mla.cuh>
#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>

namespace {
constexpr int latent_dim = 512;
constexpr int qk_dim = latent_dim + 64;
constexpr int max_topk = 2048;

void check_metadata(const at::Tensor& t, const at::Tensor& q) {
    TORCH_CHECK(t.device() == q.device() && t.scalar_type() == at::kInt && t.is_contiguous(),
                "Sparse MLA metadata must be contiguous int32 on the query device");
}

template<bool Paged>
at::Tensor sparse_mla(const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
                      const at::Tensor& tables, const at::Tensor& lengths,
                      int64_t query_start, double scale) {
    TORCH_CHECK(q.is_cuda() && kv.device() == q.device(), "Sparse MLA requires a shared CUDA device");
    c10::cuda::CUDAGuard guard(q.device());
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && kv.scalar_type() == at::kBFloat16,
                "Sparse MLA CUDA requires BF16");
    TORCH_CHECK(q.dim() == (Paged ? 3 : 4) && kv.dim() == 3 && q.size(-1) == qk_dim &&
                kv.size(-1) == qk_dim && q.is_contiguous() && kv.is_contiguous(),
                "Sparse MLA requires contiguous queries and KV with last dimension 576");
    TORCH_CHECK(!c10::GradMode::is_enabled() || !(q.requires_grad() || kv.requires_grad()),
                "Sparse MLA CUDA is inference-only");
    TORCH_CHECK(std::isfinite(scale) && std::abs(scale) <= std::numeric_limits<float>::max(),
                "Sparse MLA scale must be finite and representable as FP32");
    check_metadata(indices, q);
    const auto batch = q.size(0), heads = q.size(-2);
    const auto queries = Paged ? 1 : q.size(1);
    const auto rows = q.numel() / qk_dim;
    TORCH_CHECK(batch > 0 && heads > 0 && queries > 0 && rows <= INT_MAX &&
                kv.size(0) > 0 && kv.size(0) <= INT_MAX && kv.size(1) <= INT_MAX,
                "invalid Sparse MLA tensor dimensions");
    TORCH_CHECK(indices.dim() == (Paged ? 2 : 3) && indices.size(0) == batch &&
                (Paged || indices.size(1) == queries) && indices.size(-1) <= max_topk,
                "invalid Sparse MLA indices shape or top-k exceeds 2048");

    int width = 0;
    int block_size = 0;
    int capacity = 0;
    if constexpr (Paged) {
        check_metadata(tables, q);
        check_metadata(lengths, q);
        TORCH_CHECK(tables.dim() == 2 && tables.size(0) == batch && lengths.dim() == 1 &&
                    lengths.size(0) == batch && kv.size(1) > 0 &&
                    tables.size(1) <= INT_MAX / kv.size(1), "invalid Sparse MLA paged metadata shape");
        width = tables.size(1);
        block_size = kv.size(1);
        capacity = width * block_size;
    } else {
        TORCH_CHECK(kv.size(0) == batch && query_start >= 0 &&
                    query_start <= kv.size(1) - queries, "invalid Sparse MLA prefill query_start or KV shape");
        capacity = kv.size(1);
    }

    int major = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, q.get_device()));
    TORCH_CHECK(major >= 8, "Sparse MLA requires SM80+");
    auto out_shape = q.sizes().vec();
    out_shape.back() = latent_dim;
    auto out = at::empty(out_shape, q.options());
    const int topk = indices.size(-1);
    const bool tensorcore = heads >= 16 && topk >= 16 &&
        reinterpret_cast<uintptr_t>(q.const_data_ptr()) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(kv.const_data_ptr()) % 16 == 0;
    // Profiled on the 84-SM SM120 part for DeepSeek V3.2's 128-head shape.
    bool cache_q = false;
    if (Paged && tensorcore && major == 12 && heads == 128 && topk == max_topk &&
            (batch == 1 || batch == 2 || batch == 4 || batch == 8)) {
        int minor = 0, multiprocessors = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, q.get_device()));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, q.get_device()));
        cache_q = minor == 0 && multiprocessors == 84;
    }
    int tokens_per_split = std::max(1, topk);
    if constexpr (Paged) {
        tokens_per_split = tensorcore && batch == 1 ? 64 : tensorcore ? 128 : 256;
        if (cache_q) tokens_per_split = batch == 1 ? 128 : batch == 2 ? 256 : 384;
    }
    const int splits = std::max(1, (topk + tokens_per_split - 1) / tokens_per_split);
    at::Tensor scratch;
    float* partial = nullptr;
    if (splits > 1) {
        const int stride = tensorcore ? dandan_flash::mla_partial_stride : latent_dim + 2;
        scratch = at::empty({rows, splits, stride}, q.options().dtype(at::kFloat));
        partial = scratch.data_ptr<float>();
    }
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const auto* cache = reinterpret_cast<const __nv_bfloat16*>(kv.const_data_ptr());
    auto* output = reinterpret_cast<__nv_bfloat16*>(out.mutable_data_ptr());
    const auto* query = reinterpret_cast<const __nv_bfloat16*>(q.const_data_ptr());
    const int* ids = indices.const_data_ptr<int>();
    const int* page_ids = Paged ? tables.const_data_ptr<int>() : nullptr;
    const int* context_lens = Paged ? lengths.const_data_ptr<int>() : nullptr;
    if (tensorcore) {
        constexpr int tile = dandan_flash::mla_heads_per_tile;
        const auto blocks = batch * queries * ((heads + tile - 1) / tile);
        auto launch = [&](auto kernel, int shared_memory) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_memory));
            kernel<<<dim3(blocks, splits), 128, shared_memory, stream>>>(
                query, cache, output, partial, ids, page_ids, context_lens, heads, queries,
                capacity, query_start, topk, tokens_per_split, width, block_size, kv.size(0), float(scale));
        };
        if (cache_q) {
            constexpr int cached_q = 384;
            auto kernel = dandan_flash::sparse_mla_tensorcore<true, cached_q>;
            C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                               cudaSharedmemCarveoutMaxShared));
            launch(kernel, dandan_flash::mla_sparse_smem<cached_q>);
        } else {
            launch(dandan_flash::sparse_mla_tensorcore<Paged>, dandan_flash::mla_sparse_smem<0>);
        }
    } else {
        dandan_flash::decode<__nv_bfloat16, latent_dim, Paged, qk_dim, true>
            <<<dim3(rows, splits), 128, 0, stream>>>(
                query, cache, cache, output, partial, heads, 1, capacity, capacity, splits,
                float(scale), -1, 0.0f, page_ids, context_lens, width, block_size, kv.size(0),
                ids, topk, queries, query_start);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (splits > 1) {
        if (tensorcore)
            dandan_flash::sparse_mla_merge<<<rows, 128, 0, stream>>>(partial, output, splits);
        else
            dandan_flash::merge_decode<__nv_bfloat16, latent_dim><<<rows, 128, 0, stream>>>(partial, output, splits);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

// Four warps sum disjoint index heads for each span of contiguous key IDs.
__global__ void indexer_scores(const float* dots, const float* weights, float* output,
                               int queries, int heads, int keys, int tiles,
                               int64_t query_start, int64_t key_start) {
    constexpr int span = 64, warps = 4;
    const int row = blockIdx.x / tiles;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int key = (blockIdx.x % tiles) * span + lane;
    const int64_t visible = query_start + row % queries - key_start;
    const bool lo = key < keys && key <= visible;
    const bool hi = key + 32 < keys && key + 32 <= visible;
    float first = 0, second = 0;
    if (lo) {
        for (int head = warp; head < heads; head += warps) {
            const float weight = weights[size_t(row) * heads + head];
            const float* values = dots + (size_t(row) * heads + head) * keys;
            first += fmaxf(values[key], 0.0f) * weight;
            if (hi) second += fmaxf(values[key + 32], 0.0f) * weight;
        }
    }
    __shared__ float sums[warps][span];
    sums[warp][lane] = first;
    sums[warp][lane + 32] = second;
    __syncthreads();
    if (warp == 0) {
        if (key < keys) {
            output[size_t(row) * keys + key] =
                lo ? sums[0][lane] + sums[1][lane] + sums[2][lane] + sums[3][lane] : -INFINITY;
        }
        if (key + 32 < keys) {
            const int i = lane + 32;
            output[size_t(row) * keys + key + 32] =
                hi ? sums[0][i] + sums[1][i] + sums[2][i] + sums[3][i] : -INFINITY;
        }
    }
}

at::Tensor reduce_indexer_scores(const at::Tensor& dots, const at::Tensor& weights,
                                 int64_t query_start, int64_t key_start) {
    TORCH_CHECK(dots.dim() == 4 && weights.dim() == 3 && dots.device() == weights.device() &&
                dots.is_cuda() && dots.scalar_type() == at::kFloat && weights.scalar_type() == at::kFloat &&
                dots.is_contiguous() && weights.is_contiguous() &&
                dots.sizes().slice(0, 3) == weights.sizes() && dots.numel() <= INT_MAX &&
                dots.numel() > 0, "invalid DSA indexer score tile");
    TORCH_CHECK(query_start >= 0 && query_start <= INT_MAX && key_start >= 0 && key_start <= INT_MAX,
                "invalid DSA indexer positions");
    c10::cuda::CUDAGuard guard(dots.device());
    auto output = at::empty({dots.size(0), dots.size(1), dots.size(3)}, dots.options());
    const int rows = dots.size(0) * dots.size(1), keys = dots.size(3);
    const int tiles = (keys - 1) / 64 + 1;
    indexer_scores<<<rows * tiles, 128, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        dots.const_data_ptr<float>(), weights.const_data_ptr<float>(), output.data_ptr<float>(),
        dots.size(1), dots.size(2), keys, tiles, query_start, key_start);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

at::Tensor sparse_mla_prefill(const at::Tensor& q, const at::Tensor& kv,
                             const at::Tensor& indices, int64_t query_start, double scale) {
    return sparse_mla<false>(q, kv, indices, {}, {}, query_start, scale);
}

at::Tensor sparse_mla_decode(const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
                            const at::Tensor& tables, const at::Tensor& lengths, double scale) {
    return sparse_mla<true>(q, kv, indices, tables, lengths, 0, scale);
}
} // namespace

TORCH_LIBRARY_FRAGMENT(dandan_ops, m) {
    m.def("dsa_indexer_scores(Tensor dots, Tensor weights, int query_start, int key_start) -> Tensor");
    m.def("sparse_mla_prefill(Tensor q, Tensor kv, Tensor indices, int query_start, float scale) -> Tensor");
    m.def("sparse_mla_decode(Tensor q, Tensor kv, Tensor indices, Tensor tables, Tensor lengths, float scale) -> Tensor");
}

TORCH_LIBRARY_IMPL(dandan_ops, CUDA, m) {
    m.impl("dsa_indexer_scores", &reduce_indexer_scores);
    m.impl("sparse_mla_prefill", &sparse_mla_prefill);
    m.impl("sparse_mla_decode", &sparse_mla_decode);
}
