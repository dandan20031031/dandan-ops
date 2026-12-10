"""BF16 grouped matrix multiplication and single-device SwiGLU experts."""
import torch
import torch.nn.functional as F

from ._extension import load_extension
from .elementwise import silu_and_mul
from .quantization import dequantize_int4

_INT_MAX = 2**31 - 1
_ROUTER_MAX_EXPERTS = 256
_ROUTER_MAX_K = 32


def _router_reference(logits, top_k):
    probs = torch.softmax(logits.float(), dim=-1)
    values, indices = torch.topk(probs, top_k, dim=-1)
    weights = values / values.sum(dim=-1, keepdim=True)
    return indices.to(torch.int32), weights.float()


def moe_router_topk_execution_info(logits, top_k, *, backend="auto"):
    """Explain router routing without selecting experts."""
    if backend not in ("auto", "cuda", "torch"):
        raise ValueError("backend must be auto, cuda, or torch")
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2 or logits.shape[1] == 0:
        raise ValueError("moe_router_topk expects logits=[T,E] with E>0")
    if not logits.is_floating_point():
        raise TypeError("router logits must be floating point")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= logits.shape[1]:
        raise ValueError("top_k must be an integer in [1, E]")
    reason = None
    if not logits.is_cuda:
        reason = "CUDA tensors required"
    elif logits.shape[1] > _ROUTER_MAX_EXPERTS:
        reason = "CUDA router supports E <= 256"
    elif top_k > _ROUTER_MAX_K:
        reason = "CUDA router supports top_k <= 32"
    elif torch.is_grad_enabled() and logits.requires_grad:
        reason = "autograd requires torch"
    elif logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        reason = "CUDA router requires FP16, BF16 or FP32"
    elif logits.numel() > _INT_MAX:
        reason = "CUDA index range exceeded"
    if backend == "torch":
        reason = "explicit torch requested"
    elif reason is None and not load_extension(required=backend == "cuda"):
        reason = "CUDA extension unavailable"
    if reason is not None and backend == "cuda":
        raise ValueError(reason)
    implementation = "torch" if reason is not None else "cuda"
    return {"requested_backend": backend, "implementation": implementation,
            "reason": reason or "supported inference input"}


def moe_router_topk(logits, top_k, *, backend="auto"):
    """Return (expert_ids[T,top_k] int32, routing_weights[T,top_k] FP32).

    Softmax over E experts in FP32, top-k, renormalized. Selecting the top-k raw
    logits and softmaxing just those k is identical to renormalizing the top-k of
    the full softmax. Ties resolve to the lowest index and carry equal weight, so
    their order may differ from torch.topk without changing the routed output.
    Outputs stay on device, so the operator is CUDA Graph safe.
    """
    info = moe_router_topk_execution_info(logits, top_k, backend=backend)
    if info["implementation"] == "torch":
        return _router_reference(logits, top_k)
    ids, weights = torch.ops.dandan_ops.moe_router_topk(logits.contiguous(), int(top_k))
    return ids, weights


def _permute_reference(x, expert_ids, num_experts):
    top_k = expert_ids.shape[1]
    sorted_ids, order = expert_ids.reshape(-1).sort(stable=True)
    boundaries = torch.arange(num_experts + 1, dtype=sorted_ids.dtype, device=x.device)
    offsets = torch.searchsorted(sorted_ids, boundaries, out_int32=True)
    packed = x.index_select(0, order // top_k)
    gather_idx = order.argsort().to(torch.int32)
    return packed, offsets, gather_idx


def moe_permute_execution_info(x, expert_ids, num_experts, *, backend="auto"):
    if backend not in ("auto", "cuda", "torch"):
        raise ValueError("backend must be auto, cuda, or torch")
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("moe_permute expects x=[T,K]")
    if not isinstance(expert_ids, torch.Tensor) or expert_ids.ndim != 2 or expert_ids.shape[0] != x.shape[0]:
        raise ValueError("expert_ids must be [T,top_k] matching x")
    if expert_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("expert_ids must be int32 or int64")
    if not isinstance(num_experts, int) or num_experts <= 0:
        raise ValueError("num_experts must be a positive integer")
    reason = None
    if not x.is_cuda:
        reason = "CUDA tensors required"
    elif x.dtype != torch.bfloat16:
        reason = "CUDA permute requires BF16 x"
    elif torch.is_grad_enabled() and x.requires_grad:
        reason = "autograd requires torch"
    elif x.numel() > _INT_MAX:
        reason = "CUDA index range exceeded"
    if backend == "torch":
        reason = "explicit torch requested"
    elif reason is None and not load_extension(required=backend == "cuda"):
        reason = "CUDA extension unavailable"
    if reason is not None and backend == "cuda":
        raise ValueError(reason)
    return {"requested_backend": backend, "implementation": "torch" if reason else "cuda",
            "reason": reason or "supported inference input"}


def moe_permute(x, expert_ids, num_experts, *, backend="auto"):
    """Group routed rows by expert: return (packed[T*k,K], offsets[E+1], gather_idx[T*k]).

    offsets are int32 expert boundaries; gather_idx[flat_slot] = packed row is the
    inverse permutation consumed by moe_combine. Within-expert row order is
    unspecified (rows are independent). CUDA Graph safe.
    """
    info = moe_permute_execution_info(x, expert_ids, num_experts, backend=backend)
    if info["implementation"] == "torch":
        return _permute_reference(x, expert_ids, num_experts)
    ids = expert_ids.to(torch.int32) if expert_ids.dtype != torch.int32 else expert_ids
    packed, offsets, gather_idx = torch.ops.dandan_ops.moe_permute(
        x.contiguous(), ids.contiguous(), int(num_experts))
    return packed, offsets, gather_idx


def _combine_reference(projected, weights, gather_idx, top_k, shared):
    T = weights.shape[0]
    rows = projected.index_select(0, gather_idx.view(T, top_k).reshape(-1).long()).view(T, top_k, projected.shape[1])
    out = (rows.float() * weights.float().unsqueeze(-1)).sum(1)
    if shared is not None:
        out = out + shared.float()
    return out.to(projected.dtype)


def moe_combine_execution_info(projected, weights, gather_idx, top_k, *, backend="auto"):
    if backend not in ("auto", "cuda", "torch"):
        raise ValueError("backend must be auto, cuda, or torch")
    if not isinstance(projected, torch.Tensor) or projected.ndim != 2:
        raise ValueError("moe_combine expects projected=[T*k,K]")
    if not isinstance(weights, torch.Tensor) or weights.ndim != 2 or weights.shape[1] != top_k:
        raise ValueError("weights must be [T,top_k]")
    if not isinstance(gather_idx, torch.Tensor) or gather_idx.ndim != 1:
        raise ValueError("gather_idx must be [T*k]")
    reason = None
    if not projected.is_cuda:
        reason = "CUDA tensors required"
    elif projected.dtype != torch.bfloat16:
        reason = "CUDA combine requires BF16 projected"
    elif weights.dtype != torch.float32:
        reason = "CUDA combine requires FP32 weights"
    elif torch.is_grad_enabled() and projected.requires_grad:
        reason = "autograd requires torch"
    if backend == "torch":
        reason = "explicit torch requested"
    elif reason is None and not load_extension(required=backend == "cuda"):
        reason = "CUDA extension unavailable"
    if reason is not None and backend == "cuda":
        raise ValueError(reason)
    return {"requested_backend": backend, "implementation": "torch" if reason else "cuda",
            "reason": reason or "supported inference input"}


def moe_combine(projected, weights, gather_idx, top_k, *, shared=None, backend="auto"):
    """Gather each token's k expert rows and return the FP32-weighted sum [T,K].

    weights are FP32 [T,top_k]; gather_idx comes from moe_permute. An optional
    shared-expert tensor [T,K] is added before rounding to BF16. CUDA Graph safe.
    """
    info = moe_combine_execution_info(projected, weights, gather_idx, top_k, backend=backend)
    if info["implementation"] == "torch":
        return _combine_reference(projected, weights, gather_idx, top_k, shared)
    gi = gather_idx.to(torch.int32) if gather_idx.dtype != torch.int32 else gather_idx
    return torch.ops.dandan_ops.moe_combine(
        projected.contiguous(), weights.float().contiguous(), gi.contiguous(), int(top_k),
        shared.contiguous() if shared is not None else None)


def grouped_gemm(x, weight, expert_offsets, *, backend="auto"):
    """Multiply packed [T,K] rows by expert weights [E,N,K] in BF16.

    int32 offsets [E+1] define the contiguous rows of each expert. They start
    at zero, end at T, and may repeat for empty experts. The CUDA backend
    checks offset values on-device and reports violations as CUDA assertions.
    """
    if backend not in ("auto", "cuda", "torch"):
        raise ValueError("backend must be auto, cuda, or torch")
    if x.ndim != 2 or weight.ndim != 3 or x.shape[1] != weight.shape[2]:
        raise ValueError("grouped_gemm expects x=[T,K] and weight=[E,N,K]")
    if min(weight.shape) <= 0:
        raise ValueError("expert count and weight dimensions must be positive")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("grouped_gemm expects BF16 x and weight")
    if expert_offsets.shape != (weight.shape[0] + 1,) or expert_offsets.dtype != torch.int32:
        raise ValueError("expert_offsets must be int32 [E+1]")
    if x.device != weight.device or x.device != expert_offsets.device:
        raise ValueError("grouped_gemm tensors must share a device")

    training = torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad)
    supported = (x.is_cuda and not training
                 and torch.cuda.get_device_capability(x.device)[0] >= 8)
    if backend == "cuda" and not supported:
        raise ValueError("CUDA grouped_gemm requires SM80+ and forward inference")
    if backend != "torch" and supported and load_extension(required=backend == "cuda"):
        return torch.ops.dandan_ops.grouped_gemm(
            x.contiguous(), weight.contiguous(), expert_offsets.contiguous())

    offsets = expert_offsets.tolist()
    if (offsets[0] != 0 or offsets[-1] != x.shape[0]
            or any(lo > hi for lo, hi in zip(offsets, offsets[1:]))):
        raise ValueError("expert_offsets must be nondecreasing and span [0,T]")
    return torch.cat([
        F.linear(x[lo:hi], weight[e])
        for e, (lo, hi) in enumerate(zip(offsets, offsets[1:]))
    ])


def moe_ffn(x, gate_up_weight, down_weight, expert_ids, routing_weights, *, backend="auto"):
    """Run routed SwiGLU experts and return BF16 [T,K] in input token order.

    The BF16 weights are [E,2H,K] (gate followed by up) and [E,K,H].
    int32/int64 expert_ids and floating routing_weights have shape [T,top_k].
    Routing weights are used as supplied with FP32 weighting and summation.
    Every expert ID must be in [0,E). CUDA reports invalid IDs asynchronously.
    """
    if x.ndim != 2 or down_weight.ndim != 3 or gate_up_weight.ndim != 3:
        raise ValueError("expected x=[T,K], gate_up_weight=[E,2H,K], down_weight=[E,K,H]")
    tokens, k = x.shape
    experts, out_k, hidden = down_weight.shape
    if min(experts, k, hidden) <= 0 or out_k != k or gate_up_weight.shape != (experts, 2 * hidden, k):
        raise ValueError("incompatible MoE weight shapes")
    if expert_ids.ndim != 2 or expert_ids.shape[0] != tokens or routing_weights.shape != expert_ids.shape:
        raise ValueError("expert_ids and routing_weights must have shape [T,top_k]")
    top_k = expert_ids.shape[1]
    if not 1 <= top_k <= experts or expert_ids.numel() > torch.iinfo(torch.int32).max:
        raise ValueError("invalid top_k or too many routed rows")
    if expert_ids.dtype not in (torch.int32, torch.int64) or not routing_weights.is_floating_point():
        raise TypeError("expected integer expert_ids and floating routing_weights")
    if any(t.device != x.device for t in (gate_up_weight, down_weight, expert_ids, routing_weights)):
        raise ValueError("MoE FFN tensors must share a device")
    if any(t.dtype != torch.bfloat16 for t in (x, gate_up_weight, down_weight)):
        raise TypeError("MoE FFN activations and expert weights must be BF16")
    if backend == "cuda" and torch.is_grad_enabled() and any(
            t.requires_grad for t in (x, gate_up_weight, down_weight, routing_weights)):
        raise ValueError("CUDA moe_ffn requires forward inference")

    packed, offsets, gather_idx = moe_permute(x, expert_ids, experts, backend=backend)
    gate_up = grouped_gemm(packed, gate_up_weight, offsets, backend=backend)
    gate, up = gate_up.chunk(2, dim=-1)
    activation = silu_and_mul(gate, up, backend=backend)
    projected = grouped_gemm(activation, down_weight, offsets, backend=backend)
    return moe_combine(projected, routing_weights, gather_idx, top_k, backend=backend)


def grouped_gemm_w4a16_execution_info(x, packed_cache, scales, zeros, expert_offsets, slot_map,
                                      group_size=128, *, backend="auto"):
    if backend not in ("auto", "cuda", "torch"):
        raise ValueError("backend must be auto, cuda, or torch")
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("x must be [T,K]")
    if not isinstance(packed_cache, torch.Tensor) or packed_cache.ndim != 3 or packed_cache.dtype != torch.int32:
        raise TypeError("packed_cache must be [S,N,K/8] int32")
    if expert_offsets.dtype != torch.int32 or slot_map.dtype != torch.int32:
        raise TypeError("expert_offsets and slot_map must be int32")
    reason = None
    if not x.is_cuda:
        reason = "CUDA tensors required"
    elif x.dtype != torch.bfloat16:
        reason = "CUDA grouped W4A16 requires BF16 x"
    elif torch.is_grad_enabled() and x.requires_grad:
        reason = "autograd requires torch"
    if backend == "torch":
        reason = "explicit torch requested"
    elif reason is None and not load_extension(required=backend == "cuda"):
        reason = "CUDA extension unavailable"
    if reason is not None and backend == "cuda":
        raise ValueError(reason)
    return {"requested_backend": backend, "implementation": "torch" if reason else "cuda",
            "reason": reason or "supported inference input"}


def grouped_gemm_w4a16(x, packed_cache, scales, zeros, expert_offsets, slot_map,
                       group_size=128, *, backend="auto"):
    """Grouped INT4 GEMM with slot indirection for CPU-offloaded experts.

    x[T,K] BF16; packed_cache[S,N,K/8], scales/zeros[S,N,K/g]; expert_offsets[E+1]
    int32; slot_map[E] int32 maps each expert to a resident cache slot. The CUDA
    kernel reads slot_map on device (no D2H), so it is CUDA Graph safe. Decode is
    a register-dequant GEMV; prefill uses the same correct path.
    """
    info = grouped_gemm_w4a16_execution_info(x, packed_cache, scales, zeros, expert_offsets,
                                             slot_map, group_size, backend=backend)
    K, N = x.shape[1], packed_cache.shape[1]
    if info["implementation"] == "torch":
        offsets = expert_offsets.tolist()
        slots = slot_map.tolist()
        out = torch.empty(x.shape[0], N, device=x.device, dtype=x.dtype)
        for e, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
            if hi > lo:
                s = slots[e]
                weight = dequantize_int4(packed_cache[s], scales[s], zeros[s], K, group_size)
                out[lo:hi] = (x[lo:hi].float() @ weight.t()).to(x.dtype)
        return out
    xc = x.contiguous()
    pc, sc, zc = packed_cache.contiguous(), scales.contiguous(), zeros.contiguous()
    oc, smc = expert_offsets.contiguous(), slot_map.contiguous()
    experts = expert_offsets.numel() - 1
    avg_m = x.shape[0] / max(experts, 1)
    if avg_m >= 16:
        # Prefill: per-expert M is large enough that tensor-core MMA beats GEMV.
        return torch.ops.dandan_ops.grouped_w4a16_mma(xc, pc, sc, zc, oc, smc, int(group_size))
    return torch.ops.dandan_ops.grouped_w4a16_gemv(xc, pc, sc, zc, oc, smc, int(group_size))
