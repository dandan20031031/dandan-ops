"""BF16 grouped matrix multiplication and single-device SwiGLU experts."""
import torch
import torch.nn.functional as F

from ._extension import load_extension
from .elementwise import silu_and_mul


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

    sorted_ids, order = expert_ids.reshape(-1).sort(stable=True)
    boundaries = torch.arange(experts + 1, dtype=sorted_ids.dtype, device=x.device)
    offsets = torch.searchsorted(sorted_ids, boundaries, out_int32=True)
    packed = x.index_select(0, order // top_k)
    gate_up = grouped_gemm(packed, gate_up_weight, offsets, backend=backend)
    gate, up = gate_up.chunk(2, dim=-1)
    activation = silu_and_mul(gate, up, backend=backend)
    projected = grouped_gemm(activation, down_weight, offsets, backend=backend)
    restored = torch.empty_like(projected).index_copy(0, order, projected)
    return (restored.reshape(tokens, top_k, k).float() * routing_weights.float().unsqueeze(-1)).sum(1).to(x.dtype)
