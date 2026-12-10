"""Shape-preserving data operators: embedding lookup, RoPE and residual add.

``backend="auto"`` uses the compiled CUDA kernel when the input supports it and
falls back to PyTorch otherwise; ``cuda`` rejects unsupported input instead of
falling back; ``torch`` forces the reference path. Kernels return fresh
tensors and never mutate their inputs.
"""
import torch
import torch.nn.functional as F

from ._extension import load_extension

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_LOWP = (torch.float16, torch.bfloat16)
_INT_MAX = 2**31 - 1


def _backend(value):
    if value not in ("auto", "cuda", "torch"):
        raise ValueError("backend must be auto, cuda, or torch")


def _tensor(value, name):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    return value


def _contiguous(tensor):
    return tensor if tensor.is_contiguous() else tensor.contiguous()


def _route(reason, backend):
    """Return (implementation, reason) for a metadata-only routing decision."""
    if backend == "torch":
        return "torch", "explicit torch requested"
    if reason is None:
        return "cuda", "supported inference input"
    if backend == "cuda":
        raise ValueError(reason)
    return "torch", reason


def data_execution_info(op, *tensors, backend="auto", rotary_dim=None):
    """Explain routing and input copies without executing an operator.

    ``op`` is one of ``embedding``, ``residual_add`` or ``rope``. Tensor
    arguments follow the public signature order, so ``rope`` takes
    ``(q, k, cos, sin)``.
    """
    _backend(backend)
    if op == "embedding":
        weight, ids = (_tensor(t, f"input {i}") for i, t in enumerate(tensors))
        reason = _embedding_reason(weight, ids)
    elif op == "residual_add":
        x, residual = (_tensor(t, f"input {i}") for i, t in enumerate(tensors))
        reason = _residual_reason(x, residual)
    elif op == "rope":
        q, k, cos, sin = (_tensor(t, f"input {i}") for i, t in enumerate(tensors))
        reason = _rope_reason(q, k, cos, sin, rotary_dim)
    else:
        raise ValueError(f"unknown data operator: {op}")
    implementation, reason = _route(reason, backend)
    copies = []
    if implementation == "cuda":
        for index, tensor in enumerate(tensors):
            if tensor.is_floating_point() and not tensor.is_contiguous():
                copies.append(index)
    return {"requested_backend": backend, "implementation": implementation,
            "reason": reason, "input_copies": copies}


def _embedding_reason(weight, ids):
    if weight.ndim != 2 or min(weight.shape) <= 0:
        raise ValueError("embedding weight must be a non-empty [rows, dim] tensor")
    if ids.ndim != 1:
        raise ValueError("embedding ids must be a 1D tensor")
    if ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("embedding ids must be int32 or int64")
    if ids.device != weight.device:
        raise ValueError("embedding ids and weight must share a device")
    if weight.device.type != "cuda":
        return "CUDA tensors required"
    if weight.dtype not in _DTYPES:
        return "CUDA embedding requires FP16, BF16 or FP32"
    if weight.numel() > _INT_MAX:
        return "CUDA index range exceeded"
    if not load_extension():
        return "CUDA extension unavailable"
    return None


def _residual_reason(x, residual):
    if x.shape != residual.shape or x.dtype != residual.dtype:
        raise ValueError("residual_add expects matching shape and dtype")
    if x.device != residual.device:
        raise ValueError("residual_add inputs must share a device")
    if x.device.type != "cuda":
        return "CUDA tensors required"
    if x.dtype not in _DTYPES:
        return "CUDA residual_add requires FP16, BF16 or FP32"
    if x.numel() > _INT_MAX:
        return "CUDA index range exceeded"
    if not load_extension():
        return "CUDA extension unavailable"
    return None


def _rope_reason(q, k, cos, sin, rotary_dim):
    if q.ndim != 3 or k.ndim != 3:
        raise ValueError("rope expects q=[tokens, heads, dim]")
    if q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2]:
        raise ValueError("rope q and k must share tokens and head_dim")
    if q.dtype != k.dtype or q.device != k.device:
        raise ValueError("rope q and k must share dtype and device")
    if cos.dim() != 2 or cos.shape != sin.shape or cos.shape[0] != q.shape[0]:
        raise ValueError("rope cos/sin must be [tokens, rotary_dim/2] tables")
    if cos.device != q.device:
        raise ValueError("rope cos/sin must be on the q device")
    rotary = q.shape[2] if rotary_dim is None else int(rotary_dim)
    if rotary <= 0 or rotary % 2 or rotary > q.shape[2]:
        raise ValueError("rotary_dim must be a positive even value no larger than head_dim")
    if cos.shape[1] * 2 != rotary:
        raise ValueError("cos/sin width must equal rotary_dim/2")
    if q.device.type != "cuda":
        return "CUDA tensors required"
    if q.dtype not in _LOWP:
        return "CUDA rope requires FP16 or BF16"
    if not load_extension():
        return "CUDA extension unavailable"
    return None


def embedding(weight, ids, *, backend="auto"):
    """Row gather: ``weight[ids]`` with FP16/BF16/FP32 weights."""
    info = data_execution_info("embedding", weight, ids, backend=backend)
    if info["implementation"] == "cuda":
        return torch.ops.dandan_ops.embedding(_contiguous(weight), ids.contiguous())
    return F.embedding(ids.long(), weight)


def residual_add(x, residual, *, backend="auto"):
    """Element-wise ``x + residual``; step 9 of a decoder layer."""
    info = data_execution_info("residual_add", x, residual, backend=backend)
    if info["implementation"] == "cuda":
        return torch.ops.dandan_ops.residual_add(_contiguous(x), _contiguous(residual))
    return x + residual


def _rope_reference(q, k, cos, sin, rotary):
    half = rotary // 2

    def apply(x):
        low = x[..., :half]
        high = x[..., half:rotary]
        table = cos.unsqueeze(-2)
        sine = sin.unsqueeze(-2)
        rotated = torch.cat((low * table - high * sine, low * sine + high * table), dim=-1)
        if rotary == x.shape[-1]:
            return rotated
        return torch.cat((rotated, x[..., rotary:]), dim=-1)

    return apply(q), apply(k)


def rope(q, k, cos, sin, *, rotary_dim=None, backend="auto"):
    """Split-half RoPE over ``rotary_dim`` (default: full ``head_dim``).

    Returns fresh ``(q, k)`` tensors. ``cos``/``sin`` are
    ``[tokens, rotary_dim/2]`` tables shared by all heads; the CUDA path
    converts them to FP32 once per call.
    """
    info = data_execution_info("rope", q, k, cos, sin, backend=backend,
                               rotary_dim=rotary_dim)
    rotary = q.shape[-1] if rotary_dim is None else int(rotary_dim)
    if info["implementation"] == "torch":
        return _rope_reference(q, k, cos, sin, rotary)
    if cos.dtype == sin.dtype and cos.dtype in _DTYPES:
        cos_t, sin_t = _contiguous(cos), _contiguous(sin)
    else:
        cos_t, sin_t = cos.float().contiguous(), sin.float().contiguous()
    return torch.ops.dandan_ops.rope(_contiguous(q), _contiguous(k), cos_t, sin_t, rotary)
