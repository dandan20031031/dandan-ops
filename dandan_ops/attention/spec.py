"""Shared validation, option parsing and backend routing for attention."""
import math
import operator

import torch

from .._extension import load_extension

_INT_MAX = 2 ** 31 - 1

def _integer(value, name, minimum=0, maximum=_INT_MAX):
    try:
        if isinstance(value, bool):
            raise TypeError
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} outside [{minimum}, {maximum}]")
    return value

def _options(scale, window_size, softcap, causal, d):
    scale = d**-0.5 if scale is None else float(scale)
    if not math.isfinite(scale) or abs(scale) > torch.finfo(torch.float32).max:
        raise ValueError("scale must be finite and representable as FP32")
    window = -1 if window_size is None else _integer(window_size, "window_size", 1)
    if window > 0 and not causal:
        raise ValueError("window_size requires causal attention")
    cap = 0.0 if softcap is None else float(softcap)
    if softcap is not None and (not math.isfinite(cap) or not torch.finfo(torch.float32).tiny <= cap <= torch.finfo(torch.float32).max):
        raise ValueError("softcap must be positive, finite and representable as FP32")
    return scale, window, cap

def _tensors(q, k, v, qrank, krank, kv_head_axis):
    if any(not isinstance(t, torch.Tensor) for t in (q, k, v)):
        raise ValueError("q, k and v must be tensors")
    if q.ndim != qrank or k.ndim != krank or v.shape != k.shape:
        raise ValueError("invalid attention ranks or matching K/V shapes")
    if qrank == 4 and any(size == 0 for t in (q, k, v) for size in t.shape):
        raise ValueError("attention dimensions must be non-empty")
    if any(t.device != q.device or t.dtype != q.dtype for t in (k, v)):
        raise ValueError("attention tensors must share dtype and device")
    if not q.is_floating_point():
        raise ValueError("attention requires floating-point tensors")
    if q.shape[1] <= 0 or k.shape[kv_head_axis] <= 0 or q.shape[-1] <= 0 or k.shape[-1] != q.shape[-1] or q.shape[1] % k.shape[kv_head_axis]:
        raise ValueError("invalid GQA head dimensions")

def _route(q, k, v, backend, batches):
    if backend not in ("auto", "cuda", "torch"):
        raise ValueError("attention backend must be auto, cuda, or torch")
    reason = None
    if backend == "torch":
        reason = "explicit torch requested"
    elif (not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16)
          or q.shape[-1] not in (64, 128, 256)
          or (q.is_cuda and torch.cuda.get_device_capability(q.device)[0] < 8)):
        reason = "CUDA attention requires SM80+, FP16/BF16 and head_dim=64,128,256"
    elif torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        reason = "CUDA attention requires forward inference"
    elif max(q.numel(), k.numel()) > _INT_MAX or batches * q.shape[1] > 65535:
        reason = "CUDA attention index/grid range exceeded"
    elif not load_extension(required=backend == "cuda"):
        reason = "CUDA extension unavailable"
    if reason is not None and backend == "cuda":
        raise ValueError(reason)
    route = "cuda" if reason is None else "torch"
    copies = [i for i, t in enumerate((q, k, v)) if not t.is_contiguous() or t.data_ptr() % 16] if route == "cuda" else []
    return {"requested_backend": backend, "implementation": route,
            "reason": reason or "supported inference input", "input_copies": copies}

def _aligned(x):
    x = x.contiguous()
    return x.clone() if x.data_ptr() % 16 else x
