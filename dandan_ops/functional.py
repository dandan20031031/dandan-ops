import torch
import torch.nn.functional as F
from ._extension import load_extension
from ._dispatch import measured_route
from .quantization import dequantize_int4

def _matrix(x, name):
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError(f"{name} must be a 2D tensor")
    if x.numel() == 0:
        raise ValueError(f"{name} must be non-empty")


def _supports_tma(a, weight):
    return (
        torch.cuda.get_device_capability(a.device) == (12, 0)
        and a.shape[0] % 128 == 0
        and weight.shape[0] % 64 == 0
        and a.shape[1] % 64 == 0
        and a.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
    )


def gemm_execution_info(a, b, *, weight_transposed=False, backend="auto"):
    """Return the selected implementation and reason without executing GEMM."""
    _matrix(a, "a"); _matrix(b, "b")
    if backend not in ("auto", "cuda", "tma", "torch"):
        raise ValueError("backend must be auto, cuda, tma, or torch")
    if a.device != b.device or a.dtype != b.dtype:
        raise ValueError("GEMM inputs must have the same dtype and device")
    if a.shape[1] != b.shape[1 if weight_transposed else 0]:
        raise ValueError("incompatible GEMM dimensions")
    training = torch.is_grad_enabled() and (a.requires_grad or b.requires_grad)
    supported = (a.is_cuda and a.dtype in (torch.float16, torch.bfloat16) and not training
                 and torch.cuda.get_device_capability(a.device)[0] >= 8)
    def info(route, reason):
        inputs = (a, b if weight_transposed else b.t())
        copies = [i for i, t in enumerate(inputs) if not t.is_contiguous()] if route != "torch" else []
        return {"requested_backend": backend, "implementation": route, "reason": reason,
                "input_copies": copies}
    if backend == "torch":
        return info("torch", "explicit torch requested")
    if backend == "auto" and not supported:
        return info("torch", "device/dtype/autograd requires torch")
    if not supported:
        raise ValueError("custom HGEMM requires CUDA SM80+, FP16/BF16 inputs, and forward inference")
    if (backend == "auto" and weight_transposed
            and a.is_contiguous() and b.is_contiguous()):
        route = measured_route("dense", a.shape[0], b.shape[0], a.shape[1], a.device, a.dtype)
        if route and (route != "tma" or (a.data_ptr() % 16 == 0 and b.data_ptr() % 16 == 0)):
            if route == "torch" or load_extension():
                return info(route, "offline measured profile")
    if not load_extension(required=backend != "auto"):
        return info("torch", "CUDA extension unavailable")
    bt = b if weight_transposed else b.t()
    use_tma = backend == "tma" or (backend == "auto" and _supports_tma(a, bt))
    return info("tma" if use_tma else "cuda", "explicit request" if backend != "auto" else "unprofiled supported-shape default")


def gemm(a, b, *, weight_transposed=False, backend="auto"):
    """BF16/FP16 GEMM, a=[M,K], b=[K,N] or weight_transposed=True b=[N,K].

    auto uses exact-shape offline measurements in their matching environment,
    then the original support-based default. cuda/tma/torch force a backend.
    """
    route = gemm_execution_info(a, b, weight_transposed=weight_transposed, backend=backend)["implementation"]
    if route == "torch":
        return a @ (b.t() if weight_transposed else b)
    a = a.contiguous()
    bt = (b if weight_transposed else b.t()).contiguous()
    op = torch.ops.dandan_ops.hgemm_tma if route == "tma" else torch.ops.dandan_ops.hgemm
    return op(a, bt)


def w4a16_gemm_execution_info(x, packed, scales, zeros, group_size=128, *, backend="auto"):
    """Return the W4A16 implementation and reason without executing."""
    if backend not in ("auto", "cuda", "torch"):
        raise ValueError("backend must be auto, cuda, or torch")
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or not x.is_floating_point():
        raise ValueError("x must be a 2D floating tensor [M,K]")
    if not isinstance(packed, torch.Tensor) or packed.ndim != 2 or packed.dtype != torch.int32:
        raise TypeError("packed must be [N,K/8] int32")
    if not isinstance(group_size, int) or group_size <= 0 or group_size % 8:
        raise ValueError("group_size must be a positive multiple of 8")
    K, N = x.shape[1], packed.shape[0]
    if packed.shape[1] != (K + 7) // 8:
        raise ValueError("packed K/8 mismatch")
    groups = (K + group_size - 1) // group_size
    if scales.shape != (N, groups) or zeros.shape != (N, groups):
        raise ValueError("scales/zeros must be [N,K/g]")
    reason = None
    if not x.is_cuda:
        reason = "CUDA tensors required"
    elif x.dtype != torch.bfloat16:
        reason = "CUDA W4A16 requires BF16 activations"
    elif torch.is_grad_enabled() and x.requires_grad:
        reason = "autograd requires torch"
    elif torch.cuda.get_device_capability(x.device)[0] < 8:
        reason = "CUDA W4A16 requires SM80+"
    if backend == "torch":
        reason = "explicit torch requested"
    elif reason is None and not load_extension(required=backend == "cuda"):
        reason = "CUDA extension unavailable"
    if reason is not None and backend == "cuda":
        raise ValueError(reason)
    return {"requested_backend": backend, "implementation": "torch" if reason else "cuda",
            "reason": reason or "supported inference input"}


def w4a16_gemm(x, packed, scales, zeros, group_size=128, *, backend="auto"):
    """INT4 weight-only GEMM: x[M,K] @ dequant(packed[N,K/8])[N,K]^T -> [M,N].

    Decode (M<=8) uses a register-dequant GEMV (the bandwidth-bound path); prefill
    expands weights with a fast dequant kernel and reuses the BF16 GEMM, chunked
    over N to bound temporary memory. scales FP32 [N,K/g], zeros int32 [N,K/g].
    """
    info = w4a16_gemm_execution_info(x, packed, scales, zeros, group_size, backend=backend)
    K, N = x.shape[1], packed.shape[0]
    if info["implementation"] == "torch":
        weight = dequantize_int4(packed, scales, zeros, K, group_size).to(x.dtype)
        return F.linear(x, weight)
    xc = x.contiguous()
    pc, sc, zc = packed.contiguous(), scales.contiguous(), zeros.contiguous()
    if x.shape[0] <= 8:
        return torch.ops.dandan_ops.w4a16_gemv(xc, pc, sc, zc, int(group_size))
    if x.shape[0] <= 256:
        # Small prefill: fused dequant+mma avoids the global dequant round-trip.
        return torch.ops.dandan_ops.w4a16_gemm_mma(xc, pc, sc, zc, int(group_size))
    y = torch.empty(x.shape[0], N, device=x.device, dtype=x.dtype)
    chunk = 8192
    for n0 in range(0, N, chunk):
        n1 = min(n0 + chunk, N)
        weight = torch.ops.dandan_ops.w4a16_dequant(
            pc[n0:n1].contiguous(), sc[n0:n1].contiguous(), zc[n0:n1].contiguous(), K, int(group_size))
        y[:, n0:n1] = gemm(xc, weight, weight_transposed=True, backend="auto")
    return y
