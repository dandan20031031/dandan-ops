"""INT4 weight storage shared with the engine's quantization bridge.

Layout (row-major ``[out_features, in_features]``): eight consecutive K values
are packed per int32 word, low nibble first, so word ``t`` holds
``k = 8*t .. 8*t+7``. Scales and zero points are one value per K group. All
values are unsigned ``q + 8``; a zero point of 8 is therefore symmetric.
"""
import torch
import torch.nn.functional as F


def _check_group_size(group_size):
    if (not isinstance(group_size, int) or isinstance(group_size, bool)
            or group_size <= 0 or group_size % 8):
        raise ValueError("group_size must be a positive multiple of 8")


def pack_int4(qweight):
    """Pack ``[N, K]`` uint8 values in ``[0, 15]`` into ``[N, ceil(K/8)]`` int32."""
    if not isinstance(qweight, torch.Tensor):
        raise TypeError("qweight must be a Tensor")
    if qweight.ndim != 2 or min(qweight.shape) <= 0:
        raise ValueError("qweight must be a non-empty 2D tensor")
    if qweight.dtype != torch.uint8:
        raise TypeError("qweight must be uint8")
    if torch.any(qweight > 15):
        raise ValueError("qweight values must be in [0, 15]")
    n, k = qweight.shape
    packed_k = (k + 7) // 8
    padded_k = packed_k * 8
    if padded_k != k:
        qweight = F.pad(qweight, (0, padded_k - k))
    packed = torch.zeros((n, packed_k), dtype=torch.int64, device=qweight.device)
    for nibble in range(8):
        packed |= qweight[:, nibble::8].to(torch.int64) << (4 * nibble)
    return packed.to(torch.int32)


def unpack_int4(packed, original_k=None):
    """Expand int32 words back to ``[N, K]`` uint8 values in ``[0, 15]``."""
    if not isinstance(packed, torch.Tensor):
        raise TypeError("packed must be a Tensor")
    if packed.ndim != 2 or min(packed.shape) <= 0:
        raise ValueError("packed must be a non-empty 2D tensor")
    if packed.dtype != torch.int32:
        raise TypeError("packed must be int32")
    values = [((packed >> (4 * nibble)) & 0xF) for nibble in range(8)]
    q = torch.stack(values, dim=-1).reshape(packed.shape[0], -1).to(torch.uint8)
    if original_k is None:
        return q
    if (not isinstance(original_k, int) or isinstance(original_k, bool)
            or original_k <= 0 or (original_k + 7) // 8 != packed.shape[1]):
        raise ValueError("invalid original_k")
    return q[:, :original_k]


def validate_int4_state(packed, scales, zeros, in_features, group_size=64, *, values=False):
    """Check the packed storage contract without touching device values."""
    _check_group_size(group_size)
    if (not isinstance(in_features, int) or isinstance(in_features, bool)
            or in_features <= 0):
        raise ValueError("in_features must be a positive integer")
    for tensor, name, dtype in ((packed, "packed_weight", torch.int32),
                                (scales, "scales", torch.float32),
                                (zeros, "zeros", torch.int32)):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
            raise TypeError(f"{name} must be a {dtype} Tensor")
        if tensor.ndim != 2 or min(tensor.shape) <= 0:
            raise ValueError(f"{name} must be a non-empty 2D tensor")
        if tensor.device.type not in ("cpu", "cuda"):
            raise ValueError(f"{name} must be on CPU or CUDA")
    n = packed.shape[0]
    if packed.shape[1] != (in_features + 7) // 8:
        raise ValueError("invalid packed weight shape")
    expected = (n, (in_features + group_size - 1) // group_size)
    if scales.shape != expected or zeros.shape != expected:
        raise ValueError("invalid scales or zeros shape")
    if packed.device != scales.device or packed.device != zeros.device:
        raise ValueError("quantization tensors must share a device")
    if values:
        if not bool((torch.isfinite(scales) & (scales > 0)).all()):
            raise ValueError("scales must be finite and strictly positive")
        if not bool(((zeros >= 0) & (zeros <= 15)).all()):
            raise ValueError("zero points must be in [0,15]")


def dequantize_int4(packed, scales, zeros, original_k, group_size=64):
    """Restore an FP32 ``[N, K]`` weight from packed INT4 storage."""
    validate_int4_state(packed, scales, zeros, original_k, group_size)
    q = unpack_int4(packed, original_k).float()
    groups = (original_k + group_size - 1) // group_size
    out = torch.empty((q.shape[0], original_k), dtype=torch.float32, device=q.device)
    for group in range(groups):
        start = group * group_size
        end = min(start + group_size, original_k)
        out[:, start:end] = (q[:, start:end] - zeros[:, group].float().unsqueeze(1)) \
            * scales[:, group].unsqueeze(1)
    return out


def from_gptq(qweight, scales, qzeros, *, group_size=128, g_idx=None, zeros_offset=0):
    """Convert GPTQ checkpoint tensors to the library INT4 storage contract.

    GPTQ layout: ``qweight`` int32 ``[K/8, N]`` (8 K-values per word, low nibble
    first), ``scales`` ``[K/g, N]``, ``qzeros`` int32 ``[K/g, ceil(N/8)]`` (8
    N-values per word). The library layout is ``packed [N, K/8]``, ``scales [N,
    K/g]`` FP32, ``zeros [N, K/g]`` int32. Because both pack 8 consecutive K
    values low-nibble-first, ``qweight`` converts by a pure transpose.

    ``zeros_offset`` corrects checkpoints that store ``zero - 1`` (legacy
    AutoGPTQ); pass 1 for those, 0 (default) for direct zero points. ``g_idx``
    with a non-identity permutation (desc_act) is rejected: it needs per-column
    group indirection in the kernel, so use a desc_act=False checkpoint.
    """
    _check_group_size(group_size)
    if not isinstance(qweight, torch.Tensor) or qweight.dtype != torch.int32 or qweight.ndim != 2:
        raise TypeError("qweight must be a 2D int32 tensor [K/8, N]")
    if not isinstance(scales, torch.Tensor) or scales.ndim != 2 or not scales.is_floating_point():
        raise TypeError("scales must be a 2D floating tensor [K/g, N]")
    if not isinstance(qzeros, torch.Tensor) or qzeros.dtype != torch.int32 or qzeros.ndim != 2:
        raise TypeError("qzeros must be a 2D int32 tensor [K/g, ceil(N/8)]")
    k_words, n = qweight.shape
    original_k = k_words * 8
    if original_k % group_size:
        raise ValueError("in_features must be divisible by group_size for GPTQ conversion")
    groups = original_k // group_size
    if scales.shape != (groups, n):
        raise ValueError("scales shape must be [K/g, N]")
    if qzeros.shape != (groups, (n + 7) // 8):
        raise ValueError("qzeros shape must be [K/g, ceil(N/8)]")
    if qweight.device != scales.device or qweight.device != qzeros.device:
        raise ValueError("GPTQ tensors must share a device")
    if g_idx is not None:
        if not isinstance(g_idx, torch.Tensor) or g_idx.numel() != original_k:
            raise ValueError("g_idx must have K elements")
        identity = torch.arange(original_k, device=g_idx.device, dtype=g_idx.dtype)
        if not torch.equal(g_idx.to(identity.dtype), identity):
            raise NotImplementedError(
                "desc_act (non-identity g_idx) is not supported; use a desc_act=False checkpoint")

    packed = qweight.t().contiguous()
    sc = scales.t().to(torch.float32).contiguous()
    z = torch.stack([(qzeros >> (4 * nibble)) & 0xF for nibble in range(8)], dim=-1)
    z = z.reshape(groups, -1)[:, :n]
    z = (z.to(torch.int32) + int(zeros_offset)).t().contiguous()
    validate_int4_state(packed, sc, z, original_k, group_size)
    return packed, sc, z
