"""INT4 weight-only Linear with a stable storage contract.

The public surface (constructor arguments, ``dequantize``, ``storage_bytes`` and
the forward signature) is what the engine's quantization bridge targets. The
CUDA W4A16 kernel replaces the dequantize-then-GEMM baseline below; callers do
not change.
"""
import torch

from .quantization import dequantize_int4, validate_int4_state


class QuantizedLinear(torch.nn.Module):
    """Linear over packed INT4 weights with per-group scales and zero points."""

    def __init__(self, packed, scales, zeros, in_features, group_size=64, bias=None,
                 backend="torch"):
        super().__init__()
        validate_int4_state(packed, scales, zeros, in_features, group_size)
        if backend not in ("torch", "cuda"):
            raise ValueError("backend must be torch or cuda")
        if backend == "cuda":
            raise NotImplementedError(
                "the W4A16 CUDA kernel is not implemented yet; pass backend='torch'")
        self.in_features = int(in_features)
        self.out_features = packed.shape[0]
        self.group_size = group_size
        self.backend = backend
        self.register_buffer("packed_weight", packed.contiguous())
        self.register_buffer("scales", scales.contiguous())
        self.register_buffer("zeros", zeros.contiguous())
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = bias

    @property
    def storage_bytes(self):
        return (self.packed_weight.numel() * self.packed_weight.element_size()
                + self.scales.numel() * self.scales.element_size()
                + self.zeros.numel() * self.zeros.element_size())

    def dequantize(self):
        """Return an FP32 ``[out_features, in_features]`` weight."""
        return dequantize_int4(self.packed_weight, self.scales, self.zeros,
                               self.in_features, self.group_size)

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError("input feature dimension does not match quantized Linear")
        weight = self.dequantize().to(x.dtype)
        return torch.nn.functional.linear(x, weight, self.bias)
