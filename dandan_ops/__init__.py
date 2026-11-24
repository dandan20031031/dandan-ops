"""Unified Python API for the final CUDA operators in this repository."""

from .functional import (
    gemm,
    gemm_execution_info,
    softmax,
    rms_norm,
    layer_norm,
    batch_norm_infer,
    flash_attention,
    flash_attention_execution_info,
    residual_rms_norm,
    silu_and_mul,
    elementwise_execution_info,
)
from .quantization import quantize_int4, dequantize_int4, pack_int4, unpack_int4
from .moe import grouped_gemm, moe_ffn
from .attention import (flash_attention_varlen, paged_attention,
                        flash_attention_varlen_execution_info, paged_attention_execution_info,
                        prepare_varlen_attention, prepare_paged_attention,
                        VarlenAttentionPlan, PagedAttentionPlan)

from .dsa import dsa_indexer, sparse_mla_prefill, sparse_mla_decode

__all__ = [
    "gemm",
    "gemm_execution_info",
    "softmax",
    "rms_norm",
    "layer_norm",
    "batch_norm_infer",
    "flash_attention",
    "flash_attention_execution_info",
    "flash_attention_varlen",
    "paged_attention",
    "dsa_indexer",
    "sparse_mla_prefill",
    "sparse_mla_decode",
    "flash_attention_varlen_execution_info",
    "paged_attention_execution_info",
    "prepare_varlen_attention",
    "prepare_paged_attention",
    "VarlenAttentionPlan",
    "PagedAttentionPlan",
    "residual_rms_norm",
    "silu_and_mul",
    "elementwise_execution_info",
    "quantize_int4",
    "dequantize_int4",
    "pack_int4",
    "unpack_int4",
    "grouped_gemm",
    "moe_ffn",
]
