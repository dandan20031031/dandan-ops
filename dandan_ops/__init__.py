"""Unified Python API for the CUDA operators in this repository."""

from .functional import gemm, gemm_execution_info, w4a16_gemm, w4a16_gemm_execution_info
from .elementwise import (softmax, rms_norm, layer_norm, batch_norm_infer,
                          residual_rms_norm, silu_and_mul, elementwise_execution_info,
                          rms_norm_zero_centered, residual_rms_norm_zero_centered,
                          rms_norm_gated, sigmoid_mul)
from .data import embedding, residual_add, rope, data_execution_info
from .sampling import sample, sampling_execution_info
from .moe import (grouped_gemm, moe_ffn, moe_router_topk, moe_router_topk_execution_info,
                  moe_permute, moe_permute_execution_info, moe_combine, moe_combine_execution_info,
                  grouped_gemm_w4a16, grouped_gemm_w4a16_execution_info)
from .attention import (flash_attention, flash_attention_execution_info,
                        flash_attention_varlen, paged_attention,
                        flash_attention_varlen_execution_info, paged_attention_execution_info,
                        prepare_varlen_attention, prepare_paged_attention,
                        VarlenAttentionPlan, PagedAttentionPlan)

from .attention import dsa_indexer, sparse_mla_prefill, sparse_mla_decode
from .gdn import gdn_conv_update, gdn_recurrent, GDNState, gdn_causal_conv, gdn_chunk_prefill
from .quantization import pack_int4, unpack_int4, dequantize_int4, validate_int4_state, from_gptq
from .quantized_linear import QuantizedLinear
from .capabilities import capabilities

__all__ = [
    "gemm",
    "gemm_execution_info",
    "w4a16_gemm",
    "w4a16_gemm_execution_info",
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
    "gdn_conv_update",
    "gdn_recurrent",
    "GDNState",
    "gdn_causal_conv",
    "gdn_chunk_prefill",
    "flash_attention_varlen_execution_info",
    "paged_attention_execution_info",
    "prepare_varlen_attention",
    "prepare_paged_attention",
    "VarlenAttentionPlan",
    "PagedAttentionPlan",
    "residual_rms_norm",
    "silu_and_mul",
    "rms_norm_zero_centered",
    "residual_rms_norm_zero_centered",
    "rms_norm_gated",
    "sigmoid_mul",
    "elementwise_execution_info",
    "embedding",
    "residual_add",
    "rope",
    "data_execution_info",
    "sample",
    "sampling_execution_info",
    "grouped_gemm",
    "moe_ffn",
    "moe_router_topk",
    "moe_router_topk_execution_info",
    "moe_permute",
    "moe_permute_execution_info",
    "moe_combine",
    "moe_combine_execution_info",
    "grouped_gemm_w4a16",
    "grouped_gemm_w4a16_execution_info",
    "pack_int4",
    "unpack_int4",
    "dequantize_int4",
    "validate_int4_state",
    "from_gptq",
    "QuantizedLinear",
    "capabilities",
]
