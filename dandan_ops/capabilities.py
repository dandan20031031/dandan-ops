"""Machine-readable capability report.

The engine validates the installed binary once at startup instead of hardcoding
operator or shape names. The report is metadata only: no tensor is created and
nothing is benchmarked. ``contract_version`` is the single version from
``include/dandan_ops/version.h``.
"""
import json

import torch

from ._extension import _CONTRACT_VERSION, load_extension


def _device_report():
    if not torch.cuda.is_available():
        return {"available": False}
    index = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(index)
    return {"available": True, "name": torch.cuda.get_device_name(index),
            "sm": [major, minor], "architecture": f"sm{major}{minor}"}


def capabilities():
    """Return the capability report as a JSON string."""
    loaded = False
    version = None
    if load_extension():
        loaded = True
        try:
            version = int(torch.ops.dandan_ops.dandan_ops_contract_version())
        except (AttributeError, RuntimeError):
            version = None
    report = {
        "contract_version": version if version is not None else _CONTRACT_VERSION,
        "extension_loaded": loaded,
        "device": _device_report(),
        "linear": {"dtypes": ["float16", "bfloat16"], "w4a16": True,
                   "w4a16_group_size": "multiple_of_8", "w4a16_desc_act": False,
                   "layouts": "x=[tokens, in], weight=[out, in]"},
        "embedding": {"dtypes": ["float16", "bfloat16", "float32"],
                      "ids": ["int32", "int64"]},
        "norm": {"ops": ["rms_norm", "residual_rms_norm", "rms_norm_zero_centered",
                         "residual_rms_norm_zero_centered", "rms_norm_gated"],
                 "dtypes": ["float16", "bfloat16", "float32"],
                 "zero_centered": "qwen3_6 (1+weight), FP32 multiply rounded once"},
        "gating": {"ops": ["sigmoid_mul", "silu_and_mul"], "dtypes": ["float16", "bfloat16"]},
        "data": {"ops": ["rope", "residual_add", "embedding"],
                 "rope_layout": "split_half", "rotary_dim": "full_or_partial"},
        "attention": {"head_dim": [64, 128, 256], "block_size": "any",
                      "max_context": 65535,
                      "modes": ["dense_prefill", "packed_varlen", "paged_decode"],
                      "paged_prefill": False},
        "sampling": {"modes": ["greedy"], "graph_safe": ["greedy"]},
        "moe": {"grouped_gemm": True, "moe_ffn": True, "router_topk": True,
                "permute": True, "combine": True, "grouped_gemm_w4a16": True,
                "slot_indirection": True, "router_max_experts": 256},
        "gdn": {"modes": ["conv_update", "recurrent_decode", "causal_conv", "chunk_prefill"],
                "state_dtype": "float32", "conv_state_dtype": "bfloat16",
                "head_dim": [64, 128], "chunk_size": 64},
        "dtypes": ["float16", "bfloat16"],
    }
    return json.dumps(report, sort_keys=True)
