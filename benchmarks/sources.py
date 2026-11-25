"""Source file lists recorded in benchmark and wheel reports.

Kept in one place so moving or splitting a module cannot leave a report
pointing at a path that no longer exists.
"""

ATTENTION_PYTHON = (
    "dandan_ops/attention/__init__.py",
    "dandan_ops/attention/api.py",
    "dandan_ops/attention/plan.py",
    "dandan_ops/attention/reference.py",
    "dandan_ops/attention/spec.py",
)

ATTENTION_DENSE = ATTENTION_PYTHON + (
    "dandan_ops/csrc/attention/device/flash_inference.cu",
    "include/dandan_ops/attention/kernel/decode.cuh",
    "include/dandan_ops/attention/kernel/sm80_prefill.cuh",
)

ATTENTION_SPARSE = ATTENTION_PYTHON + (
    "dandan_ops/attention/indexer.py",
    "dandan_ops/csrc/attention/device/sparse_mla.cu",
    "include/dandan_ops/attention/kernel/decode.cuh",
    "include/dandan_ops/attention/kernel/sparse_mla.cuh",
)
