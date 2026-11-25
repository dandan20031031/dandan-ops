"""Token sampling: deterministic greedy on the device, torch reference otherwise.

The CUDA path keeps the selected ids on the GPU so a decode step can be
captured in a CUDA Graph. Temperature/top-k/top-p sampling is stateful (RNG) and
runs through the PyTorch reference; a graph-safe RNG is a separate operator.
"""
import torch

from ._extension import load_extension

_INT_MAX = 2**31 - 1


def _greedy(temperature, top_k, top_p):
    return temperature <= 0 and top_k <= 0 and top_p >= 1.0


def _validate(logits, temperature, top_k, top_p):
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
        raise ValueError("sample expects logits=[rows, vocab]")
    if not logits.is_floating_point():
        raise TypeError("sample logits must be floating point")
    if logits.shape[0] == 0 or logits.shape[1] == 0:
        raise ValueError("sample logits must be non-empty")
    if logits.numel() > _INT_MAX:
        raise ValueError("sample logits exceed the CUDA index range")
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")


def sampling_execution_info(logits, temperature=0.0, top_k=0, top_p=1.0, *, backend="auto"):
    """Explain sampling routing without drawing a token."""
    _validate(logits, temperature, top_k, top_p)
    if backend not in ("auto", "cuda", "torch"):
        raise ValueError("backend must be auto, cuda, or torch")
    if backend == "torch":
        return {"requested_backend": backend, "implementation": "torch",
                "reason": "explicit torch requested", "mode": "reference"}
    if not _greedy(temperature, top_k, top_p):
        reason = "CUDA sample supports greedy only; use backend='torch'"
        if backend == "cuda":
            raise ValueError(reason)
        return {"requested_backend": backend, "implementation": "torch",
                "reason": reason, "mode": "reference"}
    reason = None
    if not logits.is_cuda:
        reason = "CUDA tensors required"
    elif not load_extension():
        reason = "CUDA extension unavailable"
    if reason is not None and backend == "cuda":
        raise ValueError(reason)
    if reason is not None:
        return {"requested_backend": backend, "implementation": "torch",
                "reason": reason, "mode": "argmax"}
    return {"requested_backend": backend, "implementation": "cuda",
            "reason": "supported inference input", "mode": "greedy"}


def _reference(logits, temperature, top_k, top_p):
    if _greedy(temperature, top_k, top_p):
        return logits.argmax(dim=-1)
    scores = logits / temperature
    if top_k > 0:
        values, _ = torch.topk(scores, min(top_k, scores.shape[-1]), dim=-1)
        scores = scores.masked_fill(scores < values[:, -1:], float("-inf"))
    if top_p < 1.0:
        ordered, order = torch.sort(scores, descending=True, dim=-1)
        probabilities = torch.softmax(ordered, dim=-1)
        remove = probabilities.cumsum(dim=-1) - probabilities > top_p
        scores = torch.full_like(scores, float("-inf")).scatter(
            1, order, ordered.masked_fill(remove, float("-inf")))
    return torch.multinomial(torch.softmax(scores, dim=-1), num_samples=1).squeeze(-1)


def sample(logits, temperature=0.0, top_k=0, top_p=1.0, *, backend="auto"):
    """Return ``int64 [rows]`` token ids.

    Greedy ties resolve to the lowest index and NaN wins over finite values,
    matching ``torch.argmax``.
    """
    info = sampling_execution_info(logits, temperature, top_k, top_p, backend=backend)
    if info["implementation"] == "cuda":
        return torch.ops.dandan_ops.sample(logits.contiguous(), 0.0, 0, 1.0)
    return _reference(logits, temperature, top_k, top_p)
