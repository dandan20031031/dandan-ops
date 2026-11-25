"""Public attention entry points: dense, packed varlen and paged decode."""
import torch

from .plan import PagedAttentionPlan, VarlenAttentionPlan
from .reference import _reference
from .spec import _aligned, _integer, _options, _route, _tensors

def flash_attention_execution_info(q, k, v, causal=False, scale=None, backend="auto", query_start=0,
                                   *, window_size=None, softcap=None):
    """Dense Q=[B,Hq,Q,D], K/V=[B,Hkv,K,D]; absolute query positions.

    CUDA: FP16/BF16 D64/128/256, SM80+, inference only. A causal window W
    includes the current token and W-1 predecessors. Softcap is applied to
    scaled logits before masking/softmax. Metadata inspection only.
    """
    _tensors(q, k, v, 4, 4, 1)
    if any(size == 0 for t in (q, k, v) for size in t.shape):
        raise ValueError("attention dimensions must be non-empty")
    if q.shape[0] != k.shape[0]:
        raise ValueError("attention batch dimensions must match")
    start = _integer(query_start, "query_start")
    if start + q.shape[2] > k.shape[2]:
        raise ValueError("query_start must map Q rows into K rows")
    scale, window, cap = _options(scale, window_size, softcap, causal, q.shape[-1])
    info = _route(q, k, v, backend, q.shape[0])
    return dict(info, query_start=start, scale=scale, window_size=window, softcap=cap)

def flash_attention(q, k, v, causal=False, scale=None, backend="auto", query_start=0,
                    *, window_size=None, softcap=None):
    info = flash_attention_execution_info(q, k, v, causal, scale, backend, query_start,
                                          window_size=window_size, softcap=softcap)
    if info["implementation"] == "cuda":
        return torch.ops.dandan_ops.flash_inference(_aligned(q), _aligned(k), _aligned(v),
            info["query_start"], bool(causal), info["scale"], info["window_size"], info["softcap"])
    return _reference(q, k, v, causal, info["query_start"], info["scale"], info["window_size"], info["softcap"])

def flash_attention_varlen_execution_info(q, k, v, plan, *, causal=True, scale=None, backend="auto",
                                          window_size=None, softcap=None):
    _tensors(q, k, v, 3, 3, 1)
    if not isinstance(plan, VarlenAttentionPlan):
        raise TypeError("plan must come from prepare_varlen_attention")
    plan._check(q.device)
    if q.shape[0] != plan._q_offsets[-1] or k.shape[0] != plan._k_offsets[-1]:
        raise ValueError("packed token counts do not match plan")
    scale, window, cap = _options(scale, window_size, softcap, causal, q.shape[-1])
    return dict(_route(q, k, v, backend, len(plan.q_lengths)), scale=scale, window_size=window, softcap=cap)

def flash_attention_varlen(q, k, v, plan, *, causal=True, scale=None, backend="auto",
                           window_size=None, softcap=None):
    """Packed Q=[total_Q,Hq,D], K/V=[total_K,Hkv,D]; no padding/unpacking."""
    info = flash_attention_varlen_execution_info(q,k,v,plan,causal=causal,scale=scale,
        backend=backend,window_size=window_size,softcap=softcap)
    scale, window, cap = info["scale"], info["window_size"], info["softcap"]
    if info["implementation"] == "cuda":
        return torch.ops.dandan_ops.flash_varlen(_aligned(q), _aligned(k), _aligned(v),
            *plan._buffers, max(plan.q_lengths), bool(causal), scale, window, cap)
    if q.shape[0] == 0:
        return q.clone()
    outputs = []
    for b, length in enumerate(plan.q_lengths):
        qb = q[plan._q_offsets[b]:plan._q_offsets[b+1]].transpose(0, 1).unsqueeze(0)
        kb = k[plan._k_offsets[b]:plan._k_offsets[b+1]].transpose(0, 1).unsqueeze(0)
        vb = v[plan._k_offsets[b]:plan._k_offsets[b+1]].transpose(0, 1).unsqueeze(0)
        if length:
            outputs.append(_reference(qb, kb, vb, causal, plan._query_starts[b], scale, window, cap).squeeze(0).transpose(0, 1))
    return torch.cat(outputs)

def paged_attention_execution_info(q, k_cache, v_cache, plan, *, scale=None, window_size=None, softcap=None, backend="auto"):
    _tensors(q, k_cache, v_cache, 3, 4, 2)
    if not isinstance(plan, PagedAttentionPlan):
        raise TypeError("plan must come from prepare_paged_attention")
    plan._check(q.device)
    if q.shape[0] != plan._batch or k_cache.shape[:2] != (plan._num_blocks, plan._block_size):
        raise ValueError("query/cache shape does not match paged plan")
    scale, window, cap = _options(scale, window_size, softcap, True, q.shape[-1])
    return dict(_route(q,k_cache,v_cache,backend,q.shape[0]), scale=scale, window_size=window, softcap=cap)

def paged_attention(q, k_cache, v_cache, plan, *, scale=None, window_size=None, softcap=None, backend="auto"):
    """Read-only single-token decode. Q=[B,Hq,D], cache=[pages,page_size,Hkv,D].

    CUDA reads physical pages directly, without gathering dense KV. Shared
    read-only pages are allowed; allocation, ownership and writes belong to
    the engine. This API does not implement paged multi-query prefill.
    """
    info = paged_attention_execution_info(q,k_cache,v_cache,plan,scale=scale,window_size=window_size,
                                         softcap=softcap,backend=backend)
    scale, window, cap = info["scale"], info["window_size"], info["softcap"]
    if info["implementation"] == "cuda":
        return torch.ops.dandan_ops.paged_decode(_aligned(q), _aligned(k_cache), _aligned(v_cache),
            *plan._buffers, plan._max_context, scale, window, cap)
    if q.is_cuda and torch.cuda.is_current_stream_capturing():
        raise ValueError("paged reference capture cannot replay updated CPU metadata; use backend='cuda'")
    outputs = []
    for b, length in enumerate(plan.context_lens):
        if not length:
            # Keep a zero derivative for autograd fallback, including a batch
            # consisting entirely of inactive rows; NaN padding stays hidden.
            qb = q[b:b+1]
            outputs.append(qb.masked_fill(torch.ones_like(qb,dtype=torch.bool),0))
            continue
        used = (length + plan._block_size - 1) // plan._block_size
        pages = list(plan._host_tables[b][:used])
        kb = k_cache[pages].reshape(-1, k_cache.shape[2], q.shape[-1])[:length].transpose(0, 1).unsqueeze(0)
        vb = v_cache[pages].reshape(-1, v_cache.shape[2], q.shape[-1])[:length].transpose(0, 1).unsqueeze(0)
        outputs.append(_reference(q[b:b+1].unsqueeze(2), kb, vb, True, length-1, scale, window, cap).squeeze(2))
    return torch.cat(outputs)
