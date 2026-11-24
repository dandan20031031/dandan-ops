"""DeepSeek V3.2 index selection and absorbed sparse MLA inference."""
import torch

from ._extension import load_extension
from .attention import _integer, _options

_LATENT_DIM = 512
_QK_DIM = 576
_MAX_TOPK = 2048


def dsa_indexer(q, k, weights, *, query_start=0, topk=_MAX_TOPK):
    """Select causal token IDs from prepared indexer Q/K and scaled head weights.

    Q is [B,Q,H,D], K is [B,K,D], weights is [B,Q,H]. Inputs already include
    the model's projections and positional transforms. Weights include any
    model-specific scaling. Returns int32 [B,Q,min(topk,K)] with -1 padding.
    """
    if q.ndim != 4 or k.ndim != 3 or weights.shape != q.shape[:-1]:
        raise ValueError("expected indexer Q [B,Q,H,D], K [B,K,D], weights [B,Q,H]")
    batch, queries, heads, dim = q.shape
    keys = k.size(1)
    if min(batch, queries, heads, dim) == 0 or k.shape != (batch, keys, dim):
        raise ValueError("invalid indexer batch or feature dimensions")
    if any(t.device != q.device or not t.is_floating_point() for t in (q, k, weights)):
        raise ValueError("indexer requires floating-point tensors on the same device")
    query_start = _integer(query_start, "query_start", maximum=keys - queries)
    count = min(_integer(topk, "topk", 1, _MAX_TOPK), keys)
    tensorcore = (q.is_cuda and q.dtype == k.dtype == torch.bfloat16
                  and torch.cuda.get_device_capability(q.device)[0] >= 8)
    fuse_scores = (tensorcore and load_extension() and hasattr(torch.ops.dandan_ops, "dsa_indexer_scores"))
    outputs = []
    for start in range(0, queries, 32):
        stop = min(start + 32, queries)
        query = q[:, start:stop]
        query = query.reshape(batch, -1, dim) if tensorcore else query.float()
        head_weights = weights[:, start:stop].float()
        if fuse_scores:
            head_weights = head_weights.contiguous()
        else:
            positions = torch.arange(query_start + start, query_start + stop, device=q.device)
        # A single score tile usually covers decode. Bound the per-head score
        # tensor when the number of queries or batch rows grows.
        keys_per_tile = 4096
        if tensorcore:
            score_rows = batch * (stop - start) * heads
            keys_per_tile = min(65536, max(1, (8 * 1024**2) // score_rows))
        best = best_ids = None
        for key_start in range(0, query_start + stop, keys_per_tile):
            key_stop = min(key_start + keys_per_tile, query_start + stop)
            keys_tile = k[:, key_start:key_stop]
            if tensorcore:
                per_head = torch.bmm(query, keys_tile.transpose(1, 2), out_dtype=torch.float32)
                per_head = per_head.view(batch, stop - start, heads, key_stop - key_start)
            else:
                per_head = torch.einsum("bqhd,bkd->bqhk", query, keys_tile.float())
            if fuse_scores:
                scores = torch.ops.dandan_ops.dsa_indexer_scores(
                    per_head, head_weights, query_start + start, key_start)
            else:
                ids = torch.arange(key_start, key_stop, device=q.device)
                scores = (per_head.relu_() * head_weights.unsqueeze(-1)).sum(dim=2)
                scores = scores.masked_fill(ids > positions[:, None], -torch.inf)
            if best is None:
                best, best_ids = scores.topk(min(count, scores.size(-1)), dim=-1)
            else:
                previous = best.size(-1)
                candidates = torch.cat((best, scores), dim=-1)
                best, order = candidates.topk(min(count, candidates.size(-1)), dim=-1)
                old_ids = best_ids.gather(-1, order.clamp(max=previous - 1))
                best_ids = torch.where(order < previous, old_ids, order - previous + key_start)
        best_ids = best_ids.masked_fill(best == -torch.inf, -1).to(torch.int32)
        if best_ids.size(-1) < count:
            best_ids = torch.nn.functional.pad(best_ids, (0, count - best_ids.size(-1)), value=-1)
        outputs.append(best_ids)
    return torch.cat(outputs, dim=1)


def _metadata(t, q):
    if t.dtype != torch.int32 or t.device != q.device:
        raise ValueError("Sparse MLA metadata must be int32 on the query device")


def _check(q, kv, indices, *, paged):
    if q.ndim != (3 if paged else 4) or kv.ndim != 3:
        raise ValueError("invalid Sparse MLA query or KV rank")
    if q.size(-1) != _QK_DIM or kv.size(-1) != _QK_DIM or min(q.shape) == 0:
        raise ValueError("Sparse MLA requires nonempty queries and Q/K dimension 576")
    if kv.device != q.device or kv.dtype != q.dtype or not q.is_floating_point():
        raise ValueError("Sparse MLA requires matching floating-point query and KV tensors")
    _metadata(indices, q)
    if indices.shape[:-1] != q.shape[:-2] or indices.ndim != q.ndim - 1 or indices.size(-1) > _MAX_TOPK:
        raise ValueError("invalid Sparse MLA indices shape or top-k exceeds 2048")


def _use_cuda(q, kv, backend, name):
    if backend not in ("auto", "torch", "cuda"):
        raise ValueError("Sparse MLA backend must be auto, cuda, or torch")
    if backend == "torch":
        return False
    supported = (q.is_cuda and q.dtype == torch.bfloat16
                 and torch.cuda.get_device_capability(q.device)[0] >= 8
                 and not (torch.is_grad_enabled() and (q.requires_grad or kv.requires_grad)))
    if supported and load_extension(required=backend == "cuda") and hasattr(torch.ops.dandan_ops, name):
        return True
    if backend == "cuda":
        raise ValueError("Sparse MLA CUDA requires a rebuilt extension and SM80+ BF16 inference tensors")
    return False


def _reference(q, selected, valid, scale):
    selected = selected.masked_fill(~valid.unsqueeze(-1), 0).float()
    scores = (torch.einsum("...hd,...kd->...hk", q.float(), selected) * scale)
    scores = scores.masked_fill(~valid.unsqueeze(-2), -torch.inf)
    empty = ~valid.any(dim=-1, keepdim=True).unsqueeze(-2)
    probabilities = scores.masked_fill(empty, 0).softmax(dim=-1)
    return torch.einsum("...hk,...kd->...hd", probabilities, selected[..., :_LATENT_DIM]).to(q.dtype)


def sparse_mla_prefill(q, kv, indices, *, query_start=0, scale=None, backend="auto"):
    """Absorbed sparse prefill. Q [B,Q,H,576], KV [B,K,576], indices [B,Q,topk]."""
    _check(q, kv, indices, paged=False)
    if kv.size(0) != q.size(0):
        raise ValueError("Sparse MLA prefill query and KV batches must match")
    query_start = _integer(query_start, "query_start", maximum=kv.size(1) - q.size(1))
    scale, _, _ = _options(scale, None, None, True, 192)
    if _use_cuda(q, kv, backend, "sparse_mla_prefill"):
        return torch.ops.dandan_ops.sparse_mla_prefill(
            q.contiguous(), kv.contiguous(), indices.contiguous(), query_start, scale)
    batch = torch.arange(q.size(0), device=q.device)[:, None]
    outputs = []
    for offset in range(q.size(1)):
        ids = indices[:, offset]
        valid = (ids >= 0) & (ids <= query_start + offset)
        selected = kv[batch, ids.masked_fill(~valid, 0).long()]
        outputs.append(_reference(q[:, offset], selected, valid, scale))
    return torch.stack(outputs, dim=1)


def sparse_mla_decode(q, kv, indices, block_tables, context_lens, *, scale=None, backend="auto"):
    """Absorbed sparse decode. Q [B,H,576], paged KV [pages,page_size,576], indices [B,topk]."""
    _check(q, kv, indices, paged=True)
    _metadata(block_tables, q)
    _metadata(context_lens, q)
    batch = q.size(0)
    if (min(kv.shape[:2]) <= 0 or block_tables.ndim != 2
            or block_tables.size(0) != batch or context_lens.shape != (batch,)):
        raise ValueError("invalid Sparse MLA decode cache or metadata shape")
    scale, _, _ = _options(scale, None, None, True, 192)
    if _use_cuda(q, kv, backend, "sparse_mla_decode"):
        return torch.ops.dandan_ops.sparse_mla_decode(
            q.contiguous(), kv.contiguous(), indices.contiguous(),
            block_tables.contiguous(), context_lens.contiguous(), scale)
    width = block_tables.size(1)
    if width == 0:
        return _reference(q, kv[0, :0].expand(batch, 0, _QK_DIM), indices[:, :0].bool(), scale)
    page_size = kv.size(1)
    capacity = width * page_size
    valid = ((indices >= 0) & (indices < context_lens[:, None])
             & (context_lens[:, None] <= capacity))
    ids = indices.masked_fill(~valid, 0).long()
    pages = block_tables.gather(1, ids // page_size)
    valid = valid & (pages >= 0) & (pages < kv.size(0))
    selected = kv[pages.masked_fill(~valid, 0).long(), ids % page_size]
    return _reference(q, selected, valid, scale)
