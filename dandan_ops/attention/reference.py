"""Reference paths: SDPA/softcap oracle and the absorbed MLA oracle."""
import torch
import torch.nn.functional as F

_MLA_LATENT = 512

def _reference(q, k, v, causal, start, scale, window, cap):
    mask = None
    # Preserve SDPA's native causal dispatch for ordinary prefill and its
    # unmasked dispatch for a suffix decode query that sees the entire cache.
    # Explicit masks are needed only for windows, suffix blocks or softcap.
    full_decode = q.shape[-2] == 1 and start == k.shape[-2] - 1
    native_causal = bool(causal) and start == 0 and window < 0
    if causal and (cap or window > 0 or (start != 0 and not full_decode)):
        pos = torch.arange(q.shape[-2], device=q.device)[:, None] + start
        keys = torch.arange(k.shape[-2], device=q.device)[None, :]
        mask = keys <= pos
        if window > 0:
            mask = mask & (keys >= pos - window + 1)
    if not cap:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
            is_causal=native_causal and mask is None, scale=scale, enable_gqa=True)
    # SDPA does not expose logit softcapping. Use an explicit reference only
    # for this option; custom kernels still stream and never allocate Q*K.
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    repeat = q.shape[1] // k.shape[1]
    logits = q.to(dtype) @ k.to(dtype).repeat_interleave(repeat, 1).transpose(-1, -2)
    logits = torch.tanh(logits * scale / cap) * cap
    if mask is not None:
        logits = logits.masked_fill(~mask, -float("inf"))
    return (logits.softmax(-1) @ v.to(dtype).repeat_interleave(repeat, 1)).to(q.dtype)

def mla_reference(q, selected, valid, scale):
    selected = selected.masked_fill(~valid.unsqueeze(-1), 0).float()
    scores = (torch.einsum("...hd,...kd->...hk", q.float(), selected) * scale)
    scores = scores.masked_fill(~valid.unsqueeze(-2), -torch.inf)
    empty = ~valid.any(dim=-1, keepdim=True).unsqueeze(-2)
    probabilities = scores.masked_fill(empty, 0).softmax(dim=-1)
    return torch.einsum("...hk,...kd->...hd", probabilities, selected[..., :_MLA_LATENT]).to(q.dtype)
