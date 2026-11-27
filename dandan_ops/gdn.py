"""Gated DeltaNet (GDN) decode operators and persistent state for Qwen3.6.

conv_state (BF16) and ssm_state (FP32) are updated IN PLACE by the CUDA kernels;
callers own the buffers (see GDNState). Formulas anchored to transformers
torch_recurrent_gated_delta_rule / causal_conv1d_update. CUDA Graph safe.
"""
import torch
import torch.nn.functional as F

from ._extension import load_extension


def _conv_reference(qkv, state, weight):
    new = torch.cat([state, qkv.unsqueeze(-1)], dim=-1)
    state.copy_(new[..., 1:])
    out = (new * weight.unsqueeze(0)).sum(-1)
    return F.silu(out).to(qkv.dtype)


def _recurrent_reference(q, k, v, b, a, A_log, dt_bias, state):
    B, Hk, D = q.shape
    Hv = v.shape[1]
    rep = Hv // Hk
    qf = q.float().repeat_interleave(rep, dim=1)
    kf = k.float().repeat_interleave(rep, dim=1)
    qf = qf * torch.rsqrt(qf.square().sum(-1, keepdim=True) + 1e-6) * (D ** -0.5)
    kf = kf * torch.rsqrt(kf.square().sum(-1, keepdim=True) + 1e-6)
    vf = v.float()
    beta = torch.sigmoid(b.float())
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    S = state.float() * g.exp()[..., None, None]
    kv = (S * kf.unsqueeze(-1)).sum(-2)
    delta = (vf - kv) * beta.unsqueeze(-1)
    S = S + kf.unsqueeze(-1) * delta.unsqueeze(-2)
    out = (S * qf.unsqueeze(-1)).sum(-2)
    state.copy_(S)
    return out.to(v.dtype)


def gdn_conv_update(qkv, conv_state, weight, *, backend="auto"):
    """Causal depthwise conv1d step (decode). Updates conv_state IN PLACE.

    qkv [B,C] BF16, conv_state [B,C,K-1] BF16, weight [C,K] BF16 -> SiLU(conv) [B,C].
    """
    if backend not in ("auto", "cuda", "torch"):
        raise ValueError("backend must be auto, cuda, or torch")
    if not isinstance(qkv, torch.Tensor) or qkv.ndim != 2:
        raise ValueError("qkv must be [B,C]")
    reason = None
    if not qkv.is_cuda:
        reason = "CUDA tensors required"
    elif qkv.dtype != torch.bfloat16:
        reason = "CUDA GDN conv requires BF16"
    elif torch.is_grad_enabled() and qkv.requires_grad:
        reason = "autograd requires torch"
    if backend == "torch":
        reason = "explicit torch requested"
    elif reason is None and not load_extension(required=backend == "cuda"):
        reason = "CUDA extension unavailable"
    if reason is not None and backend == "cuda":
        raise ValueError(reason)
    if reason is not None:
        return _conv_reference(qkv, conv_state, weight)
    return torch.ops.dandan_ops.gdn_conv_update(
        qkv.contiguous(), conv_state.contiguous(), weight.contiguous())


def gdn_recurrent(q, k, v, b, a, A_log, dt_bias, ssm_state, *, backend="auto"):
    """Gated delta rule recurrent step (decode). Updates ssm_state IN PLACE.

    q,k [B,Hk,D], v [B,Hv,D] BF16; b,a [B,Hv] BF16; A_log,dt_bias [Hv] FP32;
    ssm_state [B,Hv,D,D] FP32 -> out [B,Hv,D]. Hv must be a multiple of Hk (GVA).
    """
    if backend not in ("auto", "cuda", "torch"):
        raise ValueError("backend must be auto, cuda, or torch")
    if not isinstance(q, torch.Tensor) or q.ndim != 3:
        raise ValueError("q must be [B,Hk,D]")
    if v.shape[1] % q.shape[1]:
        raise ValueError("num_v_heads must be a multiple of num_k_heads")
    reason = None
    if not q.is_cuda:
        reason = "CUDA tensors required"
    elif q.dtype != torch.bfloat16:
        reason = "CUDA GDN requires BF16 activations"
    elif torch.is_grad_enabled() and q.requires_grad:
        reason = "autograd requires torch"
    if backend == "torch":
        reason = "explicit torch requested"
    elif reason is None and not load_extension(required=backend == "cuda"):
        reason = "CUDA extension unavailable"
    if reason is not None and backend == "cuda":
        raise ValueError(reason)
    if reason is not None:
        return _recurrent_reference(q, k, v, b, a, A_log, dt_bias, ssm_state)
    return torch.ops.dandan_ops.gdn_recurrent(
        q.contiguous(), k.contiguous(), v.contiguous(), b.contiguous(), a.contiguous(),
        A_log.float().contiguous(), dt_bias.float().contiguous(), ssm_state.contiguous())


def _causal_conv_reference(qkv, weight, cu_seqlens):
    # qkv [total_T, C], weight [C, K], cu_seqlens [B+1]
    C, K = weight.shape
    out = torch.empty_like(qkv)
    bounds = cu_seqlens.tolist()
    for b in range(len(bounds) - 1):
        lo, hi = bounds[b], bounds[b + 1]
        seg = qkv[lo:hi].t().unsqueeze(0)  # [1, C, len]
        conv = F.conv1d(seg, weight.unsqueeze(1), padding=K - 1, groups=C)[..., :hi - lo]
        out[lo:hi] = F.silu(conv.squeeze(0).t()).to(qkv.dtype)
    return out


def gdn_causal_conv(qkv, weight, cu_seqlens, *, backend="auto"):
    """Varlen causal depthwise conv1d (prefill). qkv [total_T,C], weight [C,K],
    cu_seqlens [B+1] int32 -> SiLU(conv) [total_T,C]. Zero-padded per sequence."""
    if backend not in ("auto", "cuda", "torch"):
        raise ValueError("backend must be auto, cuda, or torch")
    if not isinstance(qkv, torch.Tensor) or qkv.ndim != 2:
        raise ValueError("qkv must be [total_T,C]")
    reason = None
    if not qkv.is_cuda:
        reason = "CUDA tensors required"
    elif qkv.dtype != torch.bfloat16:
        reason = "CUDA GDN conv requires BF16"
    elif torch.is_grad_enabled() and qkv.requires_grad:
        reason = "autograd requires torch"
    if backend == "torch":
        reason = "explicit torch requested"
    elif reason is None and not load_extension(required=backend == "cuda"):
        reason = "CUDA extension unavailable"
    if reason is not None and backend == "cuda":
        raise ValueError(reason)
    if reason is not None:
        return _causal_conv_reference(qkv, weight, cu_seqlens)
    return torch.ops.dandan_ops.gdn_causal_conv(
        qkv.contiguous(), weight.contiguous(), cu_seqlens.to(torch.int32).contiguous())


def _l2norm(x):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def _chunk_gdr(q, k, v, g, beta, chunk_size, initial_state, output_final_state):
    # Mirrors transformers torch_chunk_gated_delta_rule. q,k [B,T,Hk,Dk],
    # v [B,T,Hv,Dv], g,beta [B,T,Hv]. Returns (out [B,T,Hv,Dv], final_state).
    dtype = q.dtype
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[-2:]
    if Hk != Hv:
        q = q.repeat_interleave(Hv // Hk, dim=2)
        k = k.repeat_interleave(Hv // Hk, dim=2)
    q, k, v, beta, g = [x.transpose(1, 2).float().contiguous() for x in (q, k, v, beta, g)]
    q = _l2norm(q) * (Dk ** -0.5)
    k = _l2norm(k)
    cs = chunk_size
    pad = (cs - T % cs) % cs
    q, k, v = [F.pad(x, (0, 0, 0, pad)) for x in (q, k, v)]
    beta, g = [F.pad(x, (0, pad)) for x in (beta, g)]
    Tt = T + pad
    nc = Tt // cs
    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = [x.reshape(B, Hv, nc, cs, x.shape[-1]) for x in (q, k, k_beta, v_beta)]
    g = g.reshape(B, Hv, nc, cs)
    mask = torch.ones(cs, cs, dtype=torch.bool, device=q.device).triu(1)
    cum = g.cumsum(3)
    pairwise = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(mask, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * pairwise
    intra = (q @ k.transpose(-1, -2)) * pairwise
    decayed_k_beta = k_beta * cum.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut, decayed_k_beta, upper=False, unitriangular=True)
    S = initial_state.float() if initial_state is not None else torch.zeros(B, Hv, Dk, Dv, device=q.device)
    out = torch.zeros_like(new_values)
    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]
    for i in range(nc):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ S
        inter = q[:, :, i] @ S
        out[:, :, i] = inter + intra[:, :, i] @ v_new
        S = S * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new
    out = out.reshape(B, Hv, Tt, Dv)[:, :, :T].transpose(1, 2).to(dtype)
    return out, (S if output_final_state else None)


def gdn_chunk_prefill(q, k, v, b, a, A_log, dt_bias, ssm_state, *, cu_seqlens=None,
                      chunk_size=64, backend="auto"):
    """Chunked gated delta rule (prefill). Updates ssm_state IN PLACE to the final state.

    q,k [B,T,Hk,D], v [B,T,Hv,D] BF16; b,a [B,T,Hv]; A_log,dt_bias [Hv] FP32;
    ssm_state [B,Hv,D,D] FP32 -> out [B,T,Hv,D]. With cu_seqlens [B+1], inputs are
    packed [total_T,...] (B=1) and each sequence is processed with its own state row.
    Matmuls run on cuBLAS; a fully fused chunk kernel is a future optimization.
    """
    if backend not in ("auto", "cuda", "torch"):
        raise ValueError("backend must be auto, cuda, or torch")
    if not isinstance(q, torch.Tensor) or q.ndim not in (3, 4):
        raise ValueError("q must be [B,T,Hk,D] or [total_T,Hk,D] with cu_seqlens")
    beta = torch.sigmoid(b.float())
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    if cu_seqlens is None:
        out, final = _chunk_gdr(q, k, v, g, beta, chunk_size, ssm_state, True)
        ssm_state.copy_(final)
        return out
    bounds = cu_seqlens.tolist()
    outs = []
    for bidx in range(len(bounds) - 1):
        lo, hi = bounds[bidx], bounds[bidx + 1]
        sl = slice(lo, hi)
        out, final = _chunk_gdr(q[sl].unsqueeze(0), k[sl].unsqueeze(0), v[sl].unsqueeze(0),
                                g[sl].unsqueeze(0), beta[sl].unsqueeze(0), chunk_size,
                                ssm_state[bidx:bidx + 1], True)
        ssm_state[bidx:bidx + 1].copy_(final)
        outs.append(out.squeeze(0))
    return torch.cat(outs, dim=0)


class GDNState:
    """Fixed-address GDN state buffers for one layer (plan-like, prepare outside capture).

    The engine owns allocation and request-slot mapping; the kernels update these
    buffers in place. conv_state is BF16 [B,C,K-1], ssm_state FP32 [B,Hv,D,D].
    """

    def __init__(self, batch, conv_dim, conv_kernel, num_v_heads, head_dim, *, device="cuda"):
        if torch.cuda.is_available() and torch.device(device).type == "cuda":
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("prepare GDNState outside CUDA Graph capture")
        self.conv_state = torch.zeros(batch, conv_dim, conv_kernel - 1,
                                      dtype=torch.bfloat16, device=device)
        self.ssm_state = torch.zeros(batch, num_v_heads, head_dim, head_dim,
                                     dtype=torch.float32, device=device)
        self._versions = (self.conv_state._version, self.ssm_state._version)

    def reset(self, slots=None):
        if slots is None:
            self.conv_state.zero_()
            self.ssm_state.zero_()
        else:
            self.conv_state[slots] = 0
            self.ssm_state[slots] = 0