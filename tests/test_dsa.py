import pytest
import torch

import dandan_ops as ops


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_indexer_matches_causal_weighted_relu_and_pads():
    torch.manual_seed(42)
    q = torch.randn(2, 3, 4, 8)
    k = torch.randn(2, 7, 8)
    weights = torch.randn(2, 3, 4)
    for start in (0, 4):
        actual = ops.dsa_indexer(q, k, weights, query_start=start, topk=6)
        scores = (torch.einsum("bqhd,bkd->bqhk", q, k).relu() * weights[..., None]).sum(2)
        visible = torch.arange(7) <= torch.arange(start, start + 3)[:, None]
        values, ids = scores.masked_fill(~visible, -torch.inf).topk(6, dim=-1)
        torch.testing.assert_close(actual, ids.masked_fill(values == -torch.inf, -1).int())


def test_indexer_merges_across_query_and_key_tiles():
    q = torch.ones(1, 33, 1, 1)
    k = torch.arange(4160, dtype=torch.float32).view(1, -1, 1)
    actual = ops.dsa_indexer(q, k, q[..., 0], query_start=4095, topk=5)
    expected = torch.arange(4095, 4128)[:, None] - torch.arange(5)
    torch.testing.assert_close(actual[0], expected.int())


def test_absorbed_prefill_matches_projected_attention():
    torch.manual_seed(45)
    q = torch.randn(2, 3, 4, 192)
    kv = torch.randn(2, 7, 576)
    w_k = torch.randn(4, 128, 512) / 512**0.5
    w_v = torch.randn(4, 128, 512) / 512**0.5
    q_latent = torch.einsum("bqhd,hdc->bqhc", q[..., :128], w_k)
    q_absorbed = torch.cat((q_latent, q[..., 128:]), dim=-1)
    ids = torch.tensor([[[2, 0], [4, 3], [5, 2]]] * 2, dtype=torch.int32)
    latent = ops.sparse_mla_prefill(q_absorbed, kv, ids, query_start=3, backend="torch")
    actual = torch.einsum("bqhc,hdc->bqhd", latent, w_v)

    k_nope = torch.einsum("bkc,hdc->bkhd", kv[..., :512], w_k)
    k = torch.cat((k_nope, kv[..., 512:].unsqueeze(2).expand(-1, -1, 4, -1)), dim=-1)
    v = torch.einsum("bkc,hdc->bkhd", kv[..., :512], w_v)
    mask = torch.zeros(2, 3, 7, dtype=torch.bool).scatter_(-1, ids.long(), True)
    scores = torch.einsum("bqhd,bkhd->bqhk", q, k) * 192**-0.5
    probabilities = scores.masked_fill(~mask.unsqueeze(2), -torch.inf).softmax(-1)
    expected = torch.einsum("bqhk,bkhd->bqhd", probabilities, v)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@cuda
@pytest.mark.parametrize("topk,heads", [(0, 4), (65, 4), (2048, 4), (65, 17), (2048, 32)])
def test_sparse_cuda_prefill_and_paged_decode(topk, heads):
    torch.manual_seed(14)
    batch, page_size, pages = 3, 16, 129
    capacity = pages * page_size
    cache = torch.randn(pages, page_size, 576, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(batch, 5, heads, 576, device="cuda", dtype=torch.bfloat16)
    tables = torch.stack([torch.randperm(pages, device="cuda", dtype=torch.int32) for _ in range(batch)])
    lengths = torch.tensor([capacity, 257, 0], device="cuda", dtype=torch.int32)
    ids = torch.stack([torch.randperm(capacity, device="cuda", dtype=torch.int32)[:topk]
                       for _ in range(batch)])
    cache[0, 0].fill_(torch.nan)
    ids[:, :2] = -1
    tables[:, 12] = -1
    for batch_id in range(batch):
        ids[batch_id].masked_fill_(tables[batch_id, (ids[batch_id].long() // page_size).clamp_min(0)] == 0, -1)
    actual = ops.sparse_mla_decode(q[:, -1], cache, ids, tables, lengths, backend="cuda")
    expected = ops.sparse_mla_decode(q[:, -1], cache, ids, tables, lengths, backend="torch")
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=8e-3)
    assert torch.count_nonzero(actual[-1]) == 0

    kv = torch.randn(batch, capacity, 576, device="cuda", dtype=torch.bfloat16)
    prefill_ids = ids[:, None].expand(-1, 5, -1)
    for start in (0, capacity - 5):
        actual = ops.sparse_mla_prefill(q, kv, prefill_ids, query_start=start, backend="cuda")
        expected = ops.sparse_mla_prefill(q, kv, prefill_ids, query_start=start, backend="torch")
        torch.testing.assert_close(actual, expected, atol=4e-3, rtol=8e-3)


@cuda
@pytest.mark.parametrize("heads,topk", [(16, 16), (128, 2048)])
def test_sparse_decode_graph_replays_live_indices_and_lengths(heads, topk):
    q = torch.zeros(1, heads, 576, dtype=torch.bfloat16, device="cuda")
    kv = torch.ones(2, 16, 576, dtype=q.dtype, device=q.device)
    kv[1].fill_(2)
    ids = torch.full((1, topk), -1, dtype=torch.int32, device=q.device)
    ids[0, 0] = 0
    table = torch.tensor([[1, 0]], dtype=torch.int32, device=q.device)
    lengths = torch.tensor([32], dtype=torch.int32, device=q.device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ops.sparse_mla_decode(q, kv, ids, table, lengths, backend="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = ops.sparse_mla_decode(q, kv, ids, table, lengths, backend="cuda")
    graph.replay()
    torch.testing.assert_close(out, torch.full_like(out, 2))
    ids[0, 0] = 16
    graph.replay()
    torch.testing.assert_close(out, torch.ones_like(out))
    lengths.zero_()
    graph.replay()
    torch.testing.assert_close(out, torch.zeros_like(out))


@cuda
def test_v32_indexer_to_sparse_attention():
    torch.manual_seed(23)
    device = "cuda"
    dtype = torch.bfloat16
    index_q = torch.randn(1, 2, 64, 128, device=device, dtype=dtype)
    index_k = torch.randn(1, 64, 128, device=device, dtype=dtype)
    weights = torch.randn(1, 2, 64, device=device)
    indices = ops.dsa_indexer(index_q, index_k, weights, query_start=62)
    assert torch.count_nonzero(indices[0, 0] == -1) == 1

    q = torch.randn(1, 2, 128, 576, device=device, dtype=dtype)
    kv = torch.randn(1, 64, 576, device=device, dtype=dtype)
    prefill = ops.sparse_mla_prefill(q, kv, indices, query_start=62, backend="cuda")
    table = torch.arange(4, device=device, dtype=torch.int32)[None]
    lengths = torch.tensor([64], device=device, dtype=torch.int32)
    decode = ops.sparse_mla_decode(q[:, -1], kv.view(4, 16, 576), indices[:, -1], table, lengths,
                                   backend="cuda")
    reference = ops.sparse_mla_prefill(q, kv, indices, query_start=62, backend="torch")
    torch.testing.assert_close(prefill, reference, atol=4e-3, rtol=8e-3)
    torch.testing.assert_close(decode, prefill[:, -1], atol=4e-3, rtol=8e-3)


@cuda
def test_bf16_indexer_fused_scores_match_fp32():
    torch.manual_seed(61)
    q = torch.randn(2, 5, 7, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 137, 128, device=q.device, dtype=q.dtype)
    weights = torch.randn(2, 5, 7, device=q.device)
    for start in (0, 119):
        expected = ops.dsa_indexer(q.float().cpu(), k.float().cpu(), weights.cpu(),
                                   query_start=start, topk=19)
        actual = ops.dsa_indexer(q, k, weights, query_start=start, topk=19)
        torch.testing.assert_close(actual.cpu(), expected)

@cuda
@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_v32_decode_full_topk_split_matches_reference(batch):
    torch.manual_seed(53)
    page_size, pages, heads, topk = 64, 37, 128, 2048
    device = "cuda"
    q = torch.randn(batch, heads, 576, device=device, dtype=torch.bfloat16)
    kv = torch.randn(pages, page_size, 576, device=device, dtype=q.dtype)
    table = torch.stack([torch.randperm(pages, device=device, dtype=torch.int32) for _ in range(batch)])
    ids = torch.stack([torch.randperm(pages * page_size, device=device, dtype=torch.int32)[:topk]
                       for _ in range(batch)])
    ids[:, 121:133] = -1
    lengths = torch.full((batch,), pages * page_size - 23, device=device, dtype=torch.int32)
    actual = ops.sparse_mla_decode(q, kv, ids, table, lengths, backend="cuda")
    expected = ops.sparse_mla_decode(q, kv, ids, table, lengths, backend="torch")
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=8e-3)
