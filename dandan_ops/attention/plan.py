"""CPU-validated, persistent batch metadata; plans are prepared outside capture."""
import itertools

import torch

from .spec import _INT_MAX, _integer

def _device(device):
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device

def _outside_capture(device):
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("prepare/update attention metadata outside CUDA Graph capture")

def _cpu_sequence(values, name):
    if isinstance(values, torch.Tensor):
        if values.device.type != "cpu" or values.ndim != 1 or values.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} requires a CPU integer sequence")
        values = values.tolist()
    try:
        return tuple(_integer(x, name) for x in values)
    except TypeError as exc:
        raise ValueError(f"{name} requires a CPU integer sequence") from exc

def _metadata(values, device):
    # Version counters remain available even when callers prepare inside
    # torch.inference_mode(). Forward never inspects device values.
    with torch.inference_mode(False):
        return torch.tensor(values, dtype=torch.int32, device=device)

class VarlenAttentionPlan:
    """Immutable sequence layout; construct with prepare_varlen_attention()."""
    def __init__(self, q_lengths, kv_lengths=None, query_starts=None, *, device="cpu"):
        self._device = _device(device)
        _outside_capture(self.device)
        self._q_lengths = _cpu_sequence(q_lengths, "q_lengths")
        self._kv_lengths = self._q_lengths if kv_lengths is None else _cpu_sequence(kv_lengths, "kv_lengths")
        self._query_starts = (0,) * len(self._q_lengths) if query_starts is None else _cpu_sequence(query_starts, "query_starts")
        if not self._q_lengths or len(self._q_lengths) != len(self._kv_lengths) or len(self._q_lengths) != len(self._query_starts):
            raise ValueError("varlen metadata requires equally sized nonempty sequences")
        if any(s + q > k for q, k, s in zip(self._q_lengths, self._kv_lengths, self._query_starts)):
            raise ValueError("query_starts must map each query into its KV sequence")
        self._q_offsets = tuple(itertools.accumulate(self._q_lengths, initial=0))
        self._k_offsets = tuple(itertools.accumulate(self._kv_lengths, initial=0))
        if max(self._q_offsets[-1], self._k_offsets[-1]) > _INT_MAX:
            raise ValueError("packed token count exceeds int32 range")
        self._buffers = tuple(_metadata(x, self.device) for x in (self._q_offsets, self._k_offsets, self._query_starts))
        self._versions = tuple(t._version for t in self._buffers)

    @property
    def device(self):
        return self._device

    @property
    def q_lengths(self):
        return self._q_lengths

    @property
    def kv_lengths(self):
        return self._kv_lengths

    def _check(self, device):
        if device != self.device:
            raise ValueError("attention plan and query must share device")
        if tuple(t._version for t in self._buffers) != self._versions:
            raise ValueError("attention plan buffers were modified; prepare a new plan")

def prepare_varlen_attention(q_lengths, kv_lengths=None, query_starts=None, *, device="cpu"):
    """Validate CPU lengths and upload persistent int32 packed offsets.

    Zero-length rows are allowed. Defaults describe ordinary prefill;
    suffix prefill supplies query_starts=kv_lengths-q_lengths explicitly.
    """
    return VarlenAttentionPlan(q_lengths, kv_lengths, query_starts, device=device)

class PagedAttentionPlan:
    """CPU-validated block tables with fixed addresses for decode Graphs.

    Metadata buffers are private. Only update() may modify them. The engine
    owns cache pages, request scheduling and stream ordering. Context length
    zero denotes an inactive row and returns zeros without cache reads.
    """
    def __init__(self, block_tables, context_lens, *, num_blocks, block_size, device="cpu", max_context=None):
        self._device = _device(device)
        _outside_capture(self.device)
        self._num_blocks = _integer(num_blocks, "num_blocks", 1)
        self._block_size = _integer(block_size, "block_size", 1)
        tables = self._tables(block_tables)
        if not tables or not tables[0] or any(len(row) != len(tables[0]) for row in tables):
            raise ValueError("block_tables must be a nonempty rectangular CPU integer matrix")
        self._batch, self._width = len(tables), len(tables[0])
        capacity = self._width * self._block_size
        self._max_context = _integer(capacity if max_context is None else max_context, "max_context", 0, min(capacity, 65535*256))
        lengths = self._validate(tables, context_lens)
        self._buffers = (_metadata(tables, self.device), _metadata(lengths, self.device))
        self._versions = tuple(t._version for t in self._buffers)
        self._host_tables, self._lengths = tables, lengths
        self._valid = True

    @staticmethod
    def _tables(values):
        if isinstance(values, torch.Tensor):
            if values.device.type != "cpu" or values.ndim != 2 or values.dtype not in (torch.int32, torch.int64):
                raise ValueError("block_tables requires a CPU integer matrix")
            values = values.tolist()
        try:
            return tuple(tuple(_integer(x, "block_tables", -1) for x in row) for row in values)
        except TypeError as exc:
            raise ValueError("block_tables requires a CPU integer matrix") from exc

    def _validate(self, tables, context_lens):
        lengths = _cpu_sequence(context_lens, "context_lens")
        if len(tables) != self._batch or len(lengths) != self._batch or any(len(row) != self._width for row in tables):
            raise ValueError("paged metadata shapes cannot change; create a new plan")
        for row, length in zip(tables, lengths):
            if length > self._max_context:
                raise ValueError("context_lens exceeds max_context")
            used = (length + self._block_size - 1) // self._block_size
            if any(page < 0 or page >= self._num_blocks for page in row[:used]):
                raise ValueError("active block_tables entries must index physical cache pages")
            if any(page >= self._num_blocks for page in row[used:]):
                raise ValueError("unused block_tables entries must be -1 or valid page IDs")
        return lengths

    @property
    def device(self):
        return self._device

    @property
    def context_lens(self):
        return self._lengths

    def _check(self, device):
        if device != self.device:
            raise ValueError("attention plan and query must share device")
        if not self._valid or tuple(t._version for t in self._buffers) != self._versions:
            raise ValueError("paged plan buffers were modified outside update()")

    def update(self, block_tables, context_lens):
        """Validate CPU metadata and copy into existing buffers outside capture.

        Call on the same CUDA stream as attention/replay. Fixed max_context
        determines split count at capture, so shorter/longer rows can replay.
        """
        self._check(self.device)
        _outside_capture(self.device)
        tables = self._tables(block_tables)
        lengths = self._validate(tables, context_lens)
        self._valid = False
        with torch.no_grad():
            for dst, values in zip(self._buffers, (tables, lengths)):
                dst.copy_(torch.tensor(values, dtype=torch.int32))
        self._versions = tuple(t._version for t in self._buffers)
        self._host_tables, self._lengths = tables, lengths
        self._valid = True

def prepare_paged_attention(block_tables, context_lens, *, num_blocks, block_size,
                            device="cpu", max_context=None):
    return PagedAttentionPlan(block_tables, context_lens, num_blocks=num_blocks,
                               block_size=block_size, device=device, max_context=max_context)
