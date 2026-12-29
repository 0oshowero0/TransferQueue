"""Local replay only, using the original codec's checks and regular fast paths."""

import inspect
import torch as torch
import numpy as np
from transfer_queue.storage.payload_transfer import codec as original
from range_sink import RangeSink, into_ranges


class DenseSink:
    def __init__(self, kind, col, positions, width):
        assert col.offsets is None and kind == "np"
        self.width = width
        self.idx = np.asarray(positions, dtype=np.intp)
        self.mat = col.buffer.reshape(-1, width)


def scatter(t, off, src, so, nb):
    width = t.width
    i, skip = divmod(off, width)
    # The head and tail may be partial even within one element.
    if skip:
        head = min(width - skip, nb)
        memoryview(t.mat[t.idx[i]])[skip : skip + head] = src[so : so + head]
        so += head
        nb -= head
        i += 1
    rows, tail = divmod(nb, width)
    mid = rows * width
    if rows:
        t.mat[t.idx[i : i + rows]] = np.frombuffer(
            src, dtype=np.uint8, count=mid, offset=so
        ).reshape(rows, width)
    if tail:
        memoryview(t.mat[t.idx[i + rows]])[:tail] = src[so + mid : so + mid + tail]


def variant(kind):
    if kind == "base":
        return original.PayloadAssembler
    # Keep the exact baseline validation, existing regular paths, slice loop, and fallback.
    cls, copy = (DenseSink, scatter) if kind == "np" else (RangeSink, into_ranges)
    scope = {**vars(original), "_ScatterSpan": cls, "_copy_into_scatter_u8": copy}
    bind = inspect.getsource(original._bind_destination_rows).split(
        "    views = column.byte_rows()"
    )[0]
    assert "    # General path:" in bind
    bind += f"    return _ScatterSpan({kind!r}, column, positions, unit_bytes)\n"
    exec(bind, scope)
    exec(inspect.getsource(original.PayloadAssembler), scope)
    return scope["PayloadAssembler"]
