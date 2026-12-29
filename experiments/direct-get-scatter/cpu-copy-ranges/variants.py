"""Alternative CPU sinks for offline replay only. The base repo is read-only."""

import bisect
import inspect

import numpy as np
import torch
from transfer_queue.storage.payload_transfer import codec as original


class Sink:
    def __init__(self, kind, col, positions, width):
        self.kind, self.width = kind, width
        self.buffer = col.buffer
        offsets = col.offsets
        if kind in ("mv", "slice", "window", "put"):
            if offsets is None:
                self.starts = [i * width for i in positions]
                self.ends = range(width, (len(positions) + 1) * width, width)
            else:
                self.starts = []
                self.ends = []
                pos = 0
                for i in positions:
                    start, stop = offsets[i], offsets[i + 1]
                    if stop > start:
                        self.starts.append(start * width)
                        pos += (stop - start) * width
                        self.ends.append(pos)
            return
        idx = np.asarray(positions, dtype=np.intp)
        if offsets is not None:
            # Expand from one index per row to one per leading element (experimental).
            starts = np.fromiter(
                (offsets[i] for i in positions), dtype=np.intp, count=len(idx)
            )
            lens = np.fromiter(
                (offsets[i + 1] - offsets[i] for i in positions),
                dtype=np.intp,
                count=len(idx),
            )
            dst = starts - lens.cumsum() + lens
            idx = np.repeat(dst, lens)
            idx += np.arange(idx.size, dtype=np.intp)
        self.idx = idx
        self.mat = col.buffer.reshape(-1, width)
        if kind.startswith("torch"):
            self.ids = torch.from_numpy(idx)
            self.t = torch.from_numpy(self.mat)


def sliced(target, off, src, so, nb):
    first = bisect.bisect_right(target.ends, off)
    end = off + nb
    start = target.ends[first - 1] if first else 0
    if target.kind == "window":
        # Integer offsets only at bind, per-window Tensor views during copy.
        flat = torch.from_numpy(target.buffer)
        sizes = []
        out = []
        for j in range(first, len(target.ends)):
            stop = min(end, target.ends[j])
            a = target.starts[j] + off - start
            sizes.append(stop - off)
            out.append(flat[a : a + stop - off])
            off = start = stop
            if stop == end:
                break
        source = bytearray(src[so : so + nb]) if src.readonly else src
        torch.split_with_sizes_copy(
            torch.frombuffer(
                source, dtype=torch.uint8, count=nb, offset=0 if src.readonly else so
            ),
            sizes,
            0,
            out=out,
        )
        return
    if target.kind in ("mv", "put"):
        buf = memoryview(target.buffer)
    else:
        buf = target.buffer
        src = np.frombuffer(src, dtype=np.uint8)
    delta = so - off
    for j in range(first, len(target.ends)):
        stop = min(end, target.ends[j])
        a = target.starts[j] + (off - start)
        if target.kind == "put":
            original.serial_utils.copy_bytes_into(buf, a, src, delta + off, stop - off)
        else:
            buf[a : a + (stop - off)] = src[delta + off : delta + stop]
        off = start = stop
        if stop == end:
            break


def scatter(t, off, src, so, nb):
    if t.kind in ("mv", "slice", "window", "put"):
        return sliced(t, off, src, so, nb)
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
        if t.kind == "void":
            dt = np.dtype(f"V{width}")
            t.buffer.view(dt)[t.idx[i : i + rows]] = np.frombuffer(
                src, dtype=dt, count=rows, offset=so
            )
        elif t.kind == "np":
            t.mat[t.idx[i : i + rows]] = np.frombuffer(
                src, dtype=np.uint8, count=mid, offset=so
            ).reshape(rows, width)
        else:
            source = bytearray(src[so : so + mid]) if src.readonly else src
            s = torch.frombuffer(
                source, dtype=torch.uint8, count=mid, offset=0 if src.readonly else so
            ).view(rows, width)
            target = t.t
            if t.kind == "torch64" and width % 8 == 0 and s.data_ptr() % 8 == 0:
                s = s.view(torch.int64)
                target = target.view(torch.int64)
            target.index_copy_(0, t.ids[i : i + rows], s)
    if tail:
        memoryview(t.mat[t.idx[i + rows]])[:tail] = src[so + mid : so + mid + tail]


def variant(kind):
    if kind == "base":
        return original.PayloadAssembler
    # Keep the exact baseline validation, existing regular paths, slice loop, and fallback.
    scope = {**vars(original), "_ScatterSpan": Sink, "_copy_into_scatter_u8": scatter}
    if kind in ("jit", "slices", "records", "ucx", "mpi"):
        if kind == "mpi":
            from mpi_probe import mpi_copy
            from range_sink import FUNCTIONS

            FUNCTIONS["mpi"] = mpi_copy
        from range_sink import RangeSink, into_ranges

        scope.update(_ScatterSpan=RangeSink, _copy_into_scatter_u8=into_ranges)
    bind = inspect.getsource(original._bind_destination_rows).split(
        "    views = column.byte_rows()"
    )[0]
    assert "    # General path:" in bind
    bind += f"    return _ScatterSpan({kind!r}, column, positions, unit_bytes)\n"
    exec(bind, scope)
    exec(inspect.getsource(original.PayloadAssembler), scope)
    return scope["PayloadAssembler"]
