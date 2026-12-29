"""Candidate used only in this isolated replay."""

import numpy as np
from kernels import numba_loop, numba_copy, records_copy

FUNCTIONS = {"jit": numba_loop, "slices": numba_copy, "records": records_copy}


class RangeSink:
    def __init__(self, kind, column, positions, unit):
        self.fn = FUNCTIONS.get(kind)
        self.dst = column.buffer
        if column.offsets is None:
            self.starts = np.asarray(positions, dtype=np.int64) * unit
            self.widths = np.full(len(positions), unit, dtype=np.int64)
        else:
            offs = column.offsets
            self.starts = (
                np.fromiter(
                    (offs[i] for i in positions), dtype=np.int64, count=len(positions)
                )
                * unit
            )
            self.widths = (
                np.fromiter(
                    (offs[i + 1] - offs[i] for i in positions),
                    dtype=np.int64,
                    count=len(positions),
                )
                * unit
            )
        if kind == "ucx":
            from ucx_probe import UCXPlan

            self.plan = UCXPlan(self.dst, self.starts, self.widths)
            return
        self.ends = np.cumsum(self.widths)
        self.src = self.ends - self.widths


def into_ranges(t, off, buf, so, nb):
    if nb <= 0:
        return
    src = np.frombuffer(buf, np.uint8, count=nb, offset=so)
    if t.fn is None:
        t.plan.copy(src, off)
        return
    if off == 0 and nb == t.ends[-1]:
        t.fn(src, t.dst, t.src, t.starts, t.widths)
        return
    a = t.ends.searchsorted(off, side="right")
    b = t.ends.searchsorted(off + nb, side="left") + 1
    s = t.src[a:b] - off
    d = t.starts[a:b].copy()
    n = t.widths[a:b].copy()
    if s[0] < 0:
        d[0] -= s[0]
        n[0] += s[0]
        s[0] = 0
    n[-1] = nb - s[-1]
    t.fn(src, t.dst, s, d, n)
