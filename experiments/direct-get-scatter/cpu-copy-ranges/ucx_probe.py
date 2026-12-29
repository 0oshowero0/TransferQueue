"""Lab-only probe, 64-bit Linux with system libucs from UCX 1.20.0. No network or agent."""

import ctypes as C
import numpy as np

lib = C.CDLL("libucs.so.0")
iov_copy = lib.ucs_iov_copy
iov_copy.argtypes = (
    C.c_void_p,
    C.c_size_t,
    C.c_size_t,
    C.c_void_p,
    C.c_size_t,
    C.c_int,
)
iov_copy.restype = C.c_size_t


def make_iov(a, starts, lengths):
    if C.sizeof(C.c_size_t) != 8 or C.sizeof(C.c_void_p) != 8:
        raise RuntimeError("requires Linux 64 bit")
    if a.dtype != np.uint8 or a.ndim != 1 or not a.flags.c_contiguous:
        raise ValueError("buffer")
    if (
        starts.dtype != np.int64
        or lengths.dtype != np.int64
        or starts.ndim != 1
        or lengths.shape != starts.shape
    ):
        raise ValueError("range type")
    if (starts < 0).any() or (lengths < 0).any() or (lengths > len(a) - starts).any():
        raise ValueError("range bounds")
    table = np.empty((len(starts), 2), dtype=np.uintp)
    table[:, 0] = starts
    table[:, 0] += a.ctypes.data
    table[:, 1] = lengths
    return table


class UCXPlan:
    def __init__(self, a, starts, lengths, scatter=True):
        if scatter and not a.flags.writeable:
            raise ValueError("readonly target")
        self.buffer = a
        self.iov = make_iov(a, starts, lengths)
        self.ends = np.cumsum(lengths)
        self.scatter = scatter

    def copy(self, buf, off):
        if (
            buf.dtype != np.uint8
            or buf.ndim != 1
            or not buf.flags.c_contiguous
            or (not self.scatter and not buf.flags.writeable)
        ):
            raise ValueError("invalid buffer")
        if not len(buf):
            return
        if (
            off < 0
            or off + len(buf) > self.ends[-1]
            or np.shares_memory(self.buffer, buf)
        ):
            raise ValueError("invalid data")
        a = self.ends.searchsorted(off, side="right") if off else 0
        skip = off - self.ends[a - 1] if a else off
        iov = self.iov[a:]
        written = iov_copy(
            iov.ctypes.data,
            len(iov),
            int(skip),
            buf.ctypes.data,
            len(buf),
            int(self.scatter),
        )
        if written != len(buf):
            raise ValueError("short copy")
