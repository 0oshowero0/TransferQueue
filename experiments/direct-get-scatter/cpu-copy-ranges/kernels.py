"""Standalone experiments on disjoint source and destination byte arrays."""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def numba_copy(src, dst, src_pos, dst_pos, lengths):
    if len(src_pos) != len(lengths) or len(dst_pos) != len(lengths):
        raise ValueError("inconsistent ranges")
    for i in range(len(lengths)):
        s, d, n = src_pos[i], dst_pos[i], lengths[i]
        if s < 0 or d < 0 or n < 0 or n > len(src) - s or n > len(dst) - d:
            raise ValueError("invalid byte range")
        dst[d : d + n] = src[s : s + n]


@njit(cache=True, nogil=True)
def numba_loop(src, dst, src_pos, dst_pos, lengths):
    if len(src_pos) != len(lengths) or len(dst_pos) != len(lengths):
        raise ValueError("inconsistent ranges")
    for i in range(len(lengths)):
        s, d, n = src_pos[i], dst_pos[i], lengths[i]
        if s < 0 or d < 0 or n < 0 or n > len(src) - s or n > len(dst) - d:
            raise ValueError("invalid byte range")
        for j in range(n):
            dst[d + j] = src[s + j]


def records_copy(src, dst, src_pos, dst_pos, lengths):
    if not len(lengths):
        return
    formats = ["V%d" % n for n in lengths]

    def record(a, offsets, prefix):
        names = [prefix + str(i) for i in range(len(formats))]
        return np.frombuffer(
            a,
            dtype=np.dtype(dict(names=names, formats=formats, offsets=offsets)),
            count=1,
        )

    np.copyto(record(dst, dst_pos, "d"), record(src, src_pos, "s"), casting="unsafe")


if __name__ == "__main__":
    from time import perf_counter as t
    from statistics import median

    rng = np.random.default_rng(252)
    for w in [256, 1024, 16384, 262144]:
        n = min(4096, 32 * 1024**2 // w)
        sizes = rng.integers(w // 2, w + w // 2, n)
        p = sizes.cumsum() - sizes
        q = p + rng.integers(0, 4, n) + np.arange(n) * 4
        a = rng.integers(0, 256, sizes.sum(), dtype="uint8")
        ref = np.zeros(q[-1] + sizes[-1], dtype="uint8")
        for i, j, width in zip(p, q, sizes):
            ref[j : j + width] = a[i : i + width]
        for f in [numba_copy, numba_loop, records_copy]:
            b = np.zeros_like(ref)
            start = t()
            f(a, b, p, q, sizes)
            init = (t() - start) * 1e3
            assert np.array_equal(b, ref)
            trials = []
            for _ in range(16):
                start = t()
                f(a, b, p, q, sizes)
                trials.append((t() - start) * 1e3)
            print(w, n, f.__name__, round(init, 3), round(median(trials), 3))
