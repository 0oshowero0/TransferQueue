"""Validate the same extension binary with several Python/NumPy installations."""

import mmap
import sys
import numpy as np
from copy_probe import copy_ranges
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier


def check_invalid():
    a = np.arange(128, dtype=np.uint8)
    b = np.full_like(a, 31)
    idx = np.array([0, 4], dtype=np.int64)
    src = idx.copy()
    dst = idx.copy()
    sizes = np.array([4, 3], dtype=np.int64)
    ignored = np.zeros(len(a), dtype=np.uint8)
    ignored.flags.writeable = False
    bad = [
        (0, a[::2]),
        (0, a.view(np.uint16)),
        (1, a),
        (1, a[1:]),
        (1, ignored),
        (1, b[::2]),
        (2, src[:1]),
        (2, src.astype(np.int32)),
        (2, src.astype(">i8")),
        (2, src.reshape(2, 1)),
        (2, np.array([0, -1], np.int64)),
        (3, np.frombuffer(bytes(17), np.int64, offset=1)),
        (3, np.arange(4, dtype=np.int64)[::2]),
        (3, np.array([0, 127], np.int64)),
        (4, np.array([3, -1], np.int64)),
        (4, np.array([3, 2**63 - 1], np.int64)),
    ]
    for i, (pos, v) in enumerate(bad):
        args = [a, b, src, dst, sizes]
        args[pos] = v
        try:
            copy_ranges(*args)
        except (BufferError, ValueError, TypeError):
            pass
        else:
            raise AssertionError(("accepted bad argument", i, pos, v))
        assert (b == 31).all() and np.array_equal(a, np.arange(128, dtype=np.uint8))
    empty = np.array([], np.int64)
    copy_ranges(a, b, empty, empty, empty)
    copy_ranges(a, b, idx * 0, idx, sizes)
    assert np.array_equal(b[:7], [0, 1, 2, 3, 0, 1, 2])
    print(
        len(bad),
        "invalid calls rejected before writes, plus empty and repeated-source cases",
    )


def check_ranges():
    rng = np.random.default_rng(837)
    for _ in range(300):
        sizes = rng.integers(0, 1067, size=rng.integers(1, 81), dtype=np.int64)
        sizes[0] = 0
        p = rng.permutation(len(sizes))
        off = np.empty_like(p)
        off[p] = (sizes[p] + 7).cumsum() - sizes[p] - 7
        a = rng.integers(0, 256, size=sizes.sum() + len(p) * 7, dtype=np.uint8)
        a.flags.writeable = False
        stream = np.empty(sizes.sum(), np.uint8)
        start = sizes.cumsum() - sizes
        out = np.full_like(a, 211)
        ref = out.copy()
        for pos, length in zip(off, sizes):
            ref[pos : pos + length] = a[pos : pos + length]
        for gather, chunk in [(True, 1223), (False, 967)]:
            for lo in range(0, len(stream), chunk):
                part = stream[lo : lo + chunk]
                begin = np.maximum(start, lo)
                end = np.minimum(start + sizes, lo + part.size)
                keep = end > begin
                ip = (off + begin - start)[keep]
                op = (begin - lo)[keep]
                lengths = (end - begin)[keep]
                if gather:
                    copy_ranges(a, part, ip, op, lengths)
                else:
                    copy_ranges(part, out, op, ip, lengths)
            stream.flags.writeable = False
            if gather:
                assert stream.tobytes() == b"".join(
                    a[i : i + n] for i, n in zip(off, sizes)
                )
        assert np.array_equal(out, ref)
    print("300 randomized multi-window gather/scatter pairs passed")


def check_concurrent():
    n = 8
    out = np.full((1024, n, 1008), 179, dtype=np.uint8)
    flat = out.reshape(-1)
    ready = Barrier(n)

    def write(i):
        a = np.full((1024 * 1007,), i, np.uint8)
        starts = np.arange(1024, dtype=np.int64)
        dest = (starts * n + i) * 1008
        lens = np.full(1024, 1007, dtype=np.int64)
        ready.wait(timeout=10)
        for _ in range(32):
            copy_ranges(a, flat, starts * 1007, dest, lens)

    with ThreadPoolExecutor(n) as pool:
        list(pool.map(write, range(n)))
    assert (out[:, :, -1] == 179).all() and (
        out[:, :, :-1] == np.arange(n)[None, :, None]
    ).all()
    print("8 workers writing interleaved disjoint blocks, sentinel bytes checked")


def check_large_offset():
    n = 2**31 + 27
    with mmap.mmap(-1, n + 9, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as buf:
        dst = np.frombuffer(buf, dtype=np.uint8)
        a = np.arange(8, dtype=np.uint8)
        b = np.full_like(a, 239)
        zero = np.array([0], np.int64)
        start = np.array([n], np.int64)
        count = np.array([8], np.int64)
        copy_ranges(a, dst, zero, start, count)
        copy_ranges(dst, b, start, zero, count)
        assert np.array_equal(a, b) and dst[-1] == 0
        del dst
    print("64-bit offsets past 2 GiB passed")


if __name__ == "__main__":
    print(sys.version.split()[0], np.__version__)
    check_invalid()
    check_ranges()
    check_concurrent()
    check_large_offset()
