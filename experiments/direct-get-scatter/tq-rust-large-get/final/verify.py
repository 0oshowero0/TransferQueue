"""Functional checks for copy_probe, outside the TQ repository. No timings."""

from concurrent.futures import ThreadPoolExecutor
import platform
from threading import Barrier

import numpy as np

from copy_block import copy_ranges


def coords(rng, lengths):
    order = rng.permutation(lengths.size)
    padded = lengths[order] + rng.integers(1, 14, size=order.size)
    offsets = np.empty_like(lengths)
    offsets[order] = padded.cumsum() - padded
    return offsets, int(padded.sum() + 5)


def random_copies():
    rng = np.random.default_rng(791)
    for trial in range(160):
        widths = rng.integers(0, 1025, size=rng.integers(2, 65), dtype=np.int64)
        widths[0] = 0
        source, ns = coords(rng, widths)
        target, nd = coords(rng, widths)
        a = rng.integers(0, 256, size=ns, dtype=np.uint8)
        if trial % 2 == 0:
            a = np.frombuffer(a.tobytes(), dtype=np.uint8)
        b = np.full(nd, 91, dtype=np.uint8)
        expected = b.copy()
        for s, d, n in zip(source, target, widths):
            expected[d : d + n] = a[s : s + n]
        copy_ranges(a, b, source, target, widths)
        assert np.array_equal(b, expected)
        flat = np.zeros(widths.sum(), dtype=np.uint8)
        positions = widths.cumsum() - widths
        copy_ranges(a, flat, source, positions, widths)
        b.fill(91)
        copy_ranges(flat, b, positions, target, widths)
        assert np.array_equal(b, expected)
    print(
        "160 random layouts passed for both direct copies and gather/scatter round trips"
    )


def checked_errors():
    a = np.arange(128, dtype=np.uint8)
    b = np.full(128, 203, dtype=np.uint8)
    readonly = np.frombuffer(b.tobytes(), dtype=np.uint8)
    misaligned = np.ndarray((2,), dtype=np.int64, buffer=bytearray(17), offset=1)
    z = np.array([0, 2], dtype=np.int64)
    n = np.array([2, 4], dtype=np.int64)
    negative = np.array([0, -1], dtype=np.int64)
    huge = np.array([2, 2**63 - 1], dtype=np.int64)
    errors = [
        (ValueError, a, b, z, z, n[0:1]),
        (ValueError, a, b, z, z, huge),
        (ValueError, a, b, z, huge, n),
        (ValueError, a, b, huge, z, n),
        (ValueError, a, b, negative, z, n),
        (ValueError, a, b, z, negative, n),
        (ValueError, a, b, z, z, negative),
        (ValueError, a, readonly, z, z, n),
        (ValueError, a[::2], b, z, z, n),
        (ValueError, a, b[::2], z, z, n),
        (ValueError, a, b, z[::-1], z, n),
        (ValueError, a, b, z, misaligned, n),
        (ValueError, a[:-1], a[1:], z, z, n),
        (TypeError, a, b, z.astype(np.int32), z, n),
        (TypeError, a, b, z, z, n.astype(np.uint64)),
        (TypeError, a, b, z, z.astype(z.dtype.newbyteorder("S")), n),
        (TypeError, a.reshape(32, 4), b, z, z, n),
        (TypeError, a.view(np.int8), b, z, z, n),
    ]
    for exception, *args in errors:
        try:
            copy_ranges(*args)
        except exception:
            pass
        else:
            raise AssertionError(f"expected {exception.__name__}")
        # In particular, later invalid spans must fail before an earlier valid write.
        assert (b == 203).all()
        assert np.array_equal(a, np.arange(128, dtype=np.uint8))
    zeros = np.zeros(1, dtype=np.int64)
    copy_ranges(a[:0], b[:0], zeros, zeros, zeros)
    copy_ranges(a, b, z[:0], z[:0], z[:0])
    print(len(errors), "invalid inputs rejected before writes, 2 empty copies passed")


def concurrent_copies():
    # Concurrent destinations are disjoint by construction, like one OutputColumn.
    workers, rows, width = 16, 257, 193
    target = np.full(workers * rows * width, 244, dtype=np.uint8)
    barrier = Barrier(workers, timeout=15)
    src_offsets = np.arange(rows, dtype=np.int64) * width
    lengths = np.full(rows, width, dtype=np.int64)

    def run(slot):
        a = np.frombuffer(bytes([slot]) * (width * rows), dtype=np.uint8)
        dst_offsets = src_offsets * workers + slot * width
        for _ in range(16):
            barrier.wait()
            copy_ranges(a, target, src_offsets, dst_offsets, lengths)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, range(workers)))
    assert (
        target.reshape(rows, workers, width) == np.arange(workers)[None, :, None]
    ).all()
    print("16 threads x 16 calls to disjoint rows of one destination passed")


if __name__ == "__main__":
    print(platform.python_version(), np.__version__)
    random_copies()
    checked_errors()
    concurrent_copies()
