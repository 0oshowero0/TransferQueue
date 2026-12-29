"""Correctness checks for the local Rust copy_ranges prototype. No Ray or network."""

import mmap
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
from tq_ranges import copy_ranges


def ints(*items):
    return np.asarray(items, dtype=np.int64)


def check_bad_inputs():
    src = np.arange(42, dtype=np.uint8)
    dst = np.full_like(src, 129)
    offsets = ints(0, 16)
    good = (src, dst, offsets, offsets, ints(1, 1))
    bad = [
        (0, src[::2]),
        (0, src.reshape(1, -1)),
        (0, src.view(np.uint16)),
        (1, src),
        (1, src[2:]),
        (1, dst[::2]),
        (1, dst.tobytes()),
        (2, ints(0)),
        (2, ints(2, -1)),
        (2, ints(2, 42)),
        (2, np.asarray([0, 2], dtype=np.int32)),
        (2, ints(0, 0).astype(">i8" if np.little_endian else "<i8")),
        (2, ints(1, 2, 3, 4)[::2]),
        (3, ints(2, 2**63 - 1)),
        (3, ints(2, -1)),
        (3, np.frombuffer(bytes(17), offset=1, dtype=np.int64)),
        (3, ints(0, 1).reshape(1, -1)),
        (4, ints(1, -1)),
        (4, ints(1, 2**63 - 1)),
    ]
    for i, value in bad:
        args = list(good)
        args[i] = value
        try:
            copy_ranges(*args)
        except (ValueError, BufferError):
            pass
        else:
            raise AssertionError(f"unexpected success for arg {i} = {value!r}")
        assert np.all(dst == 129), "failed validation must precede all writes"
        assert np.array_equal(src, np.arange(42, dtype=np.uint8))
    copy_ranges(src, dst, ints(42), ints(42), ints(0))
    copy_ranges(b"", bytearray(), ints(), ints(), ints())
    assert np.all(dst == 129)
    # Duplicate sources are allowed. No two writes here overlap.
    copy_ranges(b"abc", dst, ints(0, 0), ints(20, 0), ints(3, 3))
    assert dst[:3].tobytes() == dst[20:23].tobytes() == b"abc"
    assert np.all(dst[3:20] == 129) and np.all(dst[23:] == 129)
    print(
        f"{len(bad)} rejected calls unchanged, empty ranges and repeated sources passed"
    )


def check_random():
    rng = np.random.default_rng(730)
    for trial in range(500):
        n = rng.integers(1, 65)
        sizes = rng.integers(0, 331, size=n, dtype=np.int64)
        sizes[-1] = 0
        lengths = sizes.tolist()

        def layout():
            idx = rng.permutation(n)
            starts = np.empty(n, np.int64)
            gaps = rng.integers(1, 31, size=n)
            ends = (sizes[idx] + gaps).cumsum()
            starts[idx] = ends - sizes[idx]
            return starts, ends[-1] + 11

        s, src_size = layout()
        d, dst_size = layout()
        a = rng.integers(0, 256, src_size, dtype=np.uint8)
        a.flags.writeable = bool(trial % 2)
        b = np.full(dst_size, 17, np.uint8)
        expected = b.copy()
        for x, y, count in zip(s, d, lengths):
            expected[y : y + count] = a[x : x + count]
        copy_ranges(a, b, s, d, sizes)
        assert np.array_equal(b, expected)
        # The packed stream is split at arbitrary byte boundaries in both directions.
        starts = sizes.cumsum() - sizes
        raw = np.empty(sizes.sum(), np.uint8)
        for pos in range(0, raw.size, 411):
            window = raw[pos : pos + 411]
            lo = np.maximum(starts, pos)
            hi = np.minimum(starts + sizes, pos + window.size)
            keep = hi > lo
            copy_ranges(
                a, window, (s + lo - starts)[keep], (lo - pos)[keep], (hi - lo)[keep]
            )
        assert raw.tobytes() == b"".join(
            a[x : x + y].tobytes() for x, y in zip(s, sizes)
        )
        b.fill(17)
        raw.flags.writeable = False
        for pos in range(0, raw.size, 173):
            window = raw[pos : pos + 173]
            lo = np.maximum(starts, pos)
            hi = np.minimum(starts + sizes, pos + window.size)
            keep = hi > lo
            copy_ranges(
                window, b, (lo - pos)[keep], (d + lo - starts)[keep], (hi - lo)[keep]
            )
        assert np.array_equal(b, expected)
    print(
        "500 irregular layouts, each with direct, windowed gather and windowed scatter passed"
    )


def check_large_offsets():
    # Sparse anonymous map. Touch just one page beyond the signed 32-bit limit.
    off = 2**31 + 39
    with mmap.mmap(-1, off + 4, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as buf:
        copy_ranges(b"xyz", buf, ints(0), ints(off), ints(3))
        out = bytearray(3)
        copy_ranges(buf, out, ints(off), ints(0), ints(3))
        assert out == b"xyz" and buf[off + 3] == 0
    print("byte offsets above 2 GiB passed")


def check_parallel():
    workers, rows, width = 8, 256, 1027
    output = np.full((rows, workers, width + 1), 31, dtype=np.uint8)
    flat = output.reshape(-1)
    ready = Barrier(workers)

    def run(i):
        source = np.full(rows * width, i, np.uint8)
        source.flags.writeable = False
        src = np.arange(rows, dtype=np.int64) * width
        dst = (np.arange(rows, dtype=np.int64) * workers + i) * (width + 1)
        lengths = np.full(rows, width, np.int64)
        ready.wait(timeout=15)
        for _ in range(48):
            copy_ranges(source, flat, src, dst, lengths)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, range(workers)))
    assert np.all(output[:, :, -1] == 31)
    assert np.all(output[:, :, :-1] == np.arange(workers)[None, :, None])
    print("8 workers writing interleaved disjoint ranges in the same buffer passed")


if __name__ == "__main__":
    check_bad_inputs()
    check_random()
    check_large_offsets()
    check_parallel()
