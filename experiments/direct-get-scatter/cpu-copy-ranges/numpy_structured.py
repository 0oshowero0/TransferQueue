import numpy as np
from statistics import median
from time import perf_counter_ns
import random

rng = random.Random(913)
print("numpy", np.__version__)


def check(x):
    sizes = [rng.randrange(1, x * 2) for _ in range(rows)]
    src_offsets = np.cumsum([0] + sizes[:-1]).tolist()
    ids = list(range(rows))
    rng.shuffle(ids)
    dst_offsets = [0] * rows
    a = 0
    for i in ids:
        dst_offsets[i] = a
        a += sizes[i] + 7
    src = rng.randbytes(sum(sizes))
    dst = bytearray([97]) * a
    ref = bytearray([97]) * a

    def plan():
        names = [str(i) for i in range(rows)]
        types = [f"V{x}" for x in sizes]
        left = np.frombuffer(
            src,
            dtype=np.dtype(dict(names=names, formats=types, offsets=src_offsets)),
            count=1,
        )
        right = np.frombuffer(
            dst,
            dtype=np.dtype(dict(names=names, formats=types, offsets=dst_offsets)),
            count=1,
        )
        return left, right

    def mv():
        left = memoryview(src)
        right = memoryview(ref)
        for i, j, n in zip(src_offsets, dst_offsets, sizes):
            right[j : j + n] = left[i : i + n]

    def total():
        left, right = plan()
        np.copyto(right, left, casting="equiv")

    mv()
    total()
    assert dst == ref
    a, b = plan()

    def copyonly():
        np.copyto(b, a, casting="equiv")

    def time(f):
        data = []
        for _ in range(12):
            t0 = perf_counter_ns()
            f()
            data.append((perf_counter_ns() - t0) / 1000)
        return round(median(data), 1)

    print(
        "rows",
        rows,
        "mean",
        x,
        "dtype_setup_us",
        time(plan),
        "copy_us",
        time(copyonly),
        "both_us",
        time(total),
        "mv_us",
        time(mv),
    )


for rows, b in [(256, 256), (512, 1024), (512, 16384), (32, 262144), (4096, 256)]:
    check(b)
