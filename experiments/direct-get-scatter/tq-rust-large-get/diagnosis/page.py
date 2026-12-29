import mmap
import resource
import time
import random
import csv
import ctypes as C
import numpy as np

ops = C.CDLL("./page.so")


def alloc():
    return mmap.mmap(
        -1, (128 << 20) + 4096, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
    )


A = alloc()
B = alloc()
p = np.random.default_rng(333).permutation(512).astype(np.uint32)
rng = random.Random(16)
fns = [
    ("libc", 262144, 0, 0),
    ("libc4", 4096, 0, 0),
    ("libc4aligned", 4096, 1, 0),
    ("rep", 262144, 0, 1),
    ("rep4", 4096, 0, 1),
    ("rep4aligned", 4096, 1, 1),
    ("rep8aligned", 8192, 1, 1),
    ("libc2", 2048, 0, 0),
]
with open("page.csv", "w") as f:
    w = csv.writer(f)
    w.writerow("delta round fn ms faults".split())
    for off in [16, 1123, 0]:
        a = np.frombuffer(A, np.uint8, offset=16, count=128 << 20)
        b = np.frombuffer(B, np.uint8, offset=off, count=128 << 20)
        a.reshape(512, -1)[:] = np.arange(512, dtype=np.uint16)[:, None] % 241
        ap, bp, pp = [C.c_void_p(x.ctypes.data) for x in [a, b, p]]
        order = fns.copy()
        for i in range(-1, 7):
            rng.shuffle(order)
            for name, k, h, asm in order:
                B.madvise(mmap.MADV_DONTNEED)
                faults = resource.getrusage(1).ru_minflt
                t = time.perf_counter_ns()
                ops.copy_512(bp, ap, pp, k, h, asm)
                e = (time.perf_counter_ns() - t) / 1e6
                faults = resource.getrusage(1).ru_minflt - faults
                if i == -1:
                    assert np.array_equal(b.reshape(512, -1)[p], a.reshape(512, -1))
                else:
                    w.writerow([off, i, name, e, faults])
        f.flush()
raw = list(csv.DictReader(open("page.csv")))
print("offset", *(fn for fn, *_ in fns))
for off in (16, 1123, 0):
    print(
        off,
        *[
            round(
                float(
                    np.median(
                        [
                            float(r["ms"])
                            for r in raw
                            if r["fn"] == fn and int(r["delta"]) == off
                        ]
                    )
                ),
                2,
            )
            for fn, *_ in fns
        ],
    )
