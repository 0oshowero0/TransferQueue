import mmap
import resource
import time
import random
import csv
import ctypes as C
import numpy as np

ops = C.CDLL("./density.so")


def alloc():
    return np.frombuffer(
        mmap.mmap(-1, 128 << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS), np.uint8
    )


a = alloc()
b = alloc()
a.reshape(512, -1)[:] = np.arange(512, dtype=np.uint16)[:, None] % 241
rng = random.Random(75)
p = np.random.default_rng(333).permutation(512).astype(np.uint32)
ap, bp, pp = [C.c_void_p(x.ctypes.data) for x in [a, b, p]]
labels = ["memcpy", "rep", "avx2", "chunk2k", "rep4k"]


def do(k, kind):
    b.fill(255)
    assert ops.cold_prefixes(bp, k) == 0
    before = resource.getrusage(1)
    t = time.perf_counter_ns()
    ops.copy_512(bp, ap, pp, kind)
    elapsed = (time.perf_counter_ns() - t) / 1e6
    after = resource.getrusage(1)
    return elapsed, after.ru_minflt - before.ru_minflt


with open("density.csv", "w") as f:
    w = csv.writer(f)
    w.writerow("round pages_per_row fn ms faults".split())
    for i in range(-1, 7):
        cases = [(k, j) for k in [0, 1, 4, 16, 32, 48, 64] for j in range(len(labels))]
        rng.shuffle(cases)
        for k, j in cases:
            e, x = do(k, j)
            if i == -1:
                assert np.array_equal(b.reshape(512, -1)[p], a.reshape(512, -1))
            else:
                w.writerow([i, k, labels[j], e, x])
        f.flush()
print("Each row 256KiB, 512 rows. 7 rounds median. Milliseconds.")
raw = list(csv.DictReader(open("density.csv")))
print("pages per row, faults", *labels)
for k in (0, 1, 4, 16, 32, 48, 64):
    rows = [r for r in raw if int(r["pages_per_row"]) == k]
    print(
        k,
        int(np.median([int(r["faults"]) for r in rows])),
        *[
            round(float(np.median([float(r["ms"]) for r in rows if r["fn"] == fn])), 2)
            for fn in labels
        ],
    )
for fn in labels:
    rows = [r for r in raw if r["fn"] == fn]
    x = np.array([int(r["faults"]) for r in rows])
    y = np.array([float(r["ms"]) for r in rows])
    m, c = np.polyfit(x, y, 1)
    print(
        fn,
        "ns per fault",
        round(m * 1e6, 1),
        "base ms",
        round(c, 2),
        "R2",
        round(np.corrcoef(x, y)[0, 1] ** 2, 3),
    )
