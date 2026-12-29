"""Isolated first use and second use of an int64 offset + uint8 payload kernel."""

import time
import numpy as np

t = time.perf_counter()
from kernels import numba_loop  # noqa: E402

print("import_ms", round((time.perf_counter() - t) * 1000, 3))
a = np.arange(256 * 1024, dtype="uint8")
s = np.arange(256, dtype=np.int64) * 1024
d = s[::-1].copy()
n = np.full(256, 1024, dtype=np.int64)
for ro in [False, True]:
    b = np.empty_like(a)
    buf = np.frombuffer(a.tobytes(), np.uint8) if ro else a
    for i in range(2):
        t = time.perf_counter_ns()
        numba_loop(buf, b, s, d, n)
        print("readonly", ro, "trial", i, round((time.perf_counter_ns() - t) / 1e6, 4))
        assert np.array_equal(b.reshape(-1, 1024), a.reshape(-1, 1024)[::-1])
