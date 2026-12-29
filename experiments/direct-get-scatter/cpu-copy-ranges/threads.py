"""Two independent destinations, 4 MiB, prebuilt indices. CPU seconds per elapsed second."""

import os
import threading
import time
import csv
import random
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from kernels import numba_loop

is_mpi = bool(os.getenv("TEST_MPI"))
if is_mpi:
    from mpi_probe import MPI
else:
    from ucx_probe import UCXPlan


def run(k):
    sync = threading.Barrier(2)
    size = 4 << 20

    def worker(i):
        src = np.full(size, 37 + i, dtype=np.uint8)
        dst = np.zeros(size, dtype=np.uint8)
        lengths = np.array([1 << 20, 3 << 20], dtype=np.int64)
        so = np.array([0, 1 << 20], dtype=np.int64)
        pos = np.array([3 << 20, 0], dtype=np.int64)
        if k == "mpi":
            dt = MPI.BYTE.Create_hindexed(lengths, pos).Commit()

            def fn():
                dt.Unpack(src, 0, dst, MPI.COMM_SELF)
        elif k == "jit":

            def fn():
                numba_loop(src, dst, so, pos, lengths)
        elif k == "ucx":
            plan = UCXPlan(dst, pos, lengths)

            def fn():
                plan.copy(src, 0)
        elif k == "numpy":

            def fn():
                np.copyto(dst, src)

        fn()
        assert np.all(dst == 37 + i)
        sync.wait()
        a = time.perf_counter()
        c = time.thread_time()
        for _ in range(100):
            fn()
        c = time.thread_time() - c
        b = time.perf_counter()
        if k == "mpi":
            dt.Free()
        return a, b, c

    with ThreadPoolExecutor(2) as ex:
        r = list(ex.map(worker, range(2)))
    return sum(t[2] for t in r) / (max(t[1] for t in r) - min(t[0] for t in r))


rng = random.Random(145)
with open("threads_mpi.csv" if is_mpi else "threads.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(("trial", "kind", "effective_cpus"))
    for i in range(5):
        ks = ["numpy", "jit", "mpi" if is_mpi else "ucx"]
        rng.shuffle(ks)
        for k in ks:
            v = run(k)
            w.writerow((i, k, v))
            print(i, k, round(v, 2))
