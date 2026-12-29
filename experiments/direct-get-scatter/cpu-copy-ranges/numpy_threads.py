import numpy as np
import time
import threading
from concurrent.futures import ThreadPoolExecutor

bsz = 1 << 22


def experiment(kind):
    bar = threading.Barrier(2)

    def copy(i):
        src = b"a" * (bsz + 2)
        dst = bytearray(b"b" * (bsz + 4))
        if kind == "structured":
            nf = ["a", "b"]
            ft = ["V1048576", "V3145728"]
            s = np.frombuffer(
                src, np.dtype(dict(names=nf, formats=ft, offsets=[0, 1048576])), count=1
            )
            d = np.frombuffer(
                dst, np.dtype(dict(names=nf, formats=ft, offsets=[3145729, 0])), count=1
            )
        else:
            s = np.frombuffer(src, np.uint8, count=bsz)
            d = np.frombuffer(dst, np.uint8, count=bsz)
        bar.wait()
        start = time.perf_counter()
        start_c = time.thread_time()
        for j in range(75):
            np.copyto(d, s)
        end = time.perf_counter()
        end_c = time.thread_time()
        return start, end, end_c - start_c

    with ThreadPoolExecutor(2) as ex:
        a, b = ex.map(copy, range(2))
        print(
            np.__version__,
            kind,
            "effective cpus",
            round((a[2] + b[2]) / (max(a[1], b[1]) - min(a[0], b[0])), 2),
        )


for k in ["structured", "uint8"] * 3:
    experiment(k)
