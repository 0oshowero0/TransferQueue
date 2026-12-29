"""Single source -> one (pre-touched) window. Include plan creation and disposal."""

import csv
import os
import time
import statistics
import numpy as np
from transfer_queue.storage.payload_transfer.codec import PayloadPlan
from kernels import numba_loop, records_copy

is_mpi = bool(os.getenv("TEST_MPI"))
if is_mpi:
    from mpi_probe import mpi_stream
else:
    from ucx_probe import UCXPlan


def bench(rows, mean, writer):
    rng = np.random.default_rng(123 + rows)
    widths = rng.integers(mean // 2, 3 * mean // 2 + 1, size=rows, dtype=np.int64)
    order = rng.permutation(rows)
    starts = (widths.cumsum() - widths + np.arange(rows) * 19)[order]
    sizes = widths[order]
    a = rng.integers(0, 256, int(widths.sum() + rows * 19), dtype=np.uint8)
    a.flags.writeable = False
    b = np.zeros(widths.sum(), np.uint8)
    expected = np.concatenate([a[s : s + n] for s, n in zip(starts, sizes)])
    assert len(b) <= 32 << 20
    positions = starts.tolist()
    lengths = sizes.tolist()

    def run(k):
        if k == "base":
            plan = PayloadPlan()
            key = plan.add_source(memoryview(a))
            for s, n in zip(positions, lengths):
                plan.add_segment(key, n, s)
            plan.write_slice(memoryview(b), 0, len(b))
            plan.close()
        else:
            pos = np.asarray(positions, np.int64)
            lens = np.asarray(lengths, np.int64)
            if k == "mpi":
                mpi_stream(b, a, pos, lens, False)
            elif k == "ucx":
                UCXPlan(a, pos, lens, scatter=False).copy(b, 0)
            elif k == "concat":
                np.concatenate(
                    [a[s : s + n] for s, n in zip(positions, lengths)], out=b
                )
            else:
                fn = {"jit": numba_loop, "records": records_copy}[k]
                fn(a, b, pos, lens.cumsum() - lens, lens)

    kinds = (
        ["base", "jit", "mpi"]
        if is_mpi
        else ["base", "jit", "ucx", "records", "concat"]
    )
    ts = {k: [] for k in kinds}
    for trial in range(-3, 15):
        rng.shuffle(kinds)
        for k in kinds:
            if trial < 0:
                b.fill(0)
            start = time.perf_counter_ns()
            run(k)
            us = (time.perf_counter_ns() - start) / 1000
            if trial < 0:
                assert np.array_equal(b, expected)
            else:
                ts[k].append(us)
                writer.writerow([rows, mean, len(b), k, trial, us])
    print(
        rows, mean, " ".join(f"{k}={statistics.median(v):.2f}" for k, v in ts.items())
    )


with open("gather_mpi.csv" if is_mpi else "gather.csv", "w") as f:
    w = csv.writer(f)
    w.writerow("ranges mean_width bytes kind trial us".split())
    for args in [(16, 256), (512, 1024), (4096, 256), (512, 16384), (32, 262144)]:
        bench(*args, w)
