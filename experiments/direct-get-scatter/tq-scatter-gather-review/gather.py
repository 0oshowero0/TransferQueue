"""One source, one pre-touched outgoing window. Share all PayloadPlan builder costs."""

import csv
import sys
from time import perf_counter_ns
from statistics import median
import numpy as np
from transfer_queue.storage.payload_transfer.codec import PayloadPlan
from range_sink import FUNCTIONS


def test(n, mean, writer):
    rng = np.random.default_rng(123 + n)
    sizes = rng.integers(mean // 2, mean + mean // 2 + 1, size=n, dtype=np.int64)
    shuffle = rng.permutation(n)
    positions = (sizes.cumsum() - sizes + np.arange(n) * 19)[shuffle].tolist()
    lengths = sizes[shuffle].tolist()
    a = rng.integers(0, 256, int(sizes.sum() + n * 19), dtype=np.uint8)
    a.flags.writeable = False
    b = np.zeros(sizes.sum(), np.uint8)
    expected = np.concatenate([a[s : s + m] for s, m in zip(positions, lengths)])
    assert len(b) <= 32 << 20

    def run(variant):
        plan = PayloadPlan()
        key = plan.add_source(memoryview(a))
        for s, m in zip(positions, lengths, strict=True):
            plan.add_segment(key, m, s)
        try:
            if variant == "base":
                plan.write_slice(memoryview(b), 0, len(b))
            else:
                # Single source. Charge the prototype for adapting TQ's lists to native arrays.
                data = np.frombuffer(plan._sources[0], np.uint8)
                starts = np.asarray(plan._src_offsets, dtype=np.int64)
                ends = np.asarray(plan._seg_ends, dtype=np.int64)
                offsets = np.empty_like(ends)
                offsets[0] = 0
                offsets[1:] = ends[:-1]
                FUNCTIONS[variant](data, b, starts, offsets, ends - offsets)
        finally:
            plan.close()

    results = {k: [] for k in ("base", "rust", "jit")}
    order = list(results)
    for trial in range(-4, 21):
        rng.shuffle(order)
        for k in order:
            if trial < 0:
                b.fill(0)
            start = perf_counter_ns()
            run(k)
            elapsed = (perf_counter_ns() - start) / 1e3
            if trial < 0:
                assert np.array_equal(b, expected)
            else:
                results[k].append(elapsed)
                writer.writerow([n, mean, len(b), k, trial, elapsed])
    print(n, mean, " ".join(f"{k}={median(v):.1f}" for k, v in results.items()))


with open(sys.argv[1] if len(sys.argv) > 1 else "put.csv", "w") as f:
    w = csv.writer(f)
    w.writerow("ranges mean_bytes bytes kind trial us".split())
    for dims in [(16, 256), (512, 1024), (4096, 256), (512, 16384), (32, 262144)]:
        test(*dims, w)
