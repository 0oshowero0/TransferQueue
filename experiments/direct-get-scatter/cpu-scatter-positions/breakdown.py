"""Serial stage attribution. Touch all data before timing. No threadpool / no routing."""

import csv
import gc
import random
import statistics as stats
import time
from itertools import accumulate

from transfer_queue.storage.payload_transfer.direct_get import (
    DirectTensorDestination,
    OutputColumn,
)

from variants import np, torch, variant


def profile(n, width, ragged, rounds, writer):
    rng = random.Random(772)
    ids = list(range(n))
    rng.shuffle(ids)
    sizes = [
        rng.randint(width // 8, width * 3 // 8) if ragged else width // 4
        for _ in range(n)
    ]
    offsets = tuple(accumulate(sizes, initial=0)) if ragged else None
    shape = (sum(sizes),) if ragged else (n, width // 4)
    cases = []
    for q in range(16):
        pos = tuple(sorted(ids[q::16]))
        shapes = [(sizes[i],) for i in pos]
        nb = sum(a[0] for a in shapes) * 4
        meta = dict(frames=[], strided=[], tensor_lists=[("x", "int32", shapes, nb)])
        cases.append((pos, meta, memoryview(np.full(nb, q, dtype=np.uint8))))
    kinds = ["base", "mv"] if ragged else ["base", "np", "torch8", "torch64"]
    mods = {k: variant(k) for k in kinds}

    def trial(k):
        col = OutputColumn(shape, torch.int32, offsets)
        col.buffer.fill(253)
        s = time.perf_counter_ns()
        if k == "base":
            col.byte_rows()
        a = time.perf_counter_ns()
        asms = [
            mods[k](meta, destinations={"x": DirectTensorDestination(col, pos)})
            for pos, meta, _ in cases
        ]
        b = time.perf_counter_ns()
        for asm, (_, __, raw) in zip(asms, cases):
            for p in range(0, len(raw), 32 << 20):
                buf = raw[p : p + (32 << 20)]
                asm.consume_slice(buf, p, len(buf))
        c = time.perf_counter_ns()
        for asm in asms:
            asm.finish()
        del asms, asm
        d = time.perf_counter_ns()
        # Keep the final buffer alive. Time only the release of the owner's metadata.
        output = col.buffer
        del col
        e = time.perf_counter_ns()
        if t < 0:
            assert np.all(output != 253) and output.size == sum(sizes) * 4
        return [
            (v - u) / 1e6 for u, v in ((s, a), (a, b), (b, c), (c, d), (d, e), (s, e))
        ]

    gc.collect()
    rows = {k: [] for k in kinds}
    for t in range(-2, rounds):
        rng.shuffle(kinds)
        for k in kinds:
            r = trial(k)
            if t >= 0:
                writer.writerow([n, width, ragged, t, k, *r])
                rows[k].append(r)
    for k, v in rows.items():
        print(
            n,
            width,
            ragged,
            k,
            " ".join(f"{stats.median(x):.3f}" for x in zip(*v)),
            flush=True,
        )


torch.set_num_threads(2)
with open("breakdown.csv", "w") as fp:
    w = csv.writer(fp)
    w.writerow(
        "n mean_bytes ragged trial kind byte_rows_ms bind_ms copy_ms clear_ms release_ms elapsed_ms".split()
    )
    for args in [
        (8192, 1024, False, 11),
        (65536, 4096, False, 7),
        (512, 262144, False, 9),
        (8192, 1024, True, 11),
        (8192, 16384, True, 9),
    ]:
        profile(*args, w)
