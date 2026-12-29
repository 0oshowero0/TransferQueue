import ctypes as C
from pathlib import Path
import copy_probe
import hashlib
import mmap
import resource
import os
import time
import random
import collections
import csv
import sys
import torch
import numpy as np
from copy_probe import copy_ranges

torch.set_num_threads(1)
threads = torch.get_num_threads()
pc = C.CDLL("./pc.so")
sample = np.empty(65536, np.uint64)


def maps():
    for row in open("/proc/self/maps"):
        cols = row.rstrip().split()
        if len(cols) < 5:
            continue
        lo, hi = [int(x, 16) for x in cols[0].split("-")]
        yield (
            lo,
            hi,
            lo - int(cols[2], 16),
            os.path.basename(cols[-1]) if len(cols) > 5 else "(anon)",
        )


def where(ip):
    for lo, hi, base, nm in maps():
        if lo <= ip < hi:
            return nm, hex(ip - base)
    return None, hex(ip)


def sample_pc(label, cb):
    pc.start_pc(C.c_void_p(sample.ctypes.data), len(sample))
    until = time.monotonic() + 0.42
    while time.monotonic() < until:
        cb()
    n = pc.stop_pc()
    hot = collections.Counter(map(int, sample[:n]))
    print(label, n, [(*where(ip), k) for ip, k in hot.most_common(7)])


print(
    "env",
    os.environ.get("GLIBC_TUNABLES"),
    os.sched_getaffinity(0),
    threads,
    torch.__version__,
    torch.backends.cpu.get_cpu_capability(),
)
memcpy = C.cast(C.CDLL(None).memcpy, C.c_void_p).value
print("selected memcpy", where(memcpy))
base = next(b for lo, hi, b, nm in maps() if lo <= memcpy < hi)


# Only the original local builds have these specific ELF addresses.
def matches(file, signature):
    return (
        Path(file).is_file()
        and hashlib.sha256(Path(file).read_bytes()).hexdigest() == signature
    )


if (
    memcpy - base == 0x16D740
    and matches(
        "/lib/x86_64-linux-gnu/libc.so.6",
        "bff8750fe719e6000791b88b11747dce8772c37118d0b2348044b70819d13835",
    )
    and any(
        lo <= base + 0x1D33D8 <= hi - 8 for lo, hi, b, n in maps() if n == "libc.so.6"
    )
    and any(lo <= base + 0x1DA540 and base + 0x1DA558 <= hi for lo, hi, b, n in maps())
):
    print(
        "rep_movsb_threshold, stop, nt",
        *[
            C.c_size_t.from_address(base + x).value
            for x in (0x1D33D8, 0x1DA548, 0x1DA550)
        ],
    )
if matches(
    copy_probe.__file__,
    "9ea963d98e74608ea9fe3ef7ce7bbf5339cf6f72e0b0a199862e3ac370dd1c56",
):
    extbase = next(
        b for lo, hi, b, nm in maps() if nm == Path(copy_probe.__file__).resolve().name
    )
    if any(lo <= extbase + 0x715B8 <= hi - 8 for lo, hi, b, n in maps()):
        print(
            "resolved memcpy", where(C.c_size_t.from_address(extbase + 0x715B8).value)
        )


def do(sizes, tag, delta, writer, prof):
    lens = sizes.tolist()
    n = len(lens)
    total = sum(lens)
    dbytes = mmap.mmap(-1, total + 4096, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    sbytes = mmap.mmap(-1, total + 4096, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    a = np.frombuffer(sbytes, np.uint8, count=total, offset=16)
    b = np.frombuffer(dbytes, np.uint8, count=total, offset=16 + delta)
    a.fill(51)
    b.fill(66)
    choices = np.random.default_rng(321).permutation(n)
    d = (sizes.cumsum() - sizes)[choices]
    lengths = sizes[choices]
    s = lengths.cumsum() - lengths
    tt = torch.from_numpy(a)
    out = torch.from_numpy(b).split(lens)
    views = [out[z] for z in choices]
    r = lengths.tolist()
    ops = {
        "rust": lambda: copy_ranges(a, b, s, d, lengths),
        "torch": lambda: torch.split_with_sizes_copy(tt, r, out=views),
    }
    for fname, op in ops.items():
        b.fill(77)
        op()
        assert (b == 51).all()
    rng = random.Random(9)
    for start in ["madvise", "resident"]:

        def run(op):
            if start == "madvise":
                dbytes.madvise(mmap.MADV_DONTNEED)
            before = resource.getrusage(1)
            now = time.perf_counter_ns()
            op()
            elapsed = (time.perf_counter_ns() - now) / 1e6
            after = resource.getrusage(1)
            return (
                elapsed,
                (after.ru_utime - before.ru_utime) * 1e3,
                (after.ru_stime - before.ru_stime) * 1e3,
                after.ru_minflt - before.ru_minflt,
            )

        stats = {k: [] for k in ops}
        for i in range(-2, 9):
            kinds = list(ops)
            rng.shuffle(kinds)
            for k in kinds:
                t = run(ops[k])
                if i >= 0:
                    stats[k].append(t)
                    writer.writerow([tag, delta, start, i, k, *t])
        for k in ops:
            print(
                tag,
                delta,
                start,
                k,
                "wall/user/sys/minflt",
                np.round(np.median(stats[k], axis=0), 2),
            )
            if prof and start == "madvise":
                sample_pc(k, lambda: run(ops[k]))


with open(sys.argv[1] + ".csv", "w") as f:
    w = csv.writer(f)
    w.writerow("case delta start trial fn ms usr sys faults".split())
    do(np.full(512, 1 << 18, np.int64), "uniform", 0, w, True)
    do(
        np.random.default_rng(123).integers(1 << 15, (3 << 15) + 1, 512) * 4,
        "ragged",
        0,
        w,
        False,
    )
    do(np.full(512, 1 << 18, np.int64), "uniform", 128, w, False)
