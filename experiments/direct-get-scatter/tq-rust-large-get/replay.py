"""Manager CPU replay. No Ray, networking or TQ code changes."""

import argparse
import threading
import asyncio
import csv
import gc
import os
import platform
import random
import resource
import statistics as stats
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate
from types import SimpleNamespace

from transfer_queue.metadata import BatchMeta
from transfer_queue.storage.managers.simple_storage_manager import (
    AsyncSimpleStorageManager,
)

from variants import np, original, torch, variant

K = 1024
M = K * K
# B, F, SUs, mean bytes, unit bytes, routing
CASES = {
    "d128k": (1024, 1, 16, 131072, 0, "rand"),
    "d64k": (2048, 1, 16, 65536, 0, "rand"),
    "d1m": (128, 1, 16, 1048576, 0, "rand"),
    "r1m": (128, 1, 16, 1048576, 4, "rand"),
    "r512k": (256, 1, 16, 524288, 4, "rand"),
    "r128k": (1024, 1, 16, 131072, 4, "rand"),
    "r64k": (2048, 1, 16, 65536, 4, "rand"),
    "r32k": (4096, 1, 16, 32768, 4, "rand"),
    "r1g": (4096, 1, 16, 262144, 4, "rand"),
    "d1g": (4096, 1, 16, 262144, 0, "rand"),
    "r1su": (512, 1, 1, 262144, 4, "rand"),
    "r2su": (512, 1, 2, 262144, 4, "rand"),
    "r4su": (512, 1, 4, 262144, 4, "rand"),
    "r8su": (512, 1, 8, 262144, 4, "rand"),
    "inline": (512, 4, 16, 256, 0, "rand"),
    "small": (64, 4, 16, 4096, 0, "rand"),
    "d1k": (8192, 4, 16, 1024, 0, "rand"),
    "d4k": (65536, 1, 16, 4096, 0, "rand"),
    "d16k": (8192, 1, 16, 16384, 0, "rand"),
    "d32k": (1024, 4, 16, 32768, 0, "rand"),
    "d256k": (512, 1, 16, 262144, 0, "rand"),
    "dcross": (4096, 2, 2, 16396, 0, "rand"),
    "stride": (8192, 4, 16, 1024, 0, "seq"),
    "rinline": (512, 4, 16, 256, 4, "rand"),
    "rtoken": (8192, 4, 16, 1024, 4, "rand"),
    "r4k": (65536, 1, 16, 4096, 4, "rand"),
    "r16k": (8192, 1, 16, 16384, 4, "rand"),
    "rwide": (1024, 1, 16, 98304, 1536, "rand"),
    "rcross": (4096, 2, 2, 16396, 4, "rand"),
    "r256k": (512, 1, 16, 262144, 4, "rand"),
    "big": (262144, 1, 16, 4096, 0, "rand"),
    "big16": (65536, 1, 16, 16384, 0, "rand"),
    "rseq": (8192, 4, 16, 1024, 4, "seq"),
}


def make(case, seed):
    n, nf, sus, b, unit, order = CASES[case]
    r = random.Random(seed)
    ids = list(range(n))
    if order == "rand":
        r.shuffle(ids)
    names = [f"f{j}" for j in range(nf)]
    lens = (
        [b // unit + r.randint(-b // unit // 2, b // unit // 2) for i in ids]
        if unit
        else [b // 4] * n
    )
    tail = (unit // 4,) if unit > 4 else ()
    shapes = [(length, *tail) for length in lens]
    spec = (
        dict(dtype=torch.int32, is_nested=True, per_sample_shapes=shapes)
        if unit
        else dict(dtype=torch.int32, shape=shapes[0])
    )
    meta = BatchMeta(
        global_indexes=ids,
        partition_ids=["t"] * n,
        field_schema={name: dict(spec) for name in names},
    )
    mgr = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
    mgr.storage_unit_infos = {f"su{i}": None for i in range(sus)}
    mgr.storage_manager_id = "cpu-replay"
    mgr.payload_transfer = SimpleNamespace(
        supports_direct_get=True, shutdown=lambda: None
    )
    replies = {}
    for su, g in mgr._group_by_hash(ids).items():
        pos = g.batch_positions
        local_shapes = [shapes[i] for i in pos]
        counts = [lens[i] * (unit or 4) // 4 for i in pos]
        nb = sum(counts) * 4
        data = np.empty((nf, nb // 4), dtype=np.int32)
        for j in range(nf):
            data[j] = np.repeat(np.array(pos, dtype=np.int32) + n * j, counts)
        raw = memoryview(data).cast("B")
        inline = len(raw) <= 160 * K
        if inline:
            raw = memoryview(bytes(raw))
        hdr = {
            "frames": [],
            "strided": [],
            "tensor_lists": [(name, "int32", local_shapes, nb) for name in names],
        }
        replies[su] = (hdr, raw, inline)
    return meta, mgr, replies, lens


async def replay(case, args, pool, w, fp):
    n, nf, sus, b, unit, order = CASES[case]
    meta, mgr, replies, lens = make(case, 12345)
    loop = asyncio.get_running_loop()
    counts = [0, 0]

    async def receive(
        global_indexes, fields, target_storage_unit, destinations, **kwargs
    ):
        hdr, raw, inline = replies[target_storage_unit]

        def create():
            a = assembler(hdr, expected_total_bytes=len(raw), destinations=destinations)
            if check:
                for _, nb, t in a._spans:
                    counts[int(not isinstance(t, torch.Tensor))] += 1
            return a

        def inline_copy():
            a = create()
            a.consume_slice(raw, 0, len(raw))
            return a.finish_get({}, len(raw))

        if inline:
            return await loop.run_in_executor(pool, inline_copy)
        a = await loop.run_in_executor(pool, create)
        for off in range(0, len(raw), args.win):
            chunk = raw[off : off + args.win]
            await loop.run_in_executor(pool, a.consume_slice, chunk, off, len(chunk))
        return await loop.run_in_executor(pool, a.finish_get, {}, len(raw))

    mgr._get_from_single_storage_unit = receive
    kinds = (args.kinds or "base,rust,b512").split(",")
    if not unit and args.numpy:
        kinds.append("np")
    variants = {k: variant(k) for k in kinds}
    times = {k: [] for k in kinds}
    check = True
    offsets = np.array([0, *accumulate(lens)], dtype=np.int64)
    for k, assembler in variants.items():
        counts[:] = [0, 0]
        result = await mgr.get_data(meta)
        assert counts[0] + counts[1] == nf * sus
        for j, name in enumerate(meta.field_names):
            t = result[name]
            assert np.array_equal(t.offsets().numpy(), offsets)
            assert (
                t.values().dtype == torch.int32
                and t.values().numel() == sum(lens) * (unit or 4) // 4
            )
            # Verify every output int without materializing a second 1 GiB tensor.
            data = t.values().reshape(-1).numpy()
            for m in range(0, n, 1024):
                last = min(n, m + 1024)
                first = offsets[m] * ((unit or 4) // 4)
                stop = offsets[last] * ((unit or 4) // 4)
                ref = np.repeat(
                    np.arange(m, last, dtype=np.int32) + n * j,
                    np.array(lens[m:last]) * ((unit or 4) // 4),
                )
                assert np.array_equal(data[first:stop], ref), (k, name, m)
        del t, result, data, ref
    check = False
    gc.collect()
    rng = random.Random(args.seed)
    for r in range(-args.warm, args.rounds):
        picks = kinds.copy()
        rng.shuffle(picks)
        for k in picks:
            assembler = variants[k]
            before = resource.getrusage(resource.RUSAGE_SELF)
            gc0 = [g["collections"] for g in gc.get_stats()]
            start = time.perf_counter_ns()
            result = await mgr.get_data(meta)
            dt = (time.perf_counter_ns() - start) / 1e6
            gc1 = [g["collections"] for g in gc.get_stats()]
            after = resource.getrusage(resource.RUSAGE_SELF)
            del result
            if r >= 0:
                times[k].append(dt)
                w.writerow(
                    (
                        case,
                        n,
                        nf,
                        sus,
                        sum(len(b[1]) for b in replies.values()),
                        sum(b[2] for b in replies.values()),
                        *counts,
                        r,
                        k,
                        dt,
                        after.ru_minflt - before.ru_minflt,
                        *[a - b for a, b in zip(gc1, gc0)],
                    )
                )
    fp.flush()
    print(
        case,
        counts,
        " ".join(f"{k}={stats.median(t):.3f}" for k, t in times.items()),
        flush=True,
    )
    del mgr._get_from_single_storage_unit
    gc.collect()


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", default="rinline,rtoken,r16k,rcross,r256k,d1k,d256k")
    p.add_argument("--kinds", default="")
    p.add_argument("--numpy", action="store_true")
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--warm", type=int, default=2)
    p.add_argument("--seed", type=int, default=127)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--intra", type=int, default=2)
    p.add_argument("--win", type=int, default=32 * M)
    p.add_argument("--out", default="main.csv")
    args = p.parse_args()
    torch.set_num_threads(args.intra)
    allowed = sorted(os.sched_getaffinity(0))
    if os.environ.get("FIX_CORE"):
        assert len(allowed) >= args.workers*args.intra
    if "MAIN_CPU" in os.environ:
        assert os.environ.get("FIX_CORE")
        core=int(os.environ["MAIN_CPU"])
        assert core in allowed and core not in allowed[:args.workers*args.intra]
        os.sched_setaffinity(0,{core})
    slices = iter([allowed[i*args.intra:(i+1)*args.intra] for i in range(args.workers)])
    def setup():
        if os.environ.get("FIX_CORE"):
            cpus = next(slices)
            os.sched_setaffinity(0,cpus)
        torch.set_num_threads(args.intra)
        if os.environ.get("FIX_CORE"):
            assert set(os.sched_getaffinity(0)) == set(cpus)
            print('worker', threading.get_native_id(),cpus,torch.get_num_threads(),flush=True)
        assert torch.get_num_threads() == args.intra
    print(
        platform.python_version(),
        torch.__version__,
        np.__version__,
        sorted(os.sched_getaffinity(0)),
        original.__file__,
        gc.isenabled(),
        args,
        flush=True,
    )
    with (
        open(args.out, "w") as fp,
        ThreadPoolExecutor(
            max_workers=args.workers,
            initializer=setup,
        ) as pool,
    ):
        w = csv.writer(fp)
        w.writerow(
            "case rows fields su bytes inline_sus regular_spans scatter_spans round kind ms minflt gc0 gc1 gc2".split()
        )
        for c in args.cases.split(","):
            await replay(c, args, pool, w, fp)


if __name__ == "__main__":
    asyncio.run(main())
