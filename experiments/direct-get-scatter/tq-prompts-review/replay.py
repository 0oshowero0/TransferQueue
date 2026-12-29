"""Isolated client-only replay. Randomized shards and routes, no Ray, no live transfer."""

import csv
import gc
import importlib.util
import os
import random
import statistics as st
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from transfer_queue.storage.payload_transfer import codec, direct_get


def load(name):
    spec = importlib.util.spec_from_file_location(
        "base_" + name, Path(os.environ["TQ_BASE"]) / "transfer_queue/storage/payload_transfer" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


assert codec._scatter
models = {"main": (load("direct_get"), load("codec")), "new": (direct_get, codec)}


def shard(lens, gen):
    n = len(lens)
    routes = list(range(n))
    gen.shuffle(routes)
    chunks = []
    arr = np.arange(sum(lens), dtype=np.int64)
    ix = np.cumsum([0] + lens)
    schema = dict(dtype=torch.int64, per_sample_shapes=[(i,) for i in lens])
    for i in range(16):
        pos = tuple(routes[i::16])
        src = memoryview(np.concatenate([arr[ix[j] : ix[j + 1]] for j in pos])).cast("B")
        meta = dict(frames=[], strided=[], tensor_lists=[("prompts", "int64", [(lens[j],) for j in pos], len(src))])
        chunks.append((pos, src, meta))
    return schema, chunks, arr, ix


def copy_one(task, dc, cc, col):
    pos, src, meta = task
    obj = cc.PayloadAssembler(meta, destinations={"prompts": dc.DirectTensorDestination(col, pos)})
    obj.consume_slice(src, 0, len(src))
    path = type(obj._spans[0][2]).__name__
    ret = obj.finish_get({}, len(src))
    assert ret.direct_fields == {"prompts"}
    return path


def replay(data, version, executor):
    dc, cc = models[version]
    schema, chunks, arr, ix = data
    col = dc.OutputColumn.allocate(schema, len(ix) - 1, 1)
    tasks = [executor.submit(copy_one, x, dc, cc, col) for x in chunks]
    assert {r.result() for r in tasks} == ({"_ScatterSpan"} if version == "main" else {"_IndexedScatter"})
    return col.finish()


results = []
with ThreadPoolExecutor(8, initializer=torch.set_num_threads, initargs=(2,)) as ex:
    for name, num, rmax in [("long_cot", 512, 32768), ("moe_r3", 128, 16384)]:
        pairs = []
        for step in range(1, 5):
            gen = random.Random(2026 + step * 101)
            ids = range(round(num / 0.8))
            keep = set(gen.sample(list(ids), num))
            lengths = []
            for uid in ids:
                p = gen.randint(512, 2048)
                for k in range(8):
                    gen.randint(4096, rmax)
                    if uid in keep:
                        lengths.append(p)
            gen.shuffle(lengths)
            n = len(lengths) // 16
            for rank in range(16):
                data = shard(lengths[rank * n : (rank + 1) * n], gen)
                if step == 1 and rank == 0:
                    for _ in range(8):
                        for v in models:
                            replay(data, v, ex)
                pair = {}
                for v in ("main", "new") if (rank + step) % 2 else ("new", "main"):
                    g = gc.get_stats()[2]["collections"]
                    t = time.perf_counter_ns()
                    x = replay(data, v, ex)
                    pair[v] = (time.perf_counter_ns() - t) / 1e6
                    pair["gc_" + v] = gc.get_stats()[2]["collections"] - g
                    assert np.array_equal(x.values().numpy(), data[2]) and np.array_equal(x.offsets().numpy(), data[3])
                    del x
                pairs.append(pair)
                results.append(dict(name=name, step=step, shard=rank, rows=n, bytes=data[2].nbytes, **pair))
        print(
            name,
            len(pairs),
            [(v, round(st.median(x[v] for x in pairs), 4), sum(x["gc_" + v] for x in pairs)) for v in models],
            "median paired savings",
            st.median(x["main"] - x["new"] for x in pairs),
        )
with open("replay.csv", "x") as f:
    w = csv.DictWriter(f, fieldnames=results[0])
    w.writeheader()
    w.writerows(results)
