"""Check arbitrary byte splits, ragged holes, reverse positions, read-only sources and guard bytes."""

import os
import random
from itertools import accumulate

from transfer_queue.storage.payload_transfer.direct_get import (
    DirectTensorDestination,
    OutputColumn,
)

from variants import np, torch, variant

rng = random.Random(818)
kinds = (
    ["mpi"] if os.getenv("TEST_MPI") else ["base", "jit", "slices", "records", "ucx"]
)
mods = {k: variant(k) for k in kinds}
n = 0
for dtype in [torch.uint8, torch.int32, torch.bfloat16, torch.float64]:
    for width in [1, 3, 8, 29]:
        for positions in [
            (0, 6, 2, 5, 9),
            range(8, 0, -2),
            range(1, 8, 2),
            range(2, 7),
        ]:
            for rag in [False, True]:
                lengths = [0, 2, 0, 4, 6, 2, 1, 3, 2, 9] if rag else [1] * 10
                off = tuple(accumulate(lengths, initial=0)) if rag else None
                unit = width * dtype.itemsize
                shapes = [(lengths[i], width) if rag else (width,) for i in positions]
                size = sum(lengths[i] * unit for i in positions)
                expected = np.full(sum(lengths) * unit, 97, dtype=np.uint8)
                data = bytearray(rng.randbytes(size))
                k = 0
                for i in positions:
                    lo = unit * sum(lengths[:i])
                    length = unit * lengths[i]
                    expected[lo : lo + length] = np.frombuffer(
                        data, dtype=np.uint8, count=length, offset=k
                    )
                    k += length
                buf = bytearray(3) + data + bytearray(5)
                hdr = {
                    "frames": [],
                    "strided": [],
                    "tensor_lists": [
                        ("pre", "uint8", [(3,)], 3),
                        ("x", str(dtype).split(".")[-1], shapes, size),
                        ("post", "uint8", [(5,)], 5),
                    ],
                }
                for ro in [True, False]:
                    raw = memoryview(bytes(buf) if ro else buf)
                    for chunk in [1, 7, 127, len(buf)]:
                        for kind, asm in mods.items():
                            col = OutputColumn((sum(lengths), width), dtype, off)
                            col.buffer.fill(97)
                            a = asm(
                                hdr,
                                destinations={
                                    "x": DirectTensorDestination(col, positions)
                                },
                            )
                            assert a._direct_fields == {"x"}
                            for start in range(0, len(buf), chunk):
                                b = raw[start : start + chunk]
                                a.consume_slice(b, start, len(b))
                            assert np.array_equal(col.buffer, expected), (
                                kind,
                                positions,
                                chunk,
                                dtype,
                                ro,
                            )
                            n += 1
print("passed", n)
