"""Both sides irregular for Numba/NumPy. UCX and MPI use a contiguous side."""

import os
import numpy as np
from kernels import numba_loop, records_copy

mpi = bool(os.getenv("TEST_MPI"))
if mpi:
    from mpi_probe import mpi_stream
else:
    from ucx_probe import UCXPlan
rng = np.random.default_rng(7136)


def coords(widths):
    ix = rng.permutation(len(widths))
    pos = np.empty_like(widths)
    sizes = widths[ix] + rng.integers(1, 13, len(widths))
    pos[ix] = sizes.cumsum() - sizes
    return pos, int(sizes.sum() + 17)


checks = 0
for i in range(160):
    n = rng.integers(2, 65)
    w = rng.integers(0, 1025, n)
    w[0] = 0
    w[1] = 7
    x, nb = coords(w)
    y, ny = coords(w)
    a = rng.integers(0, 256, nb, dtype=np.uint8)
    a.flags.writeable = bool(i % 2)
    goal = np.full(ny, 212, dtype=np.uint8)
    packed = np.concatenate([a[j : j + size] for j, size in zip(x, w)])
    for s, d, size in zip(x, y, w):
        goal[d : d + size] = a[s : s + size]
    if not mpi:
        for fn in (numba_loop, records_copy):
            result = np.full_like(goal, 212)
            fn(a, result, x, y, w)
            assert np.array_equal(result, goal)
            checks += 1
    target = np.full_like(goal, 212)
    gathered = np.zeros_like(packed)
    if mpi:
        mpi_stream(gathered, a, x, w, False)
        gathered.flags.writeable = False
        mpi_stream(gathered, target, y, w, True)
    else:
        put = UCXPlan(a, x, w, False)
        get = UCXPlan(target, y, w, True)
        for off in range(0, len(packed), 701):
            put.copy(gathered[off : off + 701], off)
        gathered.flags.writeable = False
        for off in range(0, len(packed), 793):
            get.copy(gathered[off : off + 793], off)
    assert np.array_equal(gathered, packed) and np.array_equal(target, goal)
    checks += 2
print("checks", checks)
if not mpi:
    for offset in [2**31, 2**31 + 7]:
        try:
            dt = np.dtype(
                dict(names=["a", "b"], formats=["V1", "V2"], offsets=[0, offset])
            )
        except (ValueError, OverflowError) as e:
            print("numpy", np.__version__, "offset", offset, type(e).__name__, str(e))
