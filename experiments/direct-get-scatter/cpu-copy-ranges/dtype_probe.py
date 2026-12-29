"""Check dtype metadata only, no allocation or use of a large byte range."""

import numpy as np

for off in [2**31 - 2, 2**31, 2**31 + 7]:
    try:
        desc = np.dtype(dict(names=["a", "b"], formats=["V1", "V2"], offsets=[0, off]))
        print(np.__version__, off, desc.itemsize)
    except (ValueError, OverflowError) as exc:
        print(np.__version__, off, type(exc).__name__, str(exc))
