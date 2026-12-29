# Standalone CPU range-copy ABI probe

This directory checks Python bindings and data ownership in isolation. It has no TQ import and does not package or change TransferQueue.

## Reproduce

Use Linux x86_64, a Rust toolchain supporting Edition 2024, Python 3.10+ and an installed NumPy. The experiment used Rust 1.97.1, PyO3 0.27.2 with abi3-py310 and rust-numpy 0.27.1. Cargo.lock pins the build dependencies. The build script only creates a local extension symlink.

```bash
bash build.sh
python3 verify.py
```

The same locally built copy_probe.abi3.so passed verify.py on CPython 3.10.20 with NumPy 1.26.4 and CPython 3.11.2 with NumPy 1.26.0 and 2.4.6. The probe does not verify wheel metadata, manylinux audit, non-x86 architectures or whole-project integration.

## API and constraints

```python
import numpy as np
from copy_probe import copy_ranges

src = np.frombuffer(b"abcde", dtype=np.uint8)
dst = np.full(8, ord("."), dtype=np.uint8)
s = np.array([0, 2], dtype=np.int64)
d = np.array([5, 0], dtype=np.int64)
n = np.array([2, 3], dtype=np.int64)
copy_ranges(src, dst, s, d, n)
assert dst.tobytes() == b"cde..ab."
```

- Use contiguous one-dimensional NumPy byte arrays. The source may be read-only. Wrap existing buffers with np.frombuffer where appropriate. The destination must be writable.
- Offsets and lengths are equally sized contiguous, naturally aligned native-endian NumPy int64 arrays. Each element is a byte count. Empty spans are skipped. Validation and the native descriptor snapshot precede the first write.
- Supply two distinct buffers with non-overlapping storage. Keep every input stable during the call. Each destination range requires exclusive ownership for the entire copy. Never resize, release a lease, reuse an allocation, or access a destination range on another thread while it is being written. Other calls can write different rows of the same column. The caller enforces disjoint writes across requests. The kernel does not inspect concurrent calls or sort destination ranges.
- The call is synchronous. The binding holds Python memoryview exports while the GIL is released for copies. The original pointer comes from the typed NumPy array. There is no raw-address API, worker pool, transfer protocol or persistent memory state.
- This adapter uses NumPy's Rust bindings because PyO3 PyBuffer requires a 3.11+ baseline when using the stable ABI. NumPy is already a Python dependency of TQ. The Rust numpy crate and its transitive build dependencies would be additional Cargo dependencies.

For production integration, keep the kernel optional and independent of the chosen controller. A missing native extension should select existing Python code. Do not retry a failed copy with a fallback. Include separate tests for installed wheels and a source install without Rust.
