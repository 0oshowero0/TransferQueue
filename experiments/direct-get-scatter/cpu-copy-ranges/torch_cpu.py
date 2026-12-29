from itertools import accumulate
import torch
import random
import time
import statistics


@torch.jit.script
def batched(
    dst: torch.Tensor,
    src: torch.Tensor,
    starts: list[int],
    ends: list[int],
    lengths: list[int],
):
    for i in range(len(starts)):
        dst.narrow(0, ends[i], lengths[i]).copy_(src.narrow(0, starts[i], lengths[i]))


torch.set_num_threads(2)
rng = random.Random(111)

for n, mean in [(4096, 256), (4096, 4096), (512, 16384)]:
    lengths = [rng.randint(mean // 2, mean * 3 // 2) for _ in range(n)]
    starts = list(accumulate(lengths, initial=0))[:-1]
    ends = list(
        accumulate([width + rng.randint(0, 32) for width in lengths], initial=0)
    )[:-1]
    src = torch.randint(0, 256, (sum(lengths),), dtype=torch.uint8)
    dst = torch.full((ends[-1] + lengths[-1] + 3,), 255, dtype=torch.uint8)

    def split():
        targets = [dst.narrow(0, d, length) for d, length in zip(ends, lengths)]
        torch.split_with_sizes_copy(src, lengths, 0, out=targets)

    def foreach():
        targets = [dst.narrow(0, d, length) for d, length in zip(ends, lengths)]
        torch._foreach_copy_(targets, src.split(lengths))

    def script():
        batched(dst, src, starts, ends, lengths)

    def memory():
        out = memoryview(dst.numpy())
        raw = memoryview(src.numpy())
        for s, d, n in zip(starts, ends, lengths):
            out[d : d + n] = raw[s : s + n]

    memory()
    correct = dst.clone()
    for k in [memory, script, split, foreach]:
        dst.fill_(255)
        k()
        assert torch.equal(dst, correct)
        times = []
        for _ in range(6):
            start = time.perf_counter()
            k()
            times.append((time.perf_counter() - start) * 1000)
        print(n, mean, k.__name__, round(statistics.median(times), 4), flush=True)
