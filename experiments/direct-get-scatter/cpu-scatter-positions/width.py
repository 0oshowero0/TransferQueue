"""Fixed 128 MiB, varied row widths. Repeat in a new process."""

import asyncio

import replay

for k in [4, 8, 16, 32, 64, 128, 256, 512, 1024]:
    replay.CASES[f"u{k}"] = (131072 // k, 1, 16, k * 1024, 0, "rand")
asyncio.run(replay.main())
