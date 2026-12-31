# Rust Controller key registration

The comparison uses [main at `239d96e`](https://github.com/Ascend/TransferQueue/commit/239d96e1a1b710c2b1be43d88ea06ad7732e8edb) and [the change at `76a9cca`](https://github.com/0oshowero0/TransferQueue/commit/76a9cca83c9397b861a8dd8f3ebb9ccbaa720a71). Both versions used release builds of the Rust Controller, the same client, local ZMQ and separate CPU sets for the Controller and the client.

![Relative reductions in Controller RSS growth and registration time](results.png)

## Workload

One fresh Controller process per run, configured for 16 storage units and one preallocated row per partition. The client registers 229,376 distinct fixed-width ASCII keys in one partition with 28 consecutive `KV_RETRIEVE_META(create=True)` calls of 8,192 keys. The inputs use 16 or 139 bytes per key. This is a metadata benchmark with no storage payload.

For each key length the run order was main, PR, PR, main, main, PR. [Run data](registration.csv) contains all 12 runs. The [summary](summary.csv) reports medians over three processes per version and key length.

## Measurements

- Controller RSS growth is the difference in Linux `VmRSS` between a warmed-up empty Controller and the same process immediately after registration. Each trial starts with a lookup in a missing partition to warm up the connection. This measures the change in resident memory of the whole Controller process, including allocator effects.
- Registration time is the sum of the 28 client round trips. The test builds each batch of keys before starting its timer and checks the returned indexes afterwards. It includes encoding, local transport, Controller processing and client decoding.
- After the primary measurements, the last batch is submitted five more times. The reported existing-key time is the median of those five calls per process, then the median across processes. Each call must return the original indexes. A reverse lookup also checks the keys.
- Relative reductions use 100 × (main − PR) / main. The measurements combine all changes in this PR. They do not isolate allocation, string sharing or per-key insertion costs.
