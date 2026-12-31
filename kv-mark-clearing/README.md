# KV clear measurements

The comparison uses [main at `239d96e`](https://github.com/Ascend/TransferQueue/commit/239d96e1a1b710c2b1be43d88ea06ad7732e8edb) and [the change at `347a2a6`](https://github.com/0oshowero0/TransferQueue/commit/347a2a6dc76b956021865cf7c6eb1f074aaef976). Both versions used the same client API and a release build of the Rust Controller over loopback ZMQ.

![Relative reductions in control-plane latency and client Python allocation peaks](results.png)

## Workload

Each call clears an entire batch by key in one partition. All keys exist and all 15 fields are ready. Keys are 22-byte ASCII strings. Each field is FP32 with either 256 elements per row or 256–287 elements cycling with the row index. The Controller is configured for two storage units and one preallocated row.

The setup registers the keys and publishes the schema before each call. The test times the client call to `async_kv_clear` through the final Controller acknowledgement. A recording storage manager checks the size and fields of the deletion request, so no payload I/O runs in the timed interval. The figures cover the control plane only. Real storage cleanup was tested separately.

## Measurements

- [Latency](latency.csv) records three warm-up calls and nine measured calls per case and version. The reported value is the median of all nine. For example, the 8,192-key uniform run on the PR includes one 85.38 ms call. The short run supports a median comparison only.
- [Client allocations and message sizes](allocations.csv) records a separate run with three warm-ups and five measured calls per case. The Rust Controller ran in a separate process. Python `tracemalloc` started immediately before each clear and stopped on return. The peak covers traced allocations in the client process during the call. It excludes existing buffers, untracked native allocations and Controller memory.
- Request and reply bytes sum the serialized application frames over all Controller RPCs for that call. They exclude TCP and ZMQ framing, handshakes, setup and storage traffic.
- [Summary](summary.csv) contains the raw medians and reductions. Percent reductions use 100 × (main − PR) / main, before display rounding.
