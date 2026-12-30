# SimpleStorage writes and RDMA window copies

[TransferQueue #299](https://github.com/Ascend/TransferQueue/pull/299) · [main at 04f7220](https://github.com/Ascend/TransferQueue/commit/04f7220f7c39bfea9848aa5491940e49db4eb467) · [PR at 3d792ad](https://github.com/0oshowero0/TransferQueue/commit/3d792ad780e37d0dbc37a4b0c25fc2b69b4e70bc)

[Ordered and shuffled writes](writes.png) · [GET by round](get.png) · [4,992 timed calls](calls.csv) · [237 comparisons](summary.csv)

[Why the 7.5 GiB shuffled PUT reached 15×](dense-put/README.md) · [64 additional PUT calls](dense-put/put.csv)

## What the measurements cover

Each of two hosts ran eight storage units (SUs), four per NUMA node, with four physical cores and four PyTorch threads per SU. The writer ran on host A and the reader on host B. Both accessed eight local and eight remote SUs. The experiment separated the physical cores of the SUs, controller, client copy workers and other client threads and avoided SMT siblings. The controller used Rust. The CPU workloads ran under Python 3.12.3, PyTorch 2.15.0 and Ray 2.60.1.

For the RDMA transports the harness checked MooncakeTE RDMA or NIXL/UCX, registered-pool placement and connection reuse. The SU window and client slots were 32 MiB and each client pool was 512 MiB. Small shards used inline signaling. The harness loaded the compared implementations into the same actors within each run, rotated the order and kept the connections and inputs fixed. An intermediate implementation also participated in the rotation. These files compare only the two commits linked above. Processes share allocator and GC history within a run.

The actor timed each synchronous KV call through return. Setup, verification and GET result release were outside the timer. UPDATE appends each value to an eight-element FP32 prefix using torch.cat. Before each timed UPDATE the harness cleared the fields and put the prefix back. Each version had a path probe and two warm-ups. The harness verified the full result by row after the last call of each case and version. All timed calls are included.

## Reading the files

Group by suite, backend, case and operation. Take the median of actor_ms separately for main and PR. The latency change is 100 × (PR median / main median − 1). Negative values mean lower latency. Speedup is main median / PR median. The PR overview uses the median of these changes over cases in the fields suite, with equal weight per case. Repeats are reported separately.

| Suite | Rounds per version | Comparison |
| --- | ---: | --- |
| fields | 6 RDMA, 12 ZMQ | Main matrix. 19 cases per RDMA backend and 10 for ZMQ, each with PUT, UPDATE and GET |
| var | 12 | Reverse-order writes with eight jagged cases and one mixed case |
| re | 18 | Selected repeats in fresh processes |
| block | 18 | Dense 7.5 GiB GET, three calls per version before switching |
| jag | 18 | Jagged write repeats |
| phase | 12 | Additional timing around selection and send-plan construction |
| focus | 60 | ZMQ jagged UPDATE with SU GC counters enabled |

The calls file records generation-2 collections during a call in the actor and summed across SUs where available. A blank SU count means it was not measured. The summary counts actor calls with at least one such collection. The GET chart shows every round for re / medium. GC markers show overlap in time and cannot establish causality.

The harness assigned key indices before shuffling to preserve routing. Ordered cases use a positive stride per SU. The writes chart compares fields / cross with fields / seqCross at the same 4,096 rows and 262,156 bytes per row. Each batch is 1 GiB plus 48 KiB. The extra 12 bytes per row exercise windows that cut through a row. In both files nbytes counts the requested batch before framing and excludes the UPDATE prefix. Divide by rows and fields for mean bytes per cell. All fields use FP32. Jagged row widths vary around the mean while total bytes stay fixed. The mixed case includes two dense and two jagged columns.
