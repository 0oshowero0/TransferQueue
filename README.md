# TransferQueue benchmark figures and measurements

Pull requests link to files in this branch by commit ID. Keep `pr-assets` when deleting merged feature branches. Append new results so earlier measurements stay available.

| Experiment | Data |
| --- | --- |
| [Overlapping clears and index reuse](kv-clear-retention) | [Partition clears](kv-clear-retention/trials.csv) · [Summary](kv-clear-retention/summary.csv) · [Concurrent and repeated clears](kv-clear-retention/overlaps.csv) |
| [KV GET field selection](kv-select-fields) | [Individual GETs](kv-select-fields/rounds.csv) · [Summary](kv-select-fields/summary.csv) |
| [KV clear](kv-mark-clearing) | [Latency](kv-mark-clearing/latency.csv) · [Client allocations and messages](kv-mark-clearing/allocations.csv) · [Summary](kv-mark-clearing/summary.csv) |
| [Rust Controller indexes](rust-controller-indexes) | [Registration and RSS](rust-controller-indexes/registration.csv) · [Summary](rust-controller-indexes/summary.csv) |
| [RDMA write selection](rdma-write-selection) | [Timed calls](rdma-write-selection/calls.csv) · [Summary](rdma-write-selection/summary.csv) |
| [RDMA window copies](rdma-window-copy) | [Timed calls](rdma-window-copy/calls.csv) · [Summary](rdma-window-copy/summary.csv) |
| [SimpleStorage UPDATE replies](simple-storage-update-replies) | [Writer replay](simple-storage-update-replies/writer.csv) · [Sender encoding](simple-storage-update-replies/sender.csv) |
| [SimpleStorage callback encoding](simple-storage-callbacks/boundary) | [Local replay](simple-storage-callbacks/boundary/samples.csv) · [Summary](simple-storage-callbacks/boundary/summary.csv) |
| [SimpleStorage callbacks](simple-storage-callbacks) | [Two-host UPDATE](simple-storage-callbacks/update.csv) · [Local calls](simple-storage-callbacks/local-calls.csv) · [Local summary](simple-storage-callbacks/local.csv) |
| [ZMQ jagged writes](zmq-jagged-write) | [PUT and UPDATE](zmq-jagged-write/writes.csv) · [Thread sweep](zmq-jagged-write/threads.csv) |
| [Eight-SU field size sweep](su-torch-threads/field-size) | [Actor calls](su-torch-threads/field-size/calls.csv) · [Paired runs](su-torch-threads/field-size/pairs.csv) · [Summary](su-torch-threads/field-size/summary.csv) |
| [Storage worker thread limits](su-torch-threads) | [Two-host measurements](su-torch-threads/calls.csv) |
| [Jagged writes](jagged-writes-291) | [Calls](jagged-writes-291/calls.csv) · [Summary](jagged-writes-291/summary.csv) |
| [Batch metadata decoding](batch-meta-typed) | [GET](batch-meta-typed/get.csv) · [Metadata](batch-meta-typed/metadata.csv) |
| [RDMA signaling](rdma-typed-signaling) | [Latencies](rdma-typed-signaling/latencies.csv) |
| [Registered buffer pools](rdma-private-pool) | [Pool lifecycle](rdma-private-pool/pool-lifecycle.csv) · [Throughput](rdma-private-pool/matrix.csv) |
| [Direct GET](pr281) | [Throughput](pr281/direct_get_throughput.csv) · [Layouts](pr281/direct_get_layouts.csv) |

Each experiment has its own baseline and timing boundaries. The corresponding pull request describes the workload and setup. The UPDATE reply replay uses synthetic metadata and local codecs. The two-host worker study changes PyTorch thread limits in running storage workers. `su_torch_threads` counts intra-op threads per storage unit. The slowest storage unit's merge time is available for 16-unit UPDATE runs.
