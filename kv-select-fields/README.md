# KV GET field selection

The experiment compares [`main` at `07ff8e7`](https://github.com/Ascend/TransferQueue/commit/07ff8e75820aaaa111dc5edaf68ec5d67f724c4e) with [`perf/kv-select-fields` at `456ad66`](https://github.com/0oshowero0/TransferQueue/commit/456ad6680d8231da33adbf51ddd217d3dd0b71f2). Both use `async_kv_batch_get` with the same keys and stored tensors. The change moves field selection into the Python and Rust controllers.

![Median GET latency reduction when selecting one tensor field from 20](results.png)

[Summary](summary.csv) · [Individual calls](rounds.csv)

## Workload

Each test process writes one batch per layout and size. Each batch contains an FP32 scalar field named `reward` and 19 INT32 tensor fields, `f0` through `f18`. Uniform rows have shape `(32, 2)`. Jagged rows alternate between `(31, 2)` and `(33, 2)`. The layouts have equal payload sizes. A single tensor field across 4,096 rows is 1 MiB. Reading the scalar alone returns 16 KiB.

| Selection | Code in rounds.csv | Data returned |
| --- | --- | --- |
| `select_fields="f0"` | tensor | One uniform or jagged tensor field |
| `select_fields="reward"` | one | One scalar field |
| `select_fields=None` | all | All 20 fields |

## Measurement

One client, one controller, and four SimpleStorage units ran in separate processes on a single Intel Xeon Platinum 8582C host over ZMQ loopback. The test used four distinct physical cores per process on NUMA node 1, without sharing sibling threads across processes. It ran the controller and storage classes directly, outside the Ray scheduler, with Python 3.11.2, PyTorch 2.9.1, TensorDict 0.10.0, pyzmq 27.1.0, and msgspec 0.19.0. Each Rust controller was built in release mode from the corresponding revision.

Both revisions ran twice per configuration in fresh processes with reversed order. Tags `py1` through `py4` correspond to main, PR, PR, main. Tags `rs1` through `rs4` correspond to PR, main, main, PR. The prefix `t` identifies the single-tensor runs. A separate all-fields control for uniform Rust workloads uses `crs1` through `crs4` in main, PR, PR, main order.

| Series | Rows | Selection | Warm-up calls per process | Timed calls per revision |
| --- | ---: | --- | ---: | ---: |
| Primary | 64 | Each selection | 10 | 122 |
| Primary | 4,096 | One field | 5 | 62 |
| Primary | 4,096 | All fields | 4 | 22 |
| Control | 64 | All fields | 10 | 162 |
| Control | 4,096 | All fields | 6 | 62 |

Results include 4,096 primary calls and 448 control calls. All timed samples are retained, including GC pauses. The harness checks field names, values and jagged offsets during the first warm-up call and after the final timed call for each configuration.

- `get_ms` measures time from the public API call until the TensorDict is ready. Validation and freeing the result are outside the timer.
- `meta_ms` ends when `StorageManager.get_data` starts. It includes the metadata RPC, decoding and client processing. `data_ms` is the remaining time. Each metric is summarized independently using the median across both processes.
- `wire_bytes` counts all frames of one separate `KV_RETRIEVE_META` reply per configuration and process. It excludes the payload from the storage units. The value repeats for all calls in that group. Compare sizes within a series because the primary and control runs allocate different global indexes.
- `gen2` counts full collections observed on the client during a GET. The summary gives the sum by configuration.
- `projection` identifies the PR. A negative latency delta in the CSV means a faster GET. The figure shows the reduction as a positive percentage.
