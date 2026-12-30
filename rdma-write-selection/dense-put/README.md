# Why shuffled dense PUT reached 15× on one 7.5 GiB batch

[TransferQueue #299](https://github.com/Ascend/TransferQueue/pull/299) · [main at 04f7220](https://github.com/Ascend/TransferQueue/commit/04f7220f7c39bfea9848aa5491940e49db4eb467) · [PR at 3d792ad](https://github.com/0oshowero0/TransferQueue/commit/3d792ad780e37d0dbc37a4b0c25fc2b69b4e70bc) · [Original matrix](../README.md)

The original six-call medians were 3,726 → 248 ms on MooncakeTE and 3,700 → 240 ms on NIXL/UCX. The following measurements come from **separate instrumented runs**. They measure the impact of preparing temporary tensors in the writer.

## End-to-end PUT

The writer used dense CPU FP32 fields and reserved the keys before shuffling. All 16 SUs received the same number of rows. Every SU had irregular positions in the shuffled cases and a regular stride in the ordered control. Eight SUs were local to the writer and eight were remote. The full batch size counts user data across all SUs.

The [64 timed calls](put.csv) use the [same two-host setup](../README.md), with the writer on NUMA node 1. Four physical cores were available for selection and eight copy workers had separate pairs of cores. The writer host had transparent huge pages set to `never`. Implementations rotated on the same actors and connections within each case. Each variant ran one probe, two warm-ups and four timed calls. The timer covers `kv_batch_put` through return. Setup and final full readback checks were outside the timer. All checks passed and all timed calls are included. Speedups divide the median for main by the median for the PR, before rounding.

![PUT latency by order and field size](scope.png)

| Case in put.csv | Backend | Rows × fields | FP32 bytes per cell | main ms | PR ms | Speedup |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| seqMedium (ordered) | MooncakeTE | 4,096 × 15 | 131,072 | 264.31 | 263.17 | 1.00× |
| r32767 | MooncakeTE | 4,096 × 15 | 131,068 | 724.27 | 247.80 | 2.92× |
| medium | MooncakeTE | 4,096 × 15 | 131,072 | 3,763.48 | 246.69 | 15.26× |
| r32769 | MooncakeTE | 4,096 × 15 | 131,076 | 2,061.23 | 256.14 | 8.05× |
| medium | NIXL/UCX | 4,096 × 15 | 131,072 | 3,725.96 | 241.35 | 15.44× |
| halfShard | MooncakeTE | 2,048 × 30 | 131,072 | 2,442.91 | 256.02 | 9.54× |
| sameBytes | MooncakeTE | 4,096 × 30 | 65,536 | 1,047.26 | 359.75 | 2.91× |

The last two cases keep the total at 7.5 GiB while reducing each temporary tensor from 32 MiB to 16 MiB. In the final case the four PR calls took 461, 608, 253 and 258 ms. One writer and 16 SU full collections overlapped these calls in aggregate. There were no full collections in the 128 KiB, 4,096 × 15 shuffled case on either transport.

## What delaying release and reusing memory show

![PUT latency and time to the first window pack](controls.png)

The two middle variants are diagnostic controls on main. Both still gather the FP32 rows separately before packing.

| MooncakeTE · medium | PUT ms | Manager preparation ms | First pack ms | Minor faults in preparation | RSS change in preparation |
| --- | ---: | ---: | ---: | ---: | ---: |
| main | 3,763.48 | 3,030.37 | 3,043.70 | 1,966,320 | +7,680.75 MiB |
| defer_release | 3,288.81 | 3,033.06 | 3,046.99 | 1,966,321 | +7,680.75 MiB |
| reuse | 1,406.73 | 1,150.58 | 1,163.95 | 0 | 0 MiB |
| PR | 246.69 | 1.13 | 8.01 | 0 | 0 MiB |

- `defer_release` holds all temporary tensors until PUT returns. Dropping those extra references afterward took 456 ms and released about 7.5 GiB of resident memory.
- `reuse` allocates and writes to one temporary 7.5 GiB buffer before timing. Each gather uses a slice of that buffer as its output. This changes allocation layout and first-touch cost together. Even with resident pages the independent gather took 1.15 s.
- The PR uses row indices and byte views during preparation. It gathers rows while filling registered windows, so its PUT time still includes selection. Framing took the original plan just over a window boundary per SU. Main used 256 windows and the PR used 240. After subtracting preparation per call, median time was 256 ms with reuse and 246 ms on the PR.

In put.csv, `position` is the zero-based execution order within `rep`. `ms` measures the full call. `first_copy_ms` measures time to the first entry into `PayloadPlan.write_slice`. `select_ms` spans all manager selections or shard preparations. `sel_flt` and `sel_leadflt` are minor faults in that interval for the process and the calling thread. `sel_rss` and `drop_rss` are in MiB. `drop_ms` measures release of retained references after the timer. `gc2` and `su_gc2` count full collections on the writer and across all SUs.

## Isolated CPU controls

These two experiments ran on the writer host without a controller, network transfers or storage units. They use the same per-SU row selection pattern. In both CSVs, width counts FP32 elements in one field of one row.

**Thread scaling.** The [CPU selection replay](threads.csv) used three fields, 4,096 rows and the same four physical cores. Each run wrote to slices of one fresh allocation, keeping the page count near 393,216. The table shows three-run medians.

| Elements | 1 thread ms | 4 threads ms | Calling thread share of minor faults at 4 threads |
| ---: | ---: | ---: | ---: |
| 32,767 | 812.21 | 266.83 | 25% |
| 32,768 | 655.06 | 653.59 | 100% |
| 32,769 | 663.23 | 438.45 | 47% |

For these contiguous inputs, [PyTorch 2.15 CPU index_select](https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1593-L1696) switches from parallelizing across rows to calling the copy kernel per row at 32,768 elements. At equality this input also misses the inner [parallel loop](https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/Parallel-inl.h#L23-L30). The element count depends on dtype. The PR uses byte views and multiple copy workers.

**Allocation reuse.** The [allocation replay](allocations.csv) used 15 fields and a fresh process per width. Each process ran five times with four PyTorch threads. For 32,768 elements, glibc `mallinfo2` showed 240 more mapped blocks during selection and 240 fewer after each release. Median mapped size grew by 7,680.94 MiB. Median selection and release times were 3,033 and 456 ms. The next iteration faulted the pages in again. With one fewer element, only the first iteration added 240 mapped blocks. Subsequent iterations used heap space and still incurred some minor faults.

These are observations on the test host. Allocation history, the [glibc threshold adjustment](https://codebrowser.dev/glibc/glibc/malloc/malloc.c.html#3379) and page policy can all affect reuse. The CPU replay uses separate processes per width, while the end-to-end tests share process history within a run.
