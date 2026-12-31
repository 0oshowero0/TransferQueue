# Safe index reuse during overlapping clears

This compares [upstream main at `620bd71`](https://github.com/Ascend/TransferQueue/commit/620bd7149f678b4a9779861ea1d0e6924234c445) with [`1316053`](https://github.com/0oshowero0/TransferQueue/commit/1316053120711cf771354ae37aedbf42bb1cdaa0). The workload uses synthetic keys and byte strings.

![Partition clear time and peak RSS](results.png)

[Median results](summary.csv) · [All 32 partition clears](trials.csv) · [Overlapping and repeated deletes](overlaps.csv)

## Reproducing the race

One storage unit makes index reuse deterministic. Two independent clients use the same live Controller. In each case, the first client pauses between marking row A and asking storage to delete it. The second client clears A by key. We then insert B in another partition before allowing the delayed delete to proceed. Both rows have a field named `x` with different contents. After the first client resumes, the test checks the Controller, the storage unit and a real GET. A final PUT of C checks whether the allocator can reuse A's index.

| Delayed operation | main, B readable | PR, B readable | main indexes A / B / C | PR indexes A / B / C |
| --- | --- | --- | --- | --- |
| Key, field, sample or partition | 0 of 8 | 8 of 8 | 0 / 0 / 1 | 0 / 1 / 0 |

The eight cases are four schedules times two Controller implementations. On main, the Controller still listed B in every case. Only the storage payload disappeared.

A [regression test](https://github.com/0oshowero0/TransferQueue/blob/1316053120711cf771354ae37aedbf42bb1cdaa0/tests/test_client.py#L896-L943) also covers an overlapping clear of unlinked public keys.

### Reading the request counts

[overlaps.csv](overlaps.csv) contains one record per scenario, implementation and version. Counts come from `StorageUnitData.clear` on the receiving units. A trial with no calls has zero receiving units. The number of calls differs from the number of affected rows.

- `late_*` records the cross-partition schedules above. Columns `b_listed`, `b_stored` and `b_get_verified` indicate a successful metadata lookup, a matching payload on the unit and a matching GET.
- `inflight_*` covers two clears marked before the first one finishes, with 32 rows on 16 units. Field clears target one field on the first 16 rows while the other 16 rows keep that field. `overlap_after_su_before_finish` holds the first client after storage cleanup and before its completion RPC.
- `sequential_*_again` and `*_second*` count only the repeat call. `duplicate_key_in_one_call` tests two copies of one key in a single request.
- `completed_counts` lists the number of active rows removed by each `FINISH_CLEAR` in completion order. A replay of a consumed ID removes zero rows. Only the PR has these IDs, accounting for five more replay cases per Controller.

## Partition cleanup benchmark

The client calls `async_clear_partition` once per fresh process group. Each version starts its own Controller, 16 SimpleStorage units, four writers and a separate cleanup client. The experiment uses loopback ZMQ with real requests and storage deletion. The Ray scheduler and cross-host transport are outside the measurement.

- One dual-socket Intel Xeon Platinum 8582C host. Python 3.11.2, PyTorch 2.9.1, NumPy 1.26.0 and a Rust release build for each revision.
- Each pair runs both versions at the same time on separate NUMA nodes, swapping placement so each version uses each node twice per configuration. Each side has 16 physical cores for the storage units, three for the Controller, four for writers, three for the cleanup client and one for the sampler. No two roles share a physical core. Each process group allocates memory on its own NUMA node. The minimum observed local share of anonymous pages across the included processes before cleanup was 99.93%.
- Four writers populate one partition via `async_kv_batch_put` in batches of 8,192 with 139-byte keys and one 8-byte blob per row. They exit before the cleanup client starts. `TQ_PRE_ALLOC_SAMPLE_NUM=1`.
- Before timing, the trial checks row counts on all 16 units and reads the first, middle and last key. After timing, it checks one clear call per unit, zero remaining rows, removal of the partition and absence of the sampled keys.

### NUMA checks

Before timing, we checked for at least 98% local anonymous pages in every Controller, cleanup client and storage unit on both sides of a pair. Only a failed locality check triggers a repeat with the same placement. The [trial data](trials.csv) identifies each run used in the summary with `in_summary=True`. No runs were excluded based on timing.

All runs met the locality criterion and are included in the summary.

### Reading the timing and memory data

For each Controller and size, [summary.csv](summary.csv) compares four runs of each version. Each delta is the PR median minus the main median. Time change is the ratio of the two medians minus one. Positive values mean more time or memory. [trials.csv](trials.csv) retains the individual measurements.

| Controller | Rows | main range (s) | PR range (s) | Paired time changes |
| --- | ---: | ---: | ---: | ---: |
| Python | 1,048,576 | 2.055–2.339 | 2.092–2.174 | +1.7%, +4.7%, -10.4%, +1.2% |
| Rust | 1,048,576 | 0.761–0.841 | 0.758–2.153 | -9.2%, -0.6%, +156.0%, +13.5% |
| Python | 8,388,608 | 17.830–18.421 | 17.802–18.608 | -3.4%, +4.0%, +3.8%, -1.8% |
| Rust | 8,388,608 | 7.047–7.660 | 7.253–11.011 | -4.5%, +56.2%, +3.8%, -2.1% |

`api_s` ends when the API returns. It includes the mark RPC, storage routing and deletion, the completion RPC, and client cleanup. The mark RPC includes the Controller, transport and client decoding. The storage phase includes waiting for the slowest unit. `including_drain_s` also includes sampling the client RSS and yielding twice to the event loop. This added at most 0.16 ms across the 32 included trials. Setup, writes and post-clear checks are excluded.

RSS is the resident set size for each process, in MiB. The sampler read process status at a typical interval of 4.31 ms. The peak uses the largest RSS sample or a higher process high-water mark if it increased during the clear. The at-mark value uses the sample closest to receipt of the mark response. Peak growth is computed relative to each process's pre-clear RSS. Peaks can occur at different times and include shared pages, so do not add them together.

### How the reference counts affect memory

Each Controller uses a 16-bit counter per index slot. The pending operation stores the marked indexes as 64-bit integers on this host. For 8,388,608 indexes and one full-partition deletion, this is 16 MiB of counter data and 64 MiB of temporary index data. Capacity, containers and allocator reuse also affect RSS. The counter array already exists before the clear starts. Each additional pending clear holds its own marked indexes.

| Controller, 8,388,608 rows | RSS at mark return, main → PR (MiB) | Peak RSS, main → PR (MiB) |
| --- | ---: | ---: |
| Python | 7,169.0 → 7,266.3 (+97.3) | 8,156.1 → 8,209.9 (+53.8) |
| Rust | 3,047.6 → 3,123.7 (+76.0) | 3,231.4 → 3,283.0 (+51.7) |

The cleanup client still decodes a full `BatchMeta`, including per-row metadata, and groups the indexes by storage unit. The clear does not fetch the payloads from storage. The client retains just the list of public key names as the protected task result. A separate 131,072-row weak-reference check confirmed that the mark reply and its status array were released by API return with both Controllers.
