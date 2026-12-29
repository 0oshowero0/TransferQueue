# SimpleStorage RDMA window copies

[main at 04f7220](https://github.com/Ascend/TransferQueue/commit/04f7220f7c39bfea9848aa5491940e49db4eb467) compared with [a9f7d9c](https://github.com/0oshowero0/TransferQueue/commit/a9f7d9c32b5f0a925072540a3ecbf33a576eb426). The tested Python files and the published source have identical syntax trees.

[Write latency chart](writes.png) · [GET rounds](get.png) · [All timed calls for the comparison](calls.csv) · [Medians](summary.csv)

Two hosts ran eight storage units (SUs) each. Four SUs ran on each NUMA node. Each SU had four physical CPU cores and four PyTorch threads. Clients used separate cores for their event loop, transport and copy workers. The writer ran on the first host and the reader on the second. Each accessed both local and remote SUs. The controller used Rust.

The harness interleaved implementations on the same actors, connections and registered windows and rotated the order across rounds. These files contain the baseline and the final implementation only. For each operation, the timer covers the actor's synchronous KV call through return. It excludes setup, validation and GET result release. The test checked the selected transport path before timing and verified the full output after the final round of each version. UPDATE appends rows to an existing eight-element float32 prefix.

| Suite | Measured rounds per version | Scope |
| --- | ---: | --- |
| inline | 30 | All 16 shards use TCP signaling. Includes ordered and jagged controls. |
| repeat | 18 | Fresh processes, selected inline repeats, one RDMA window per SU on the larger writes and ordered GET. |

Each case had one path probe and two warm-ups per version. All timed rounds are included. To reproduce the figures, group by suite, backend, case and operation, then take the median of the calls for each version. A positive reduction equals 100 × (1 − PR median / main median). The write chart uses shuffled uniform cases from the inline suite and the two window sizes from the repeat suite. The GET chart plots every measured call in the repeat suite. Pair counts compare individual times within a round.

Each request used float32 fields. The total_bytes column counts input or requested payload bytes before framing. Divide by 16 for the payload per SU, averaged across SUs for jagged fields. The width of each field per row is total_bytes divided by rows and fields, again an average for jagged data.
