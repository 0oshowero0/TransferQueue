# SimpleStorage callback serialization

[Per-call timings](samples.csv) and [summary](summary.csv) for a local replay of 32 rows. The [figure](module-update.png) covers importable UPDATE functions. Baseline `223057c`, candidate `42f7dc2`. Eight fresh Python 3.11 processes ran in order m1, c1, c2, m2, c3, m3, m4, c4. Runs prefixed m used main. Runs prefixed c used the candidate. Each workload warmed up eight times per process. Normal Python GC stayed enabled.

The manager routed requests to simulated storage units. ZMQ measured message serialization. RDMA encoded request parameters on an eight-thread executor. The replay used fixed replies in place of network, controller and storage unit execution. GET timing includes local assembly. GET_LINK requests include both local and linked fields. Each workload checked the callback serialization count before timing.

The module and no-callback cases have 600 calls per revision and setting. Dynamic functions have 240 and a closure capturing 250,000 integers has 128. Times are in milliseconds. The pending callback column measures how long a callback queued immediately before the request waited to run. This indicates when the event loop first regained control. It does not measure total event-loop delay.
