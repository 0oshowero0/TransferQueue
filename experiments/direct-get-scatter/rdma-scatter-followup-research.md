# MooncakeTE Scatter READ 是否值得替换现有 GET

> 这是 Rust Scatter 探索之前的复核。下文的“当前路径”指 TQ `223057c` 版本的 GET。实验测试了直接把 RDMA 数据写入最终列的方案，未测试 Rust CPU 散写。两组实验应分别解读。

**建议保留当时的默认路径。** 旧双机矩阵里，16 SU、单客户端的 50 个主测点中，逐列动态直写的中位延迟只在 4 个点更低。最有希望的是需要打散到大量小行的列。若训练侧本来就有可复用的固定输出，值得单独评估预注册输出。当前没有足够证据向所有 GET 引入动态注册和新的生命周期管理。

本次只读复核 [原实验与限制](tq-te-scatter-bench/report.md) 和 [逐轮计时](tq-te-scatter-bench/results/rounds.csv)，没有新跑双机。代码对照 [TQ 223057c](https://github.com/Ascend/TransferQueue/tree/223057c5696bf1517658159df3cbf689c4560f5e)。原实验用 TQ `787fa0d`、Mooncake 0.3.14，两台 8 × 400G RoCE 主机各固定 NUMA 0，客户端用四张本地网卡。测试包含输出分配、控制信令、SU 备货、RDMA、CPU 组装、动态注册和注销。预先提供路由与元数据，未跑完整 Controller、Ray、重试或训练。后续 TQ 改过注册池映射、信令解码等，绝对数字只属于原实验。

## 只改行顺序，结论就反转

重新汇总 [第一组](tq-te-scatter-bench/node0/out/scaleA_16.csv) 和 [反序组](tq-te-scatter-bench/node0/out/confirm_16.csv)，排除预热，按每个方案所有计时轮取中位数。单客户端、16 SU、单列，单位 ms。A 是原 TQ 数据路径，B 每次新分配并本地注册最终列，共用到所有 SU 完成后注销，C 在多轮间直接覆盖同一份预注册输出。C 不含一次性分配、触页和注册，仅用于观察复用上限。

| 总量 | 行大小与布局 | A 中转池 + CPU | B 动态直写 | C 复用输出 | A ÷ B | 每方案轮数 |
|---|---|---:|---:|---:|---:|---:|
| 1 GiB | 4 KiB 定长乱序 | 581.41 | 240.82 | 99.21 | **2.41×** | 6 |
| 1 GiB | 4 KiB 定长等步长 | 65.77 | 210.76 | 73.67 | **0.31×** | 3 |
| 1 GiB | 16 KiB 定长乱序 | 163.44 | 180.56 | 34.52 | 0.91× | 6 |
| 1 GiB | 平均 16 KiB 变长乱序 | 181.21 | 227.67 | 84.39 | 0.80× | 6 |
| 4 GiB | 16 KiB 定长乱序 | 651.47 | 303.08 | 127.24 | **2.15×** | 6 |
| 4 GiB | 16 KiB 定长等步长 | 207.92 | 287.32 | 101.63 | 0.72× | 3 |

头两行的数据量、总行数及 B 的 262,144 个目标片段完全相同。A 对等步长布局可以直接构造二维视图，乱序时要拆出逐行视图、生成拷贝列表、散写并释放视图。A 在两种布局下从发起读到收齐的中位耗时分别为 533.63 和 65.13 ms，收尾分别为 47.90 和 0.61 ms。B 在两种布局中均需生成 26 万个目标片段，注册和注销的合计耗时在乱序与等步长布局下分别为 146.09 和 132.64 ms。等步长时连 C 也没有赢。这个反例说明用总量、平均行宽或片段数判断收益都会遗漏现有 CPU 快路径。等步长只跑了一组，需复测后才能量化差距。[阶段数据](tq-te-scatter-bench/results/client_stages.csv) 中的 plan、copy 是各 SU 计时总和，不能当墙钟相加。

**多列与并发也会改变收益。** [多列独立组](tq-te-scatter-bench/results/summary.csv) 中，4 GiB 拆成 18 列、每行 256 KiB 乱序时，A 为 219.65 ms，B 为 675.35 ms，并行逐列注册 228.90 ms，整批单次注册 262.77 ms，批量注册 235.79 ms。四个客户端各读 1 GiB 单列、16 KiB 定长乱序，同步轮耗时由 452.94 降至 256.65 ms，单客户端相同输入反而变慢。并发下减少 CPU 工作可能有价值，尚未独立测量内存控制器或调度竞争。

## 两块内存各自归谁

- 现有 [Manager](https://github.com/Ascend/TransferQueue/blob/223057c5696bf1517658159df3cbf689c4560f5e/transfer_queue/storage/managers/simple_storage_manager.py#L844-L868) 按 schema 预分配 [OutputColumn](https://github.com/Ascend/TransferQueue/blob/223057c5696bf1517658159df3cbf689c4560f5e/transfer_queue/storage/payload_transfer/direct_get.py#L58-L83)。底层是 NumPy 字节区，由返回的 Tensor 继续持有。另有 [512 MiB 客户端池](https://github.com/Ascend/TransferQueue/blob/223057c5696bf1517658159df3cbf689c4560f5e/transfer_queue/storage/payload_transfer/rdma/config.py#L29-L32)，默认 16 × 32 MiB。
- [RDMA 客户端](https://github.com/Ascend/TransferQueue/blob/223057c5696bf1517658159df3cbf689c4560f5e/transfer_queue/storage/payload_transfer/rdma/client.py#L931-L982) 先用 [同步 READ](https://github.com/Ascend/TransferQueue/blob/223057c5696bf1517658159df3cbf689c4560f5e/transfer_queue/storage/payload_transfer/mooncake_te/engine.py#L171-L182) 读入槽位，读完整个 SU 窗口后发送 ACK，CPU 再把数据拷入最终列。[布局绑定](https://github.com/Ascend/TransferQueue/blob/223057c5696bf1517658159df3cbf689c4560f5e/transfer_queue/storage/payload_transfer/codec.py#L414-L470) 能识别连续、等步长和一般散写，一般散写调用 [split_with_sizes_copy](https://github.com/Ascend/TransferQueue/blob/223057c5696bf1517658159df3cbf689c4560f5e/transfer_queue/storage/payload_transfer/codec.py#L154-L191)。
- 直接写最终列必须让本地网卡能够访问这块输出内存。B 只在 GET 读数据时绕过接收槽，仍可保留原池服务 PUT、非 Tensor 和不命中的请求。直接把槽位交给用户会让归还时间依赖用户持有时长，1 GiB 输出也超过默认整池容量。C 的复用前提是调用方已结束使用上轮所有结果及其视图。

## 注册开销、API 与失败路径

[四网卡 NumPy 单块试验](tq-te-scatter-bench/results/threshold.csv) 中，1 GiB 注册 146.17 ms，注销 0.38 ms，CPU 连续拷贝到新输出 121.52 ms。瓶颈主要在注册。单块 4095 → 4096 MiB 的注册加注销从 504.27 降到 186.22 ms。[Mooncake 0.3.14 源码](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp#L600-L645) 在该配置下会对单块至少 4 GiB 的内存并行预触页并跨网卡并行注册。分成多列逐个注册时不能用总量触发该行为。

[对齐专项](tq-te-scatter-bench/results/align.csv) 对 1、32、256 MiB 各测一张和四张网卡。未对齐 60 次有 150 条告警，对齐 60 次为 0，两组注销后 VmPin 相对初值最大差额都是 0 KiB。[恢复 fork 状态](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/rdma_context.cpp#L978-L995) 发生在 MR 注销成功后。后续原型应独占整页，起点按系统页对齐并将占用空间向上补齐，避免涉及相邻分配。原实验未验证 fork 后行为，也未验证改为对齐后完整矩阵的耗时。

- [TQ 依赖](https://github.com/Ascend/TransferQueue/blob/223057c5696bf1517658159df3cbf689c4560f5e/pyproject.toml#L130) 允许 Mooncake 0.3.13。[0.3.13 的 Python 绑定](https://github.com/kvcache-ai/Mooncake/blob/v0.3.13/mooncake-integration/transfer_engine/transfer_engine_py.cpp) 没有本次使用的 Scatter ticket 和批量数组 READ 接口。核对的是原实验 [0.3.14 的绑定](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-integration/transfer_engine/transfer_engine_py.cpp#L1883-L1940)。
- `batch_transfer_{sync,async}_read_arrays` 接收地址和长度数组，省去逐个 Python 整数转换的潜力需单测。[批量绑定](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-integration/transfer_engine/transfer_engine_py.cpp#L912-L960) 仍会构造原生向量，不能省掉注册。实验使用 `scatter_transfer_sync_read_with_ticket`，以基址、容量、偏移和长度描述目标。它与 `submit_scatter_read` 都不能替调用方管理输出寿命。
- [同步接口只调用一次 drain](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-integration/transfer_engine/transfer_engine_py.cpp#L685-L706)，超时仍可能处于 [COMPLETION_UNKNOWN](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-integration/transfer_engine/transfer_engine_py.cpp#L98-L122)。读取成功才能确认窗口并交付结果。失败时必须等所有相关 DMA 已排空才可注销或复用目标。现有 Manager 的 `asyncio.gather` 可在其他 SU 还在读时抛出首个错误，简单在外层 `finally` 注销共享目标会过早。[原槽位隔离](https://github.com/Ascend/TransferQueue/blob/223057c5696bf1517658159df3cbf689c4560f5e/transfer_queue/storage/payload_transfer/rdma/client.py#L524-L538) 保护不了另行注册的最终输出。这是候选方案要处理的新问题。

## 最小补测

优先补一个低成本对照。在同一 TQ 版本上，对 1 GiB 单列、每行 4 KiB 的等步长和打乱两组，用现有路径、页对齐动态直写、复用输出进行正反序各一轮，每轮独立预热再测五次。追加 1 GiB 平均 16 KiB 变长乱序，检验真实需求。保持同样 NUMA、CPU、网卡和 16 SU，计入构造位置、触页、注册、传输及注销，逐轮记下实际使用的布局、行视图数、CPU 时间、缺页和尾部耗时。

只有当应用确实有此类热点时再做完整接入验证。单独覆盖跨窗口行、某个 SU 提前失败而另一个仍在写、超时未排空、调用方持有上一轮的 Tensor 继续发起下一轮 GET。若无法保证最终输出的所有权与使用期限，保留当前实现。
