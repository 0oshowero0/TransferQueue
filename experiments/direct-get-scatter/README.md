# Direct-GET 的 Rust Scatter 实验

**保留实验分支，暂缓合入。** 多行、小 Tensor、目标位置不规则时，整数索引可以省去大量逐行 Tensor 视图。两组历史 verl V1 负载中，满足条件的字段在训练关键路径上占用的时间可能很短。尚无完整训练提速数据支持长期维护两套 Scatter 实现。

本目录按研究过程保留各阶段的分析、原型和数据。早期报告中的“当前实现”指对应阶段的基线。想直接复核结论，可以先看[双机对照](tq-scatter-rdma-ab/report.md)和 [verl 负载评估](tq-prompts-review/README.md)。

## 研究过程

|阶段|问题与发现|记录|
|---|---|---|
|1. 传输边界|能否让 RDMA 直接写入最终 Tensor？动态注册和注销往往抵消少拷贝一次的收益，后续研究保留预注册接收池。|[原始试验](tq-te-scatter-bench/report.md) · [复核](rdma-scatter-followup-research.md)|
|2. 接收端|已有 Direct-GET，为什么还要创建行视图？等长行可以用行索引，变长行需要描述字节区间。|[行索引与分阶段计时](cpu-scatter-positions/report.md)|
|3. 现有库|哪些库能批量复制任意区间？比较索引展开、逐段调用、编译循环和现成算子。|[批量区间拷贝调研](cpu-copy-ranges/report.md)|
|4. Rust 原型|GET 从接收窗口分散写入最终列，PUT 从离散位置收集到发送窗口。比较复用空间和接入代价。|[前几轮探索的完整梳理](tq-scatter-gather-review/review.md)|
|5. 大行回退|为什么单线程也会慢？分开测线程、目标首次触页和大块复制，验证 1 KiB 分段及保留 Torch 并行路径。|[诊断结论](tq-rust-large-get/report.md) · [线程审计](tq-rust-large-get/thread-audit/README.md) · [缺页实验](tq-rust-large-get/diagnosis/README.md)|
|6. 双机验证|在真实 TQ 调用中验证候选，分开看小行、宽行、等步长路径、CPU 排队和全量 GC。|[报告](tq-scatter-rdma-ab/report.md) · [汇总](tq-scatter-rdma-ab/summary.csv) · [逐轮](tq-scatter-rdma-ab/calls.csv) · [复现](tq-scatter-rdma-ab/reproduce.md)|
|7. 回到 RL|复核 Long-CoT 和 MoE R3 的读取字段、DP 后的行数及每步可能节省的时间。|[评估和取舍](tq-prompts-review/README.md) · [逐对数据](tq-prompts-review/pairs.csv)|

[图表包](figures.zip) 中有数据流示意、动态注册对照和 140 组 Direct-GET 实验。下载解压后用浏览器打开对应 HTML。不同阶段的硬件、基础版本和计时边界有差异，请在同一张实验表内对比。

## 候选实现

基线为 [upstream main 04f7220](https://github.com/Ascend/TransferQueue/commit/04f7220f7c39bfea9848aa5491940e49db4eb467)，[代码与回归测试](https://github.com/0oshowero0/TransferQueue/commit/6f52d10898ddd45b2394e534b19edad086505d37) 可独立检出。复用现有 Direct-GET 预分配列和客户端线程池。连续和等步长写入保持原路径。乱序或变长 Scatter 通过行结束位置和目标字节偏移直接写入输出列。扩展可用时，最长行不超过 32 KiB 或每个复制 worker 只有一个 Torch 线程才用 Rust。其他情况用 Torch。PUT Gather 仅在原型阶段探索。

- [列分配](../../transfer_queue/storage/payload_transfer/direct_get.py) · [路径选择](../../transfer_queue/storage/payload_transfer/codec.py) · [Rust 内核](../../crates/scatter-py/src/lib.rs)
- [内核边界测试](../../tests/test_native_scatter.py) · [分流与断连重试测试](../../tests/test_mooncake_te_payload_transfer.py)
- [双机实验包](tq-scatter-rdma-ab/direct-get-data.zip) 含候选补丁、测试脚本及脱敏后的逐轮结果。表格可用标准库重新生成，无需实验机器。

## 决策依据

16 SU 交替读取时，20 组命中 Rust 的小行负载中位延迟下降 15.4%～42.4%。保留 Torch 的大行在 208 对中有 104 对更快。少量 SU 时全量 GC 能让中位数在快慢两档之间跳变，不能只看单个百分比。

在历史 verl 负载中，每个 Worker 分到 256 或 64 行。对有机会命中的 prompts 做本地回放，单次组装约省 0.80 或 0.54 ms。按每步三次外推，约占历史 Mock-Compute 步耗时的 0.03% 或 0.05%。这些是量级估算。后续应先量出真实训练里符合条件的字段在关键路径上的耗时，再决定是否值得引入原生实现。

复现实验请使用独立工作目录。部分历史脚本会在当前目录写结果，所需基线与绑核条件见各阶段说明。保留了性能和正确性数据，已去掉本机私有路径、主机身份、编译产物和无关运行日志。
