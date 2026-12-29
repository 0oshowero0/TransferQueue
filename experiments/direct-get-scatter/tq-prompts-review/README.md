# 从 GET 延迟到训练步耗时

**结论是暂缓合入。** 在 16 SU 的针对性测试里，乱序小行受益明显。两组历史 verl V1 负载只有少数读取满足同样的条件。这里把历史步骤、字段覆盖和客户端回放分开记录，方便以后拿真实训练轨迹重新评估。

## 1. 哪些字段有机会命中

[历史步骤](historical-steps.csv) 取自 [Direct-GET 实验](https://github.com/Ascend/TransferQueue/pull/281) 的 verl V1 Mock-Compute 数据，TQ 版本为 `3c0b0c8`。Driver 做调度与实际数据处理，GPU 计算由模拟逻辑替代。预热 1 步后取 4 步中位数。这里没有用新分支重跑整个训练流程。

|场景|保留轨迹|每个 DP Worker 行数|每步 GET|其中 3 次 prompts|字节占比|历史步耗时|
|---|---:|---:|---:|---:|---:|---:|
|Long-CoT|4,096|256|17.53 GiB|120.26 MiB|0.672%|7.807 s|
|MoE R3|1,024|64|53.70 GiB|30.26 MiB|0.055%|2.953 s|

每个 prompt 生成 8 条轨迹，随机丢弃 20% 的 prompt 组。用 `2026 + 101 × step` 生成每步长度。prompt 为 512 至 2,048 个 token，response 为 4,096 至 32,768 个 token，MoE 上限降到 16,384。设存活轨迹中 prompt、response 的 token 总数分别为 P、R，三次 prompts 读取合计 24P 字节。按每个阶段读到的字段和 dtype 累加，Driver GET 共 12P + 64R 字节，Worker GET 共 80P + 180R 字节，MoE 额外读 3 × 48 × 8 × 4 × (P + R) 字节。含预热在内，两个场景共 10 步的 Driver 和 Worker 字节总量分别与原记录逐步吻合。

默认复制 worker 允许两个 Torch 线程。先排除连续或等步长直接映射，剩下的任意位置写入只在**整列最长行不超过 32 KiB**时使用 Rust。列的范围是该次客户端 GET，DP 分片后按每个 worker 看到的行判断。

- `prompts` 为 int64，每行 4–16 KiB，满足宽度条件。Driver 的三个全量 GET 都没有取这个字段。
- `responses`、`input_ids`、`position_ids`、`response_mask` 等 int64 列通常有宽行。float32 的 log_probs、advantages 等只要某行超过 8,192 个元素，该列也保留 Torch。MoE 的 `routed_experts` 每个 token 需要 1,536 B。
- 这里只能估算覆盖范围。历史的 Direct-GET 命中率包含 Torch 和等步长路径，不能代表 Rust Scatter 命中率。按每步所有逻辑 Tensor 行计，三次 prompts 约占 6.67% 和 6.25%。对象开销更接近行数，内存带宽开销更接近字节数。

## 2. 单个 Worker 的 prompts 组装

[回放脚本](replay.py) 沿用原长度分布，随机模拟分片与 SU 路由。8 个复制 worker，每个 2 个 Torch 线程，16 个 SU。比较 `04f7220` 和本分支，计时覆盖输出列分配、并发解包和结果封装。逐值检查在计时外完成。三个新进程各回放 4 步 × 16 个分片，共 [384 对原始样本](pairs.csv)。不含网络、Controller 和完整的 verl 长度均衡。

|场景|单次 main 中位数|单次候选中位数|逐对节省中位数|按每步 3 次估算|
|---|---:|---:|---:|---:|
|Long-CoT|2.698 ms|1.896 ms|0.795 ms|2.385 ms|
|MoE R3|1.923 ms|1.383 ms|0.541 ms|1.622 ms|

DP Worker 并发运行，不能把 16 个 Worker 的节省时间直接相加。假设单次节省量接近中位数，三次收益全部落在关键路径上，相当于历史步耗时的约 **0.03% 和 0.05%**。这是量级估算，既没有测量完整训练提速，也没有给出严格上界。网络和计算重叠、慢 Worker、共享资源竞争、GC 长尾都可能改变结果。

## 3. 复核办法

在已安装本分支原生扩展的仓库根目录执行，需有 `04f7220` 的 Git 对象。每次输出在新的临时目录。根据本机拓扑选择同一 NUMA 节点内未共享物理核的 CPU。

```bash
repo="$PWD"
work=$(mktemp -d)
mkdir "$work/base"
git archive 04f7220 transfer_queue | tar -xf - -C "$work/base"
cd "$work"
TQ_BASE="$work/base" PYTHONPATH="$repo" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  taskset -c 11-26 python3 "$repo/experiments/direct-get-scatter/tq-prompts-review/replay.py"
```

后续优先采集真实请求的列最长行、行数、布局、实际路径和阶段耗时。若大量小行确实位于关键路径，再对照新旧两版的完整 step，检查吞吐和长尾。若统一的区间复制内核能同时简化 PUT 与 GET，也值得重评维护成本。
