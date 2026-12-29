# TQ 的 Direct-GET 为什么还要拆行，Rust 能省掉多少工作？

**建议先推进 GET 的不规则行拷贝。** 同一台机器上，8,192 行 × 4 列、每格约 1 KiB 时，Rust 把变长 GET 的客户端 CPU 时间从 94.57 ms 降到 57.96 ms。每行约 256 KiB 时反而从 10.58 ms 增加到 12.56 ms。决定收益的因素包括行数、行宽和已有拷贝路径的并行度。PUT 可以复用核心操作，接入收益要独立评估。

所有实验基于 [TQ 223057c](https://github.com/Ascend/TransferQueue/tree/223057c)。只改了独立实验脚本，未改生产代码。下文按问题顺序组织。第一、二轮用来选择方案，第三轮在同一个实验内比较当前实现和 Rust。

## 1. GET 还剩哪一步？

以 SimpleStorage 的 RDMA GET 为例。网卡先将数据读入客户端已注册的接收窗口。Manager 根据 schema 为每个可直写的字段预分配一块最终内存。客户端从窗口直接写入这块内存，最后封装成 TensorDict。Direct-GET 已省掉了中间 slab 和第二次全量重排。现在要优化的是留下来的这一次 CPU 拷贝。

一次 GET 的结果可能来自 16 个 SU。每个 SU 回来的字节流是连续的，它对应的样本在最终 batch 中却可能分散在第 0、3、7 行。判断依据是[路由后的输出位置](https://github.com/Ascend/TransferQueue/blob/223057c/transfer_queue/storage/managers/simple_storage_manager.py#L214-L231)。原始 global index 有空洞，仍然可能排出连续的目标位置。

| 一个 SU 在这一列的目标位置 | [当前 Codec 的做法](https://github.com/Ascend/TransferQueue/blob/223057c/transfer_queue/storage/payload_transfer/codec.py#L414-L474) | 本次实验 |
|---|---|---|
| 连续，行长可变 | 一段连续内存 | 保留 |
| 等长、正向等步长，如 0、16、32 | 一张二维步长视图 | 保留 |
| 等长乱序、倒序、非连续变长 | 按行建立目标视图，再 Scatter | 仅替换这里 |

[OutputColumn.byte_rows()](https://github.com/Ascend/TransferQueue/blob/223057c/transfer_queue/storage/payload_transfer/direct_get.py#L63-L76) 每列按需拆一次，所有 SU 共用。8,192 行 × 4 列全部走 Scatter，会产生 32,768 个目标 Tensor 视图。视图共享原有数据，但对象仍要创建和释放。[每个接收窗口](https://github.com/Ascend/TransferQueue/blob/223057c/transfer_queue/storage/payload_transfer/codec.py#L152-L191) 还要用 Python 循环收集长度和目标视图，才能调用 `torch.split_with_sizes_copy(..., out=views)`。

第一轮单列分阶段测试中，8,192 行 × 1 KiB 单独建视图耗时 5.62 ms、释放列元数据 1.41 ms。512 行 × 256 KiB 时分别为 0.69 和 0.19 ms。这是预触页、串行处理的独立实验，只用来说明成本随行数变化。

## 2. 第一次尝试，改用整数行号

等长乱序可以把目标看成行宽固定的矩阵，做一次 `out[positions] = src` 或 [Torch index_copy_](https://docs.pytorch.org/docs/2.9/generated/torch.Tensor.index_copy_.html)。第一轮 8,192 × 4、每格 1 KiB，当前实现 74.93 ms，NumPy 27.54 ms，Torch uint8 28.18 ms。固定总量 128 MiB 时，NumPy 在 8–32 KiB 的行上收益明显，64 KiB 左右趋近基线，更宽的行开始变慢。

变长行无法按固定行宽寻址。可以把行号展开成 token 索引，但 32 MiB 的一维 int32 数据就要再生成 64 MiB 的 int64 索引。真正需要的信息只有每个区间从哪里读、写到哪里、复制多少字节。

## 3. 第二次尝试，把一批区间一起交给底层

把每行换成整数，仍然在 Python 中逐段调用复制函数，会保留跨语言调用、临时切片和多线程争用。第二轮同一组 8,192 行 × 1 列、平均 16 KiB 的变长 GET，当前实现 **45.89 ms**，Python 逐段 **91.44 ms**，Numba 编译循环 **34.35 ms**。这组对照解释了为什么要把整个区间循环一次交出去。

- Torch 的 [split_with_sizes_copy](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/TensorShape.cpp#L4900-L4945) 和 foreach 仍要传入 Tensor 列表。NumPy 结构化 dtype 能描述变长区间，实测动态建表成本高，字段偏移 2³¹ 字节也会失败。
- UCX 的 [ucs_iov_copy](https://github.com/openucx/ucx/blob/v1.20.0/src/ucs/sys/iovec.c#L24-L59) 很接近所需操作，但[头文件属于内部接口](https://github.com/openucx/ucx/blob/v1.20.0/src/ucs/Makefile.am#L93-L133)。mpi4py 的 Pack/Unpack 在本机两线程仅用约一个 CPU 核。
- Numba 把循环挪到机器码并释放 GIL，适合验证方向。冷缓存时仅导入内核模块和首次可写源编译就分别花了 169 ms 和 506 ms。TQ 已有 Rust 构建流程，因此值得试预编译实现。

## 4. 第三次尝试，Rust 只做批量字节拷贝

```python
copy_ranges(src, dst, src_offsets, dst_offsets, lengths)
```

两个缓冲区是连续的一维 uint8 数组，三个索引数组是 int64，单位为字节。举例来说，接收窗口里 A、B、C 分别占 2、4、2 字节。GET 传入 `[0, 2, 6]`、`[0, 5, 11]` 和 `[2, 4, 2]`，写入目标列的三个位置，保留中间其他 SU 的数据。

Python 继续处理 schema、路由、行边界与跨窗口裁剪。Rust 先校验数组、读写属性、源和目标的内存重叠以及边界，再快照本次区间，释放 GIL，同步完成这批复制。每次处理一个源到一个目标的区间批次。跨窗口时只裁剪首尾，空行不写。内核不留指针，不新建线程。

三个数组是通用内核的入参。GET 其中一侧连续，长期只需记录窗口所在字节流的累计终点和列内起点。例如累计终点为 [2, 6, 8]，相邻终点之差就给出了各段长度。为方便验证，当前原型保留了起点、长度、累计终点和列内位置四个数组。若决定合入，可让 Rust 根据两个数组和窗口范围直接推导每段，减少 Python 侧的临时分配。这一步尚未测量。

### 客户端 CPU 回放

调用真实 `Manager.get_data` 和 `PayloadAssembler`，用预生成、已解码的各 SU 回复替代网络。计时包括路由、分配输出、校验、生成索引、拷贝和最终组装，止于结果返回。排除 Controller、SU 处理、网络传输、信令解码及用户释放结果。多列的变长负载复用同一长度分布。

下表为每组 9 轮中位数，单位 ms。加速比等于该进程基线除以 Rust 时间。反序在独立进程倒置负载顺序，候选实现每轮随机交替。横线表示未测。

| 行 × 列与布局 | 平均每格 | 当前 | NumPy 行赋值 | Numba 已预热 | Rust | Rust 加速比 | 反序加速比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512 × 4 等长内联 | 256 B | 8.25 | 4.61 | 3.98 | 4.94 | 1.67× | 1.72× |
| 64 × 4 等长内联 | 4 KiB | 4.67 | 3.53 | 3.28 | 3.29 | 1.42× | 1.22× |
| 8,192 × 4 等长乱序 | 1 KiB | 72.59 | 21.59 | 23.26 | 23.60 | 3.08× | 2.85× |
| 8,192 × 1 等长乱序 | 16 KiB | 34.57 | 24.63 | 24.15 | 25.14 | 1.38× | 1.39× |
| 512 × 1 等长乱序 | 256 KiB | 10.16 | 12.02 | 11.03 | 12.06 | 0.84× | 0.86× |
| 512 × 4 变长内联 | 256 B | 9.98 | — | 6.07 | 6.48 | 1.54× | 1.51× |
| 8,192 × 4 变长乱序 | 1 KiB | 94.57 | — | 57.45 | 57.96 | 1.63× | 1.78× |
| 8,192 × 1 变长乱序 | 16 KiB | 42.00 | — | 32.49 | 33.52 | 1.25× | 1.25× |
| 4,096 × 2 变长跨窗口，2 SU | 16 KiB | 55.13 | — | 42.53 | 48.66 | 1.13× | 1.18× |
| 1,024 × 1 变长 [L,384] int32 | 96 KiB | 10.77 | — | 10.80 | 11.49 | 0.94× | 0.98× |
| 512 × 1 变长乱序 | 256 KiB | 10.58 | — | 11.57 | 12.56 | 0.84× | 0.85× |
| 8,192 × 4 等长等步长对照 | 1 KiB | 21.92 | 22.36 | 21.93 | 22.01 | 1.00× | 1.00× |

等长乱序用现有 NumPy 已经很快。Rust 的主要价值是用相同接口覆盖变长和只读输入，避免逐行创建对象，也不用运行时编译。只读内联还省了原来转成 bytearray 的一次复制。等步长对照始终走原路径。

变长 1 KiB 正序的 9 轮中，发生全量 GC 的总次数从 4 降至 1。只看无全量 GC 的轮次，中位数仍从 90.89 ms 降至 57.75 ms。减少 GC 只能解释部分差异，主表保留了所有慢轮。

### 大行为什么反而变慢？

约 128 MiB 的变长数据，平均 16 KiB 时有 8,192 行，平均 256 KiB 时只有 512 行。可省掉的对象数量差 16 倍，复制的字节数接近。大行下拷贝带宽更关键。

把外层拷贝线程固定为 1，单独改变 Torch 算子内部线程数。每行约 256 KiB 的变长 GET，Torch 从 1 线程的 52.03 ms 降到 2 线程的 33.00 ms，Rust 为 62.35 和 60.58 ms。外层 8 线程、Torch 内部 1 线程时，两者为 12.08 和 12.46 ms。每个 Rust 调用内部是串行复制，只靠不同窗口任务并发。Torch 的内部并行解释了一部分差距。即使都只有单线程，Rust 也没有追平，仍需分开测预触页与新分配目标、索引转换及实际复制。

**现阶段不能据此定一个通用的行宽阈值。** 第一轮的 64 KiB 是 NumPy 在这台机器上的观测，尚未测出 Rust 的稳定分界。

## 5. PUT 能复用什么？

GET 的目标已经明确，才有必要看反向操作。对于单列，交换上例中的源和目标，再互换两组偏移，就能把 A、B、C 聚集到连续的发送窗口。长度不变。

[PUT 的 PayloadPlan](https://github.com/Ascend/TransferQueue/blob/223057c/transfer_queue/storage/payload_transfer/codec.py#L235-L286) 已用三个列表保存流中累计终点 `_seg_ends`、源缓冲区编号 `_src_indices` 和源内偏移 `_src_offsets`。它描述整个请求，能引用多个字段和不同内存。Rust 的三个数组只描述一次调用的两个缓冲区。两者用途不同。原型在单源情况下用相邻累计终点推导长度，按本次窗口计算目标偏移。

上轮 512 段 × 1 KiB 的 550.5 → 56.4 µs 比较中，候选绕过了通用计划的部分建表工作。它只能代表两种完整做法的差异。这次所有方案都执行 `add_source`、`add_segment` 和 `close`，基线调用 `write_slice`，Rust 还要支付列表转数组和长度计算的成本。

| 单源离散区间 × 平均大小 | 当前 µs | Rust µs | 加速比 | 独立复测 |
|---|---:|---:|---:|---:|
| 16 × 256 B | 13.0 | 8.7 | 1.49× | 1.46× |
| 512 × 1 KiB | 280.0 | 113.1 | 2.48× | 2.49× |
| 4,096 × 256 B | 2,232.4 | 770.8 | 2.90× | 2.96× |
| 512 × 16 KiB | 887.7 | 714.7 | 1.24× | 1.24× |
| 32 × 256 KiB | 660.0 | 608.5 | 1.08× | 1.10× |

单线程、单个已触页窗口，预热 4 轮，正式 21 轮中位数。仅测计划构建与窗口填充。未包含上游准备数据、完整多源调度和传输。多来源需要分组调用，跨步来源还有自己的路径，建议暂时保留现有发送计划。

## 6. 维护边界和建议

1. 保留现有连续、等步长路径。优先验证 GET 的批量拷贝，和当前实现比较小行收益与大行回退。暂不加入随机器变化的阈值或第二个线程池。
2. 独立的可选 Rust 模块只暴露 `copy_ranges`。沿用 [TQ 的 PyO3 构建方式](https://github.com/Ascend/TransferQueue/blob/223057c/pyproject.toml#L1-L17)，在使用 Python Controller 时也可加载。若未安装扩展，继续走当前 Torch 路径。执行中报错直接上抛。
3. [原型](numpy310/src/lib.rs) 共 79 行，只有一处 `unsafe`。维护重点是所有权。调用方要把窗口租约持有到同步返回，输入和索引保持稳定，不允许其他线程同时访问正在写入的目标区间。不同线程可以写同一列的不相交区间。内核检查源和目标缓冲区不能重叠，不跟踪其他调用的写入范围。64 位平台每个区间的原生快照额外占 24 B，另有 Python 侧索引数组。仍有优化空间。
4. 第一版使用 Python Buffer 协议的直接绑定，受 [Py_buffer 稳定 ABI 从 3.11 开始](https://docs.python.org/3/c-api/buffer.html#c.Py_buffer) 的约束。实测版本采用 Rust NumPy 绑定，沿用 `abi3-py310`。新增 Cargo 构建依赖，无需给 TQ 增加 Python 运行时依赖。整个 wheel 的构建和 ARM 尚未验证。
5. 若要做正式 PR，先验证真实的多 SU 变长 GET、单 SU 大行与少量宽行混入大量小行的情况。PUT 另测多来源分组成本，独立决定是否接入。

## 复现实验

实验环境为 Linux x86-64，Xeon Platinum 8582C，Python 3.11.2，Torch 2.9.1，NumPy 1.26.0，Numba 0.65.0。GET 绑定 NUMA 0 的 CPU 20–36，8 个拷贝线程，各自 Torch 设为 2。16 个模拟 SU，跨窗口专项用 2 个。每 SU 至多 160 KiB 使用只读源，其余按 32 MiB 窗口处理。每组先做逐值核对，再预热 2 轮，开启 GC。线程对照各 7 轮。PUT 绑定同节点 CPU 45–46。Numba 导入时 SciPy 提示 NumPy 版本建议至少为 1.26.4，实验未调用 SciPy。

同一份扩展在 Python 3.10.20 + NumPy 1.26.4、Python 3.11.2 + NumPy 1.26.0 和 2.4.6 上分别通过 300 组随机跨窗口双向拷贝、16 组非法输入、8 个线程对同一列交错写入和超过 2 GiB 偏移检查。另有 1,024 组独立 Codec 检查，覆盖只读、非对齐、空行、倒序和窗口切在行内。NUMA 与线程结论限于本机。

将本目录复制到独立工作目录，准备 TQ 依赖、Numba、Rust 2024 工具链和含 223057c 的本地仓库。选择本机同一 NUMA 上的不同物理核。完整命令会覆盖工作目录中的 CSV。

```bash
export TQ_REPO=/path/to/TransferQueue CPUS=20-36 PAIR=45-46
bash run.sh smoke
bash run.sh
```

[summary.csv](summary.csv) 汇总中位数、四分位数和 GC。`forward.csv`、`reverse.csv` 是本轮主实验，`thr-外层线程数-Torch线程数.csv` 和 `one.csv` 是并行度对照，`put.csv` 与 `repeat_put.csv` 是单源发送测试。

[第一轮行号索引回放](../cpu-scatter-positions/report.md)和[第二轮区间复制对照](../cpu-copy-ranges/report.md)分别保留了当轮的脚本和明细，指标按各自基线解读。[后续的大行分析](../tq-rust-large-get/report.md)进一步拆分了首次写入缺页与线程调度的影响。
