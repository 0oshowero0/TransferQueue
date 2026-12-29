# TQ 的 CPU 批量区间拷贝能复用哪些库？

**目前最适合验证收益的方案是 Numba。** 用一小段整数循环就能支持两端离散、任意长度、预分配目标和只读源。它要求新增编译运行时，首用有明显开销。如果优先保持安装简单，建议暂时保留现有变长路径，等长乱序单独考虑 NumPy 行索引。没有改动 TQ 生产代码。

## 需要什么接口

TQ 的 [PayloadPlan.write_slice](https://github.com/Ascend/TransferQueue/blob/223057c/transfer_queue/storage/payload_transfer/codec.py#L235-L286) 和 [Direct GET Scatter](https://github.com/Ascend/TransferQueue/blob/223057c/transfer_queue/storage/payload_transfer/codec.py#L152-L191) 在单列内恰好互为反向。PUT 把多个区间拼成连续窗口，GET 把窗口写进最终列的离散位置。只需要单侧连续的场景可用类似 I/O 向量的表达。双端都离散的通用接口还可以表达任意源和目标偏移。

| 区间 | 流中范围 | 列中范围 |
|---|---|---|
| A | [0,4) | [20,24) |
| B | [4,10) | [0,6) |
| C | [10,14) | [11,15) |

存两组数就够了。列内起点是 [20,0,11]，流中终点是 [4,10,14]。当窗口只覆盖 [3,12)，要依次处理 A 的末尾 1 字节、B 的 6 字节和 C 的开头 2 字节。空行可以跳过。一个 PUT 窗口可能横跨多个字段或多个来源，需按来源分组、逐组提交，不能假定整个请求只有一块源内存。

实验原型使用更通用的 `src_offsets, dst_offsets, lengths` 三数组接口。每个区间指向两个不同的连续一维 uint8 存储。约定目标区间互不重叠、读写之间不别名、返回前复制完成。若用于 TQ，建议对外仍只表示流中累计终点和离散侧偏移，让拷贝函数负责窗口裁剪，不把内存地址带出调用范围。

## 现有库的能力和局限

| 候选 | 能力 | 对 TQ 的意义 |
|---|---|---|
| [Torch index_copy_](https://docs.pytorch.org/docs/2.9/generated/torch.Tensor.index_copy_.html) | 按固定形状的行复制 | 等长可行。变长一维 int32 若按 token 展开，每 32 MiB 数据需要 64 MiB 的 int64 索引 |
| [Torch foreach](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/ForeachOpsKernels.cpp#L364-L374) 和 [split_with_sizes_copy](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/TensorShape.cpp#L4900-L4945) | 按 Tensor 列表提交 | 仍需传逐段视图。后者正是当前路径 |
| [Torch Jagged](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/nested/_internal/ops.py#L674-L703) 和 [FBGEMM](https://github.com/pytorch/FBGEMM/blob/8b7a5bf10ecadcf02372d703b88a72ccc1915ffe/fbgemm_gpu/src/jagged_tensor_ops/jagged_tensor_ops_cpu.cpp#L1279-L1351) | 变长张量操作 | 所查 Jagged 路径在部分布局下仍拆行，FBGEMM 的 jagged_index_select_2d_forward_cpu 另行分配输出 |
| [NumPy 结构化 dtype](https://numpy.org/doc/stable/user/basics.rec.html#assignment-from-other-structured-arrays) | 每一段对应一个 Vn 字段。两端按字段顺序复制，保留间隙 | 公共 API，可表达双端离散，动态建类型昂贵，大偏移和 GIL 有限制 |
| [PyArrow scatter](https://arrow.apache.org/docs/python/generated/pyarrow.compute.scatter.html) | 根据索引生成结果 | 调用方不能传任意的预分配目标。MemoryPool 不等于指定 out |
| [mpi4py](https://mpi4py.readthedocs.io/en/stable/reference/mpi4py.MPI.Datatype.html) | BYTE.Create_hindexed 指定长度和偏移，Pack / Unpack 本地双向拷贝 | 可直接用公开 API，但需 MPI 初始化、管理 datatype 及线程语义，并发拷贝表现差 |
| [UCX ucs_iov_copy](https://github.com/openucx/ucx/blob/v1.20.0/src/ucs/sys/iovec.c#L24-L59) | 连续的一端加离散 iovec，支持跳过开头和限定长度，双向同步拷贝 | 最接近 TQ 的现有原语，无需 Agent 或注册。其头文件列在 [noinst_HEADERS](https://github.com/openucx/ucx/blob/v1.20.0/src/ucs/Makefile.am#L93-L133)，不建议用 ctypes 绑定私有 ABI 作为通用实现 |
| [Numba](https://numba.readthedocs.io/en/stable/user/jit.html#nogil) | 自行写短循环，编译为本机代码，整个区间批次释放 GIL | 双端任意偏移，无需手写 C++ 或额外线程池。需 Numba 和 llvmlite，不能视为零依赖 |

所查的 Torch 2.9.1 CPU 接口中没有同时提供任意字节范围和指定目标的通用操作。试过将 narrow + copy_ 循环交给 torch.compile。使用 Python 列表的三个不同布局在计数后端触发三张图，换成 Tensor 给出偏移后，在本次 fullgraph 实验遇到数据依赖标量错误。这只说明朴素写法不合适。[图中断说明](https://docs.pytorch.org/docs/stable/compile/programming_model.common_graph_breaks.html)

## GET 实验

TQ 基线 [223057c](https://github.com/Ascend/TransferQueue/tree/223057c)。本机 Intel Xeon Platinum 8582C，NUMA 0，CPU 20–36，Python 3.11.2，Torch 2.9.1，NumPy 1.26.0，Numba 0.65.0，llvmlite 0.47.0。GC 开启。16 个模拟 SU，8 个拷贝线程，每线程 Torch 设为 2。rcross 专项使用 2 SU。没有使用远端测试机，也没有网络、Controller、Ray 或 SU 处理时间。

调用真实 Manager.get_data 和 PayloadAssembler，使用预生成且已解码的回复。每 SU 最多 160 KiB 为只读内联，其余走可写 32 MiB 窗口。保留校验和规则布局，仅替换 Scatter。计时包含路由、申请输出、索引生成、窗口拷贝和最终 TensorDict 组装，停止在返回结果，排除用户释放。计时前验证逐元素值、类型及 offsets。每组预热 2 轮，随机交替 9 轮，表中均为中位数，单位 ms。每个进程有独立的基线。

### 主实验

| 数据 | 当前 TQ | 逐段复用 PUT 拷贝函数 | NumPy 结构化 | Numba 切片赋值 | Numba 编译循环 |
|---|---:|---:|---:|---:|---:|
| 变长 512 × 4，约 256 B | 10.38 | 6.25 | 8.82 | 7.01 | 6.00 |
| 变长 8,192 × 4，约 1 KiB | 103.55 | 74.93 | 91.99 | 56.55 | 56.18 |
| 变长 8,192 × 1，约 16 KiB | 45.89 | 91.44 | 42.30 | 43.05 | 34.35 |
| 变长 512 × 1，约 256 KiB | 11.16 | 13.65 | 14.16 | 14.41 | 11.78 |
| 变长 1,024 × 1，[L,384] int32 | 11.39 | 18.94 | 12.22 | 12.57 | 10.85 |
| 变长跨窗口 4,096 × 2，约 16 KiB | 56.03 | 79.58 | 55.22 | 55.66 | 42.97 |
| 等长乱序 8,192 × 4，1 KiB | 70.53 | 42.95 | 61.85 | 24.31 | 24.57 |
| 等长乱序 512 × 1，256 KiB | 10.54 | 13.53 | 12.96 | 15.05 | 11.44 |

### 两轮独立对照

UCX 1.20.0 系统库和 MPICH 4.3.2 自带的库分进程测量。每格内用同一行负载自己的基线比较，不能拿不同进程的绝对值直接排序。

| 数据 | 反序基线 | UCX | Numba | MPI 组基线 | mpi4py | Numba |
|---|---:|---:|---:|---:|---:|---:|
| 变长约 256 B | 10.36 | 9.49 | 6.40 | 10.43 | 7.21 | 6.36 |
| 变长约 1 KiB | 190.68 | 67.48 | 56.51 | 97.66 | 70.27 | 54.77 |
| 变长约 16 KiB | 41.47 | 34.98 | 32.34 | 43.48 | 88.44 | 33.15 |
| 变长约 256 KiB | 12.32 | 13.35 | 11.64 | 11.19 | 62.56 | 11.69 |
| 变长跨窗口 | 59.13 | 50.00 | 44.19 | 57.52 | 82.43 | 43.95 |

约 1 KiB 的变长负载存在显著 GC 波动。三次基线分别有 4、5、4 次全量 GC，正好能把 9 个样本的中位数推到另一组。仅看未发生全量 GC 的轮次，基线分别为 94.88、107.41、93.26 ms，Numba 为 56.18、56.51、54.77 ms。正式表格没有删样本。约 16 KiB 的三次加速为 1.34×、1.28×、1.31×。256 KiB 行则一轮变快、两轮变慢。

单拷贝线程对照另跑 7 轮。约 256 KiB 的变长列，当前 34.24 ms，Numba 51.96 ms，MPI 64.63 ms。不能假定 8 线程的结论同样适用于单线程或少 SU。

## PUT 的反向验证

额外测了一个来源、随机离散区间、一个连续窗口。输入为 Python 的位置和长度列表，目标已触页。计时含建表、拷贝、释放临时计划。基线实际调用 PayloadPlan.add_segment 与 write_slice。候选直接对这些列表构造索引，省掉了通用计划的部分工作。单线程 3 轮预热，15 轮中位数，单位 µs。

| 区间数 × 平均大小 | 当前 PayloadPlan | Numba | UCX | NumPy 结构化 | np.concatenate |
|---|---:|---:|---:|---:|---:|
| 16 × 256 B | 24.5 | 5.2 | 31.5 | 35.0 | 11.8 |
| 512 × 1 KiB | 550.5 | 56.4 | 106.4 | 742.6 | 274.6 |
| 4,096 × 256 B | 4,223.8 | 337.1 | 378.0 | 5,867.5 | 2,131.8 |
| 512 × 16 KiB | 1,146.9 | 646.9 | 712.3 | 1,339.5 | 873.8 |
| 32 × 256 KiB | 701.0 | 597.3 | 649.1 | 667.5 | 622.8 |

另一进程单独测了 MPI，512 × 1 KiB 时当前 291.0 µs，Numba 49.6 µs，MPI 145.5 µs。基线有较大进程间差异。这里不含 schema、跨列多来源、实际网络、SU，也没有测试全量 PUT 的并发和 RSS，不能把表里的比值当作端到端收益。

## 为什么几种方式的表现不同

**NumPy 的类型构造和版本差异。** 512 段约 1 KiB，构造两份 dtype 的中位数 330 µs，复用时拷贝 136 µs，整体约 469 µs，同组逐段 memoryview 约 159 µs。动态变长和跨窗使类型难以复用。NumPy 1.26.0 和 2.4.6 以字典构造 dtype，在字段偏移为 2³¹ 时均报错。窗口只有 32 MiB，离散的目标跨度仍可能超过 2 GiB。还需注意 [NumPy 2.4.6 的赋值实现](https://github.com/numpy/numpy/blob/v2.4.6/numpy/_core/src/multiarray/array_assign_array.c#L140-L147) 按记录数量决定是否释放 GIL。用单条记录承载所有区间，哪怕这一条有 4 MiB，两个线程也只使用约 1 个核。1.26.0 同一组约 1.94 核。普通 uint8 对照均接近 2 个核。

**MPI 的 Python 边界。** 在 [mpi4py 4.1.1 的 Pack/Unpack 源码](https://github.com/mpi4py/mpi4py/blob/4.1.1/src/mpi4py/MPI.src/Datatype.pyx#L543-L594) 中，核心调用未用 with nogil 包裹。两线程各自操作 4 MiB 独立的预触页缓冲，预建类型、每线程 100 次操作，共 5 轮。用线程 CPU 时间之和除以墙钟时间，MPI 的 Unpack 约 1.00 核，Numba、UCX、普通 NumPy 拷贝均约 1.99 核。MPICH 已提供 THREAD_MULTIPLE。16 SU、变长约 256 KiB 的 GET，单拷贝线程到 8 个线程时 MPI 仅从 64.63 变成 62.56 ms，当前实现从 34.24 降到 11.19 ms。这与串行化相符，另有建表和 MPI 内部成本。

**Numba 的首次调用。** 本次使用 CPU `@njit(nogil=True, cache=True)`，在编译后的单个循环里校验每段并复制字节，不开 parallel 线程池。NumPy 已导入后，空缓存进程导入内核模块 169 ms，可写源首次调用 506 ms，只读源首次调用又 187 ms。两个复用磁盘缓存的新进程仍需约 155 ms 导入、289–291 ms 首次调用，同时只读源加载约 3 ms。不能把稳态收益用于冷请求。[缓存与 CPU 特性约束](https://numba.readthedocs.io/en/stable/developer/caching.html) 还会影响多进程部署。环境中 Numba 导入 SciPy 时出现版本提示，SciPy 要求 NumPy ≥1.26.4，本机为 1.26.0。原型没有调用 SciPy API，所测数据校验通过。

## 建议与边界

- 当前公共依赖中，没有找到兼顾任意长度、预分配目的地、低建表成本和多线程性能的 CPU API。保留连续和等步长快速路径。等长乱序考虑 NumPy 行赋值，变长保留现有批量拷贝作为无额外依赖的基线。
- 若愿意承担新依赖，下一步只验证 Numba 编译循环。沿用 TQ 的字节区所有权和拷贝线程池，在一个流区间内完成同步复制。按窗口批量提交，不能在每个 Python 行循环中反复调用 JIT。不要根据本机测试直接引入行宽阈值。
- UCX 的双向 I/O 向量设计值得借鉴。研究用的 ctypes 适配仅适用于此处核对的 Linux x86-64 环境。NIXL 环境有 UCX 不能保证其他 TQ 环境提供相同 ABI，不能依赖动态搜索和加载某个 wheel 内部库。避免把编译依赖引入通用数据路径时，优先保持现状。

## 数据与复现

归档包括 927 次正式 Manager GET、600 次单源 PUT 方向拷贝、6,144 组接收窗口正确性断言和 960 次随机区间对照断言。还包含多线程探针及独立的[首次加载测量](cold.txt)。完整数据在 [runs.csv](runs.csv)、[reverse.csv](reverse.csv)、[mpi.csv](mpi.csv)、[mpi1.csv](mpi1.csv)、[gather.csv](gather.csv)、[gather_mpi.csv](gather_mpi.csv)。[summary.csv](summary.csv) 给出各组中位数、四分位数和 GC，threads*.csv 为 CPU 并发对照。base 为基线，put 为 GET 逐段调用 PUT 拷贝函数，records 为 NumPy 结构化，jit 为 Numba 编译循环，slices 为 Numba 切片赋值。实验覆盖乱序、空行、不同 dtype、只读源、非对齐及多种跨窗口切片。未对真实传输、分布式启动、RSS、CPU 架构或多来源 PUT 做结论。

将本目录复制到独立工作目录，设置 TQ_REPO 指向含上述提交的本地仓库，CPUS 和 PAIR 选择同 NUMA 节点的不同物理核。脚本解压只读源码快照到临时目录，通过内存中的候选函数替换实验类，执行会覆盖同目录 CSV。默认需对应的 TQ 环境和 Numba。mpi4py 与 MPICH 仅用于 MPI 组，在独立临时路径下加载，未安装进 TQ 或系统环境。

```bash
export TQ_REPO=/path/to/TransferQueue CPUS=20-36 PAIR=43-44
bash run.sh basic
# UCX 组仅限匹配系统 UCX 1.20.0 的 Linux x86-64 环境
bash run.sh ucx
# MPI 组在独立的 mpi4py 4.1.1 + MPICH 4.3.2 环境运行，使用 COMM_SELF
bash run.sh mpi
# 三组都结束后汇总
python3 summarize.py
```
