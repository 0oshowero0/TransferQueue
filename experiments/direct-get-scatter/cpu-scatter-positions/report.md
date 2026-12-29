# TQ Direct GET 能用整数索引替代逐行 Tensor 视图吗？

**等长乱序列可以。** 目标行号已经在 Manager 里，完整行可用一次 `index_copy_` 或 NumPy 索引赋值写入。多行小张量收益明显，大行时选择哪个拷贝算子更重要。**变长列也可以只存整数偏移，但现有的行索引算子无法直接消费任意长度的区间。** 重用 PUT 的逐段拷贝会让一部分并发负载变慢。

本次只在本机的独立脚本中替换 Scatter，基线取自 [TransferQueue 223057c](https://github.com/Ascend/TransferQueue/tree/223057c)。文中时间均为 CPU 回放，不能当作跨机 GET 加速比。

## 现有实现如何工作

[Manager](https://github.com/Ascend/TransferQueue/blob/223057c/transfer_queue/storage/managers/simple_storage_manager.py#L214-L231) 在按 SU 路由时，已计算每个返回行在最终 batch 里的 `positions`。相同请求的多列共享这组位置。这是输出行号，和原始数据的 global index 不同。只要路由后的行号规律，原始下标有空洞也可以走快速路径。

[Codec 绑定目标](https://github.com/Ascend/TransferQueue/blob/223057c/transfer_queue/storage/payload_transfer/codec.py#L414-L474) 时，先匹配 dtype、shape、位置和字节数。随后有三种情况。

| 输出布局 | 现有写法 | 需要逐行视图吗 |
|---|---|---|
| 连续，含变长行连续 | 直接写一段连续内存 | 否 |
| 等长且正向等步长，如 0、16、32 | 一张二维步长视图 | 否 |
| 其余可直写布局，含不规则等长和非连续变长 | `_ScatterSpan` | 是 |

[OutputColumn.byte_rows](https://github.com/Ascend/TransferQueue/blob/223057c/transfer_queue/storage/payload_transfer/direct_get.py#L63-L76) 对需要 Scatter 的列最多执行一次 `split`。16 个 SU 用的是同一批视图。8,192 行 × 4 列全命中 Scatter 时，创建 32,768 个输出行视图，数据本体仍然只有一份。每个 SU 再取出属于自己的视图，记录非空行在输入字节流中的累计终点。

[每个接收窗口](https://github.com/Ascend/TransferQueue/blob/223057c/transfer_queue/storage/payload_transfer/codec.py#L152-L191) 先二分找到起点，Python 循环收集本次的 `sizes` 和 `out_views`。整行复用已有视图，跨窗口残片才额外切片。多行通过 `torch.split_with_sizes_copy(..., out=out_views)` 复制，单行直接拷贝。这个接口要求每段对应一个目标 Tensor。它能批量提交，但 [PyTorch 2.9.1 的 CPU 实现](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/TensorShape.cpp#L4900-L4945) 仍会切分源并逐段复制。

[PUT 的 PayloadPlan](https://github.com/Ascend/TransferQueue/blob/223057c/transfer_queue/storage/payload_transfer/codec.py#L235-L286) 则把来源编号、来源偏移、流中累计终点分别存成整数列表。它减少了逐段持有的对象，实际写窗口时仍然逐段操作。GET 每个列目标只有一个缓冲区，变长时只要目标起点和流中累计终点即可。**精简索引和加快拷贝是两个可以分开验证的问题。**

## 等长列的实现选择

假设同一个 SU 的三行依次是 A、B、C，目标为第 0、3、7 行。把原始数据看成矩阵，每行宽度一致。完整行可以直接用下列两种方式之一写入。

```python
# 返回顺序 A, B, C 对应本地 batch 的行号
ids = np.asarray([0, 3, 7], dtype=np.intp)
out = column.buffer.reshape(-1, row_bytes)
src = np.frombuffer(raw, np.uint8, count=3 * row_bytes, offset=src_off).reshape(3, row_bytes)

# NumPy 直接接受只读源
out[ids] = src

# 或者在源可写时，用 Torch 做整行索引拷贝
torch.from_numpy(out).index_copy_(0, torch.from_numpy(ids), torch.from_numpy(src))
```

只需保存行宽和输出行号。窗口相对列的偏移除以行宽得到起始行和行内偏移。头尾至多两个残片按字节写，中间所有整行一次提交。上例仅展示完整行。不能写成 `np.copyto(out[ids], src)`，因为高级索引读取得到临时数组。[NumPy 索引赋值说明](https://numpy.org/doc/1.26/user/basics.indexing.html#assigning-values-to-indexed-arrays)

[Torch index_copy_](https://docs.pytorch.org/docs/2.9/generated/torch.Tensor.index_copy_.html) 需要非索引维形状一致和无歧义的目标行。[CPU 内核](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cpu/IndexKernel.cpp#L255-L316) 对元素执行索引写入，不能假定它会为每行调用一次大块 memcpy。实验分别测试了原始 uint8 和满足对齐时用 int64 视图搬同一批字节。后者不做数值转换，索引本身两组都用 64 位。只读源沿用当前一次 bytearray 暂存的做法。NumPy 方案直接使用已有字节区，既不用处理类型对齐，也不用改动 inference_mode。

### 等长乱序实测

下表是同一负载内随机交替运行各实现的中位数，单位 ms。每行均为 16 SU，1 GiB 两组各 5 轮，其余各 9 轮。横线表示未测。

| 行数 × 列数 | 每格 | 总量 | 当前 | Torch uint8 | Torch 按 8 字节搬运 | NumPy 行赋值 |
|---|---:|---:|---:|---:|---:|---:|
| 512 × 4 | 256 B | 512 KiB，内联 | 9.20 | 8.49 | 9.81 | 4.98 |
| 64 × 4 | 4 KiB | 1 MiB，内联 | 4.94 | 7.19 | 8.65 | 3.80 |
| 8,192 × 4 | 1 KiB | 32 MiB | 74.93 | 28.18 | 29.73 | 27.54 |
| 65,536 × 1 | 4 KiB | 256 MiB | 395.76 | 244.78 | 270.32 | 240.35 |
| 65,536 × 1 | 16 KiB | 1 GiB | 424.56 | — | 273.46 | 285.10 |
| 262,144 × 1 | 4 KiB | 1 GiB | 1,610.17 | — | 1,007.11 | 921.87 |

8,192 × 4 的新进程复测中，当前为 73.26 ms，NumPy 为 26.84 ms。原始 9 轮中两者均有 2 次全量 GC，说明这组提速不能只用减少全量 GC 解释。1 GiB、每行 4 KiB 的 5 轮中，当前共触发 23 次全量 GC，NumPy 13 次，Torch 17 次。GC 与线程调度共同影响结果，未做因果分摊。

### 固定总量，单独看行宽

固定 128 MiB、1 列、16 SU，各 7 轮。每格为两个独立进程的中位数，单位 ms。第一轮按行宽递增，第二轮递减，同一行宽内逐轮随机选择执行顺序。固定总量意味着行越宽，行数越少。

| 每行 | 当前 | NumPy | Torch 按 8 字节搬运 |
|---:|---:|---:|---:|
| 8 KiB | 67.32 / 65.52 | 41.76 / 40.69 | 39.29 / 37.98 |
| 16 KiB | 36.70 / 35.80 | 25.88 / 25.22 | 23.89 / 28.72 |
| 32 KiB | 23.60 / 24.48 | 18.60 / 18.10 | 16.72 / 16.74 |
| 64 KiB | 15.44 / 15.73 | 15.17 / 14.85 | 13.15 / 12.64 |
| 128 KiB | 11.93 / 12.20 | 13.35 / 13.38 | 11.02 / 11.37 |
| 256 KiB | 10.43 / 10.41 | 12.42 / 12.33 | 10.52 / 10.50 |
| 512 KiB | 9.62 / 9.66 | 11.83 / 12.09 | 10.17 / 9.96 |
| 1 MiB | 9.20 / 9.06 | 11.73 / 11.60 | 9.92 / 9.69 |

这台机器上，NumPy 的相对优势在每行 64 KiB 左右基本消失。8 KiB 的一部分轮次耗时较长，详见 summary.csv 的上下四分位数。不能据此确定跨机器统一阈值。这里的行宽和 `copy_bytes_into` 选择单段拷贝工具时的 64 KiB 是两个独立问题。

### 行视图本身花多少时间

单独做预触页、串行处理 16 份回复的分阶段实验，不包含 Manager、输出空间申请及最终封装。每列用当前实现，单位 ms。各阶段独立取中位数，不能直接相加还原并发耗时。

| 单列 | 建视图 | 绑定和校验 | 拷贝阶段 | 释放列元数据 | 合计含清理 |
|---|---:|---:|---:|---:|---:|
| 8,192 行 × 1 KiB | 5.62 | 2.75 | 12.34 | 1.41 | 22.28 |
| 65,536 行 × 4 KiB | 133.56 | 27.95 | 195.50 | 12.05 | 367.65 |
| 512 行 × 256 KiB | 0.69 | 0.35 | 11.50 | 0.19 | 12.72 |

行数少、每行很大时，省去视图的空间有限，任何拷贝带宽损失都容易覆盖这部分收益。

## 变长列为什么难以照搬

例如三行在接收窗口里的长度依次为 2、4、1 个 token。只记录目标行号时，`index_copy_` 无从知道每次写多少。按 token 编号可以还原目的地，但三个索引就会变为七个。对于只改变前导维的列，单个 token 的字节数为 `prod(tail_shape) * dtype.itemsize`。

| 逻辑行 | 每个前导元素 | 32 MiB 数据所需 int64 索引 |
|---|---:|---:|
| [L]，float16 | 2 B | 128 MiB |
| [L]，int32 | 4 B | 64 MiB |
| [L, 48, 8]，int32 | 1,536 B | 约 171 KiB |

这里只算最终索引。原型在绑定时按一个 SU 的整列展开，还会有构造临时数组和多路并发的额外开销。按窗口展开可以缩小峰值，仍然要付出相同量级的索引读写。换用 `scatter_` 或 `index_put_` 也需要先给出可索引的规则单元。

另一个选择是像 PUT 一样只登记非空行的 `dst_starts` 与 `src_ends`。跳过空行，按累计终点二分定位窗口的第一段，每段调用一次 [copy_bytes_into](https://github.com/Ascend/TransferQueue/blob/223057c/transfer_queue/utils/serial_utils.py#L70-L107)。每行仅有两个整数，无需整列 Tensor 视图，但 Python 循环仍在，拷贝并行度也发生了变化。

| 变长行，16 SU | 当前 ms | 两列整数 + PUT 拷贝函数 ms |
|---|---:|---:|
| 512 × 4，约 256 B | 10.55 | 6.30 |
| 8,192 × 4，约 1 KiB | 130.95 | 86.46 |
| 8,192 × 1，约 16 KiB | 42.58 | 91.78 |
| 512 × 1，约 256 KiB | 11.76 | 14.59 |

以上对比来自 put.csv，各 9 轮，均为 GET 回放。独立的 token 索引实验中，约 1 KiB 的 int32 变长列从 169.77 ms 降到 Torch 76.58 ms、NumPy 75.34 ms，而约 16 KiB 的变长列从 46.13 ms 升到 NumPy 161.24 ms。不同实验组有不同的 GC 与调度状态，只在同组内比较。也不能据此把差异全部归因于 GIL。

## 建议的最小改法

1. 保留连续、正向等步长、空列和 schema 不匹配时的现有处理。对于不规则的等长列，把已有的输出行号直接交给拷贝函数。记录 `buffer`、`row_bytes` 和 `positions` 即可，等长行连累计终点表都不需要。
2. 优先考虑 NumPy 行赋值，原始字节区已经由 NumPy 持有。让整行和现有二维步长拷贝共用头尾残片处理，避免第二套窗口循环。按路由请求共享整数行号有机会减少多列重复转换，但这里实测已包含每列各自建索引的成本。
3. 如果优先保持简单，先用只读内联等长乱序作为验证范围，天然免去额外 bytearray。若目标是 1 GiB 小行负载，则还须覆盖可写窗口。在目标机器上复核大行回退后，再决定是否值得为等长小行保留一个额外分支。避免直接把这台机器的 64 KiB 写成常量。
4. 变长非连续列保留现有批量拷贝。它仍需 `byte_rows`，因此第一步不能删除整个缓存和锁。若要进一步优化，优先验证按行偏移能否在并发下持续提高带宽。当前证据不支持把逐段 Python 拷贝统一推广到所有变长列。

需要守住的约束包括同一输出位置只有一个写入方，重复读取相同源键时按不同输出位置处理，`kv_link` 仍由组首写入并在最后广播。拷贝完成后才能归还接收窗口，不能持有窗口的跨调用视图。工作线程只包装字节区，最终 Tensor 仍由调用方创建。生产实现还需覆盖局部 SU 回退、重试、`inference_mode`、广播、真实传输的并发和内存峰值。独立原型没有替代这些集成回归。

## 方法与复现

- 本机 Intel Xeon Platinum 8582C，Linux，Python 3.11.2，Torch 2.9.1，NumPy 1.26.0。GC 开启，THP 为 never。Manager 和 8 个拷贝线程限制在 NUMA 0 的 CPU 20–36，每个线程 Torch 线程数设为 2。串行阶段另用 CPU 80、81。未修改系统配置。
- 实际调用 `AsyncSimpleStorageManager.get_data`，只替换单 SU 传输函数和候选 Scatter。输入按固定随机顺序路由，预先生成每个 SU 的字节流和解码后的元数据。每个 SU 至多 160 KiB 用只读缓冲区，其余用可写缓冲区按 32 MiB 切片。模拟 16 SU，跨窗口专项 dcross、rcross 为 2 SU。
- 计时覆盖路由、输出分配、绑定和校验、索引建立、线程调度、拷贝及最终 TensorDict 组装。排除返回后用户释放结果、SU 处理、网络、Controller、信令解码、Ray 和真实 RDMA 进度。所有候选在计时前校验完整值、类型和 offsets。
- 共 1,953 次正式 Manager 调用。每项预热 1–3 轮，正式 5–13 轮，保留所有轮次。另有 [148 次串行阶段计时](breakdown.csv)和 [9,216 个组合校验](boundaries.txt)，覆盖 9 种实现、四种 dtype、不规则和逆序位置、变长空行、只读源、非对齐前缀、任意窗口分割及未写区域哨兵。
- 将本目录复制到独立工作目录，安装对应的 TQ 依赖，指定本地含上述提交的仓库。示意命令为 `TQ_REPO=/path/to/TransferQueue CPUS=20-36 PROFILE_CPUS=80,81 bash run.sh`。根据机器拓扑调整 CPU 列表。脚本从 Git 提取快照到临时目录，不修改原仓库。复跑会在当前目录重新生成 CSV，请保留原始副本。
- [summary.csv](summary.csv) 按运行组、负载和候选实现汇总。sweep、reverse、many、gib 为主实验和补测，width1、width2 为行宽扫描，put、jagged、void 为额外的拷贝对照，breakdown 为串行计时。main_over_candidate 大于 1 表示该候选更快。
- base 为当前实现，torch8、torch64 为两种搬运宽度的 `index_copy_`，np 为行赋值，mv、slice 为逐段 memoryview 和 NumPy 切片，put 复用 PUT 的拷贝函数，void 为 NumPy 固定宽记录赋值，window 只在正确性校验中使用。
