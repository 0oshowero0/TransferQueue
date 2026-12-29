# 单线程 GET 审计

此探针在旧的独立原型上读取真实的 Manager 和 PayloadAssembler。与 `replay.py` 相比，`audit.py` 只包裹了 `OutputColumn.__post_init__` 和 `consume_slice`，在原始计时外读取进程与子线程计数。原始 CSV 中 `ms` 为原 GET 计时，`*.audit.csv` 中 `proc_ms` 包括计数读取的几微秒差额。每次只处理一列，共 512 行，16 个 SU。基线与 Rust 每轮随机顺序，先预热 2 轮，不剔除样本。

- `v-50-1-{fresh,touch}` 为全进程限制至 CPU 50，`v-50-51-1` 允许两个不同物理核。workers=1，intra=1。每种 7 轮。两种 affinity 下，除调度主线程、单个拷贝线程外，其余线程在计时段的 schedstat CPU 使用增量为 0。fresh 保留原始分配；touch 在分配时每 4 KiB 加最后一个字节触碰一次，计入 GET 总耗时。
- `v-50-51-2` 只改 Torch intra 为 2。变长 fresh 时拷贝 worker 的轻微缺页中位数约 16k，进程约 32k，其他线程 CPU 增量约 31 ms，确认确实有其他线程共同触页。Torch 的线程可能短暂忙等，Rust 测试段偶尔也会计入它的 CPU。在单线程实验中没有此现象。
- `v-high-1-fresh`、`v-low-1-fresh` 是诊断实验。glibc 2.36 下只给 high 测试子进程设置 16 MiB 的 x86_rep_movsb_threshold，low 不设置（本机默认 2112 B），每种 11 轮。两者都是 1 worker、intra=1、cpuset 50–51。此设置仅用于定位问题，不建议产品依赖它。
- `copy_ms` 为 16 次 consume_slice 的耗时之和（含当前线程被调度出时的时间）；`copy_minflt` 仅计此线程，`proc_minflt` 为进程总量。user/sys 采用 getrusage，短片段存在核算误差，不能把系统时间差全部视为内核本身的开销。各指标分别取中位数，不能直接相减或相加。

设置 `TQ_REPO` 为含 223057c 的本地 Git 仓库。`RUST_LAB` 默认指向[上一轮原型](../../tq-scatter-gather-review/)，可改为其绝对路径。请在 Linux 上准备 TQ 依赖、Numba 和 Rust 工具链，复制这两轮实验目录并保留相对位置。在本目录运行 `bash reproduce.sh`，提前按机器选择亲和性范围。脚本会覆盖当前目录测试 CSV。仅复核已有数据可运行 `python3 show.py`。
