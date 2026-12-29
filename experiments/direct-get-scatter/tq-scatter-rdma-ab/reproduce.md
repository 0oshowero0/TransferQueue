# 复核与复测

## 先复核原始数据

将[实验包](direct-get-data.zip)解压到空目录，在目录内运行以下命令。仅需 Python 标准库，不依赖 Ray、Torch 或 GPU。

```bash
sha256sum --quiet -c SHA256SUMS
python3 collect.py
python3 gc_probe_stats.py
python3 inspect_complete.py --final
python3 make_report.py
```

- `raw/` 按进程、负载和版本保存探测路径、计时、缺页、CPU 秒数和 GC 次数。`logs/` 仅保留核对放置、流量、调度以及相关告警所需的记录，主机地址已替换为示例 IP，进程号已清除，线程号改为顺序编号。两个已知告警只保留逐条类别供计数。
- `calls.csv` 中 `warm=1` 是两次预热。表中 `gc` 是当轮 Reader 进程第 2 代 GC 的次数，`faults` 是进程轻微缺页增量。两者都包括同进程其他线程。计时区间只覆盖 GET，资源计数紧邻但略宽于计时区间。
- `summary.csv` 中 `change_percent` 是两版耗时中位数之比减 1 的百分数，`pair_change_percent` 是逐对变化率的中位数，`candidate_faster_pairs` 表示候选较快的对数。独立进程不计算逐对比值。数据留全，不做截尾。
- `audit.csv` 中 `su_nodes` 顺序为 A 机 NUMA 0、1 / B 机 NUMA 0、1，`reader_copy_threads` 表示每个复制 worker 的 Torch 线程数。网卡计数是全节点累计差，包含 PUT、预热和校验。跨机传输不等同于端到端调用的全部数据。
- `scheduler.csv` 是独立的 MooncakeTE 调度诊断。每段 rep 从 0 重新计数，统计采用 1 到 11，四段顺序为 12、7、7、12 核。`queue` 为进程内主线程与通信等线程调度排队时间之和，毫秒。`busy` 是诊断采样中 CPU 时间超过本轮墙钟时间四分之一的非拷贝线程数。

## 复测前置条件

`scatter.patch` 只含 TQ 本身的更改，可以在 Ascend/TransferQueue 的 `04f7220f7c39bfea9848aa5491940e49db4eb467` 干净目录用 `git apply --check` 检查，再应用到候选副本。两份快照保留 `scripts/` 和 `transfer_queue/`。两版共享完全相同的 Rust Controller 二进制，仅候选有 `transfer_queue/_scatter.abi3.so`。本次使用 release 构建。验证时直接对比编译产物与 `files.sha`，重编译时二进制哈希会随工具链和工作路径变化。

脚本为本轮实验记录，需按环境设置两机地址、虚拟环境、NUMA 拓扑、NIC、端口、可用内存及 CPU 掩码。已将真实地址换成示例 IP。测试进程假设 CPU 0–95 分别代表独立物理核，对应 SMT 兄弟在 96–191，另有少量核预留。两台机器均需具备对应 CPU 拓扑、RDMA 和注册内存条件。测试环境使用 Python 3.12.3、torch 2.15.0、NumPy 2.5.5、Ray 2.60.1、NIXL 1.6.0 和 MooncakeTE。原始测试不修改 CPU、THP 等系统策略。

建议仅在两台空闲的实验节点复测。另建空目录放脚本和两个代码快照 `main/`、`new/`，按自己的构建产物生成清单，在两端执行 `bash setup.sh`。在 A 上执行 `bash cluster.sh head`，在 B 上执行 `bash cluster.sh worker`。确认两节点在线，每次使用空日志目录。仅在 A 上按以下顺序串行执行。

```bash
bash go.sh na1:main:16:full:5 nb1:new:16:full:5 mb1:new:16:full:5 ma1:main:16:full:5
bash second.sh np1:new:2:rinline,rtoken,r16k,cross,d32k,d32p,d256k,r256k,r1m,d1m,r1g:11 mp1:new:2:rinline,rtoken,r16k,cross,d32k,d32p,d256k,r256k,r1m,d1m,r1g:11 nx2:new:16:pair:11 mx2:new:16:pair:11
bash second.sh nl1:new:16:large:5 ml1:new:16:large:5
bash single.sh ns1:new:2:d32p,r64k,d256k,r256k,d1m,r1m,r1g:11 ms1:new:2:d32p,r64k,d256k,r256k,d1m,r1m,r1g:11
bash verify.sh nv2:new:2:d1m,r1m,d256k,rtoken:31 mv2:new:2:d1m,r1m,d256k,rtoken:31
bash gcprobe.sh ng1:new:2:rtoken:41 mg1:new:2:rtoken:41
```

测试结束后只终止本次实验的 Ray 进程，保留 raw 和 logs 供复核。单机附加检查脚本为 `check_guard.py`、`check_windows.py`、`check_concurrent.py`，需在已安装候选扩展的环境中运行。

`check_concurrent.py` 默认模拟正常拷贝线程，交替开启或关闭调用方的 inference_mode。设置 `MIXED=1` 是额外的反例实验，会故意在推理模式先缓存 Torch 行视图，再让普通线程写入。对 main 加 `BASELINE=1` 跳过新类型检查。该反例在两版均触发 Torch 的原地更新限制，不应放进正常的通过数。
