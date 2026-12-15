# Thor-U FP16 bonus 投影执行资源复用 — 2026-12-15

相对已接受的 C28 `5b365bb1` K/V-only 默认路径，正式 **Decode 降低 1.05%**，
Prefill＋Decode 合计降低 0.97%。这次复用原有三个
FC/K/V GEMM 的执行资源，减少 CPU 准备和同步；没有修改数值 kernel 或权重量化。

## 正式对照

Thor-U SM101、14 SM，CUDA/驱动 12.8、cuBLASLt 120804，同一启动
`058042cc-3b08-4bd0-8d49-3398ca109b47`。GPU 1530 MHz、CPU 最低 2601 MHz，EMC 未锁频、
策略相同；40 GiB 大页池、统一板级租约。每侧 2 轮预热、5 轮测量，先新默认、
再 C28 eager 基线，与短测顺序相反。正式计时关闭 NVTX/profiler、禁止调优和 fallback。

场景为初始 KV 16384＋新增输入 4096＋输出 1024，逻辑容量 21507、物理容量
21632。激活存储、target/draft KV 和卷积状态 FP16，递归状态 FP32；检查点已有
FP8/NVFP4 投影和其他参数原样保留。MTP depth 3、全局及 verifier 阶段 Graph 开启，
C23 完整 attention Graph、C26 suffix 流水、C28 K/V-only 默认均保留。
`VERIFY_GRAPHS=0` 仅关闭额外 decoder 一致性检查。

| Native 中位数，ms | C28 K/V-only eager | 新默认 session |
| --- | ---: | ---: |
| Prefill，新增 4K＋首 token | 630.910 | 632.876 |
| Decode，后续 1023 个间隔 | 9135.661 | 9039.984 |
| 每轮 Prefill＋Decode | 9767.322 | 9672.823 |

Decode 五次范围：基线 9132.833–9141.440 ms，
候选 9036.616–9043.330 ms。
合计由每轮两阶段相加后取中位数；排除权重加载、初始 16K 构建和服务层开销。
Prefill 未修改，其变化不计收益。不跨版本累加收益百分比。
同一最终 ELF 的 2 warm/3 measured 短测，Decode 降低
1.25%，合计降低 1.13%。

## 修改及边界

完整接受 draft 并产生 bonus 时，既有 K/V-only 分支需要三个 GEMM、归一化、RoPE
和缓存追加。此前每次建立、销毁 GEMM 执行资源，并在边界多次同步。
现在仅对 FP16 激活存储＋FP16 draft KV＋K/V-only 物化，默认复用既有
`MtpMaterializeSession`：一个私有 scratch、一份懒分配的 4 MiB workspace、三个
固定地址的 FC/K/V 执行对象。首个真实行 prepare 并执行一次，后续 run；不重复计算首行。

A/output 属于非变长 scratch。device、stream、deterministic policy 和权重地址变化
使绑定失效。bank、cache row、token、位置和 hidden 每次仍使用当前值；bank/row
不进入缓存的 GEMM 绑定。发布前同步、错误排空和 prepared 失效规则保持原样。
输入/输出 shape 与 dtype 沿用 [C28 的步骤表](fp16-bonus-kv-only-20261215.md)。

模型构造前设置 `APXINF_QWEN35_MTP_MATERIALIZE_SESSION=0` 退回 eager；
未设置时启用本项 FP16 默认。FP8 仍只在显式 `1` 时启用原有 session，完整 FP16
物化与 BF16 存储不进入本项新默认。没有新增环境开关、Graph 捕获或数值 kernel。

## NSYS / NCU

私有探针使用真实检查点权重、合成 FP16 hidden/token/位置及两个物理 cache bank。
2 位置×3 输入×热态/64 MiB 全局读写驱逐后，共 12 组 2 warm/3 measured：
单行含同步的 host wall 约 0.66–0.76 ms → 0.10–0.20 ms。
此处包含 native 准备、启动和同步，不是纯 kernel 时间，也不作为模型收益。

配对单行 NSYS 的 kernel 名称、完整 XYZ、寄存器、共享内存及次数完全相同，均为
9 个 kernel。warm helper 每行 properties 查询 9→0、device synchronize 3→0、
stream synchronize 7→1；仍保留发布同步。

| NCU 保留的 FC 实例 | C28 eager | session |
| --- | ---: | ---: |
| GPU 时间，µs | 67.424 | 67.456 |
| SM 活跃周期 | 55.50% | 55.35% |
| MCC GPU read | 91.51% | 91.50% |

FC grid `[8,1,1]`、block `[256,1,1]` 相同。计算与带宽指标基本不变，
收益来自执行组织。SM 活跃周期不是 SM throughput/FLOP 利用率；MCC GPU read
是该实例的读带宽指标，不是全阶段利用率，两者不相加。

真实完整 Decode 配对 NSYS：两侧可见数值 kernel 均为 **48530** 个，
名称、完整 XYZ、资源和次数逐项一致；GraphLaunch API 均为
16932 次，NVTX 阶段计数相同。
commit 阶段 API 如下；该采集包含首行冷 prepare 和 workspace 分配，
不能直接按 warm helper 每行次数相乘。

| 真实 Decode commit 范围 API | C28 eager | 新默认 |
| --- | ---: | ---: |
| device properties 查询 | 1458 | 9 |
| device synchronize | 486 | 0 |
| stream synchronize | 1466 | 494 |

Graph 级采集隐藏内部节点且可能缺少关联，不从 Graph 事件总数推断内部完全等价；
原生对象身份、精确可见调用以及完整模型输出分别核验。profiler 墙钟不作正式收益，
不将重叠 kernel 耗时相加作为关键路径占比。

## 精度、生命周期及证据

维护的忽略 GPU 测试 `fp16_bonus_session_banks_rebind_and_retry` 通过：
六组变化输入×两个 bank 共享同一缓存 scratch，完整物理 K/V 缓存逐位等于
C28 eager；有限性、未覆盖区域 poison、输入只读和元数据均通过。
权重重新绑定、投影排队后的错误/有效重试、完整物化域排除以及释放后重建均通过。
18 项 target/draft 状态协议的整条 JSON、发布 KV/GDN/快照摘要与 C28 一致。
GDN oracle 是独立 CPU 切片同轮 GPU checkpoint，不声称独立验证 GDN 数学。

正式 14 次、短测 10 次的完整 1024 token ID 数组和全部 MTP 字段一致。
每次仍为 332 rounds、996 proposals、1328 verified rows、692 accepted、162 bonus。
冻结 131 个模型和 74 个协议配方文件逐字节不变，无调优/fallback/重标。
146 个 native 对象与 C26 缓存一致（144 推理链接、2 架构检查），GEMM/attention
namespace 不变，复用既有缓存，不复制检查点或重复构建 CUDA 全集。

最终 ELF SHA256：`472b4c525210907afa48c92a6db086e22beaed4c5511901b4a1cb313a5cdf28e`。
源文件哈希见结构化结果；driver 历史 `source_revision` 不代表当前构建。
12 份原始 NSYS/NCU/SQLite/CSV 已取回并核对大小与 SHA256。
全部重任务结束后频率、大页池恢复，CUDA owners 和 cleanup errors 为空。

## 复现及限制

沿用 [C28 的模型命令和板级资源策略](fp16-bonus-kv-only-20261215.md)，
ELF 换成 `qwen36_fp16_profile_c29_final`，保持 K/V-only 开关未设置。
候选取消 `APXINF_QWEN35_MTP_MATERIALIZE_SESSION`，对照在独立进程设置为 `0`。
原始每侧命令、逐轮值、完整 token/MTP、source/ELF/native/配方哈希和资源记录见
[结构化证据](fp16-bonus-session-20261215.json)。原始证据保留至 2027-01-14。

本项只验收一个冻结文本场景。完整上下文/提示矩阵、最终合并 2 warm/10 measured
矩阵以及独立模型质量评估尚未包含；没有合入已否决的 C27 位置缓存。
