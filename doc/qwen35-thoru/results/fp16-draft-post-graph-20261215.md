# Thor-U FP16 MTP draft 后半段 Graph — 2026-12-15

相对 C29 `ba567ea5`，正式 **Decode 降低 0.84%**，
Prefill＋Decode 合计降低 0.79%。将 MTP attention
之后的输出投影、MoE、final norm、词表头及 argmax 组合为可复用 Graph。
保留原有数值 kernel、权重、精度、KV 写入、接受判定和输出工作量。

## 正式对照

Thor-U SM101/14 SM，CUDA/驱动 12.8、cuBLASLt 120804；同一启动
`058042cc-3b08-4bd0-8d49-3398ca109b47`，GPU 1530 MHz、CPU 最低 2601 MHz，EMC 未锁频、策略相同。
统一板级租约、40 GiB 大页池。双方各 2 轮预热、5 轮正式测量，先新默认、再 C29，
与 2 warm/3 measured 短测顺序相反。正式计时无 profiler/NVTX、调优或 fallback。

初始 KV 16384＋新增输入 4096＋输出 1024，逻辑容量 21507、物理容量 21632。
激活存储、target/draft KV、卷积状态 FP16，递归状态 FP32；已有 FP8/NVFP4 投影和
其他参数保持原样。MTP 固定 depth 3，target verifier 阶段 Graph、C23 attention
Graph、C26 suffix 流水、C28 K/V-only、C29 bonus 执行资源复用均保留。
`VERIFY_GRAPHS=0` 仅关闭额外一致性自检。

| Native 中位数，ms | C29 prepared chain | 新默认 post Graph |
| --- | ---: | ---: |
| Prefill，新增 4K＋首 token | 630.085 | 629.583 |
| Decode，后续 1023 个间隔 | 9035.666 | 8959.889 |
| 每轮 Prefill＋Decode | 9665.751 | 9589.472 |

Decode 五次范围：基线 9028.271–9040.078 ms，
候选 8951.784–8962.890 ms，无重叠。
合计按每轮两阶段相加后取中位数；排除权重加载、初始 16K 构建和服务层开销。
Prefill 未修改，其变化不计收益；不跨版本相加百分比。
短测 Decode 降低 0.72%，合计降低
0.67%；正式结果使用同一最终源文件及 ELF。

## 选择依据与修改

复用 C29 的真实 NSYS：draft 在同一时钟的 Decode 主机范围中占 18.85%，
332 rounds 内约 179.4 ms 位于已记录 GPU span 之外。这是诊断上限，包含调度、
启动和必要拷贝，不全是可消除开销，也不把重叠 kernel 时间相加。
C30 target head 的准备提前 GPU 执行约 15–19 ms，post-head 全部间隙只有 15.7 ms，
低于门槛，已在源码/时间线阶段关闭，未运行额外 GPU 试验。

C31 保留四个 FC/Q/K/V GEMM 的 prepared 执行，以及全部归一化、RoPE、
缓存追加和动态 attention。post Graph 仅接收 private scratch 中已完成的 attention
输出和 FC hidden；不捕获 bank、row 或位置地址。三个 draft 步骤的 token、hidden
依赖及 proposal/verification 拷贝仍按原顺序执行。

| Post 阶段 | 输入 → 输出 | dtype |
| --- | --- | --- |
| O 投影＋残差 | attention `[1,4096]` → hidden `[1,2048]` | FP16 输入/输出/权重；原 FP32 累加规则 |
| post-attention RMSNorm | hidden `[1,2048]` → normalized `[1,2048]` | FP16 输入/输出，FP32 中间结果 |
| routed/shared MoE＋残差 | normalized `[1,2048]` → hidden `[1,2048]` | 输入/输出及权重 FP16；expert ID I32，路由权重/归约沿用 FP32 |
| final RMSNorm | hidden `[1,2048]` → final hidden `[1,2048]` | FP16 输入/输出，FP32 中间结果 |
| 词表头 | `[1,2048]` → logits `[1,131712]` 或 `[1,248320]` | FP16 激活/输出；NVFP4 codes、E4M3 block scales、FP32 global scale |
| argmax | logits → token `[1]` | logits FP16，token I32；原 tie 规则 |

仅 FP16 激活存储＋FP16 draft KV＋Edge MoE＋`CUDA_GRAPHS=1` 默认选择新路径。
`APXINF_QWEN35_FP16_DRAFT_POST_GRAPH=0` 退回原 prepared chain；其他 dtype 和
未开启 Graph 的路径保持原调度。原 `forward_one` 只拆分为 pre/post 两个函数，
两段运算主体的词法 token 与 C29 逐项一致，另有源文件哈希收据。

private scratch 懒持有一份 4 MiB pre arena，及 full/shortlist 各一份 post Graph
和 4 MiB arena，最多 12 MiB arena；native provider 资源另计。四个 pre GEMM
每次 prepare 遍历真实行一次，复用匹配的 native key，并回收两代未使用绑定。
post 按 device/stream、deterministic policy、权重地址、epsilon 和 shortlist 对象绑定，
保留 norm/weight/private tensor、head 和 Edge workspace 的拥有关系。
首个真实 post 行在准备时执行一次，捕获不重复回放；之后每步一次 Graph replay。
错误后先排空再丢弃部分缓存，保留原错误；Graph 在 scratch 张量之前释放。

## 算子筛选、NSYS 与 NCU

私有探针使用真实权重和合成输入，在两组位置、三组输入、两个 bank 及两种词表
路径上检查完整缓存、hidden、logits、proposal 和 metadata。
计时按真实三步连续 draft，保留前一步到下一步的依赖；基线为原整段 prepared
session，候选为 pre session＋post Graph，没有改用慢 eager 基线。
每组 2 warm/3 measured，交替顺序；64 MiB 全局读写驱逐和输入准备在计时外。
热态/驱逐后均通过预定门槛：shortlist 约 2.8%–3.3%、完整词表约 2.0%–2.3%。
按 320 shortlist rounds＋12 full rounds 折算机会量约 43–51 ms；这是 host wall
筛选估计，不是纯 kernel 时间或模型收益。

配对 node NSYS：同一三步 chain 的 120 个数值 kernel，在名称、完整 XYZ、
寄存器、共享内存及次数上完全相同。候选增加 3 次 GraphLaunch，pre 的直接调用
保留，post 的直接提交合入 Graph。没有新增数值 kernel。

基线单实例 NCU 如下，真实权重、合成输入：

| 实例 | GPU 时间，µs | SM 活跃周期 | MCC GPU read |
| --- | ---: | ---: | ---: |
| FC GEMM | 67.360 | 55.18% | 91.62% |
| M1 dynamic attention MR | 174.816 | 97.05% | 88.22% |
| shortlist prefix head | 626.848 | 99.01% | 88.47% |

SM 活跃周期不是 SM throughput/FLOP 利用率；MCC GPU read 是该实例读带宽，
二者分母不同，也不等于全 Decode 利用率。高读带宽支持减少启动间隙的方向。
本项没有提升 kernel 的运算或带宽能力。

本机 NCU 2025.1.1 逐节点采集候选在首个 Graph cuBLAS GEMM 报 `LaunchFailed`，
普通运行和 NSYS 未复现。整 Graph 必须使用 kernel replay；按此方式采集成功，
得到 45 个 pre 节点和 3 个 post Graph 汇总。三个 Graph 的 SM 活跃周期为
77.00%–78.08%，MCC GPU read 为 73.18%–74.30%。
这些汇总与基线的 application replay 单 kernel 指标口径、粒度和插桩开销不同，
不能直接比较百分比或时长，也不作为新路径变慢/变快的证明。
逐节点采集失败的具体驱动/工具根因未定位，失败记录保留。

真实完整 Decode 的 graph 级 NSYS：基线可见 48530 个 kernel，新路径可见
23750 个，差值 24780 个与被 Graph
隐藏的 post 节点在名称、完整 XYZ、资源和次数上完全匹配。
**这些计算仍然执行，不能将可见数量下降解释为减少计算。**
两种词表各有首个真实 post 行直接准备；后续 959 个 shortlist 行和 35 个 full 行
使用 Graph，共 994 次。总 GraphLaunch API 由 16932 增至 17926，NVTX 阶段计数相同。
Graph 事件可能缺少关联，不由 GPU Graph 事件总数推断内部等价。

## 精度、生命周期与复现

维护的忽略 GPU 测试 `fp16_draft_post_graph_banks_rebind_retry` 通过：12 组变化
case×两个 bank，全部物理 K/V、hidden、logits、proposal 逐位一致；有限性、
未写区域 poison、输入/完整 MTP 权重只读、metadata 均通过。
另覆盖 FC/post-norm 重新绑定、排队投影后的 key-norm 错误及恢复、同一 Graph 的
热词表块/remap 更新，以及释放后重建。18 项 target/draft 状态协议的整条 JSON
和发布 KV/GDN/快照摘要等于 C29；GDN oracle 是同轮 GPU checkpoint 的独立
CPU 切片，不是独立 GDN 数学实现。

正式 14 次与短测 10 次的完整 1024 token ID 数组、全部 MTP 字段一致。
仍为 332 rounds、996 proposals、1328 verified rows、692 accepted、162 bonus。
146 个 native 对象与 C26 原缓存逐字节一致，GEMM/attention namespace、131 个模型
和 74 个协议配方文件原字节不变，没有调优、fallback、重标或复制检查点。
最终 ELF SHA256：`e8310f5283955b5b2450272e932c840633a099ca21b14ceb2dad918eec7d7318`。
使用源文件/ELF 哈希确认构建，不采用 driver 的历史 `source_revision`。

沿用 [C29 的资源策略和模型参数](fp16-bonus-session-20261215.md)，候选 ELF 换成
`qwen36_fp16_profile_c31_final`，取消 `APXINF_QWEN35_FP16_DRAFT_POST_GRAPH`；
对照使用 C29 ELF，独立进程设置该变量为 `0`。其他 C28/C29 默认开关保持未设置。
完整命令、逐轮数值、token/MTP 数组、原始文件 SHA256 及资源记录见
[结构化证据](fp16-draft-post-graph-20261215.json)。12 份 NSYS/NCU/SQLite/CSV
已取回校验；全部重任务的频率、大页池恢复，无遗留 CUDA owner 或清理错误。
原始证据保留至 2027-01-14。

正式结果只覆盖当前冻结文本场景。完整上下文/提示矩阵、最终合并
2 warm/10 measured 矩阵和独立模型质量评估尚未包含；未合入 C27/C30 候选。
