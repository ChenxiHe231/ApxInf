# Thor-U FP16 完整 attention Graph — 2026-12-15

相对 `4a37f507`，将固定四行文本 attention 的前处理、KV 追加、MR 和
输出投影放入同一个可复用 Graph。16K 初始 KV＋新增 4K＋输出 1024 token
的正式对照中，**Decode 时延降低 1.56%，Prefill＋Decode 合计降低 1.46%**。
全部输出 token、MTP 工作量及受影响状态协议检查一致。

## 正式模型结果

同一次 Thor-U 启动 `058042cc-3b08-4bd0-8d49-3398ca109b47`，同一资源租约，
两侧分别 2 轮预热、5 轮测量。SM101/14 SM，CUDA/驱动 12.8，cuBLASLt
120804；GPU 1530 MHz、CPU 最低/最高频率 2601 MHz，EMC 未锁频且策略相同。
40 GiB 大页池，固定配方，禁止调优和 fallback。正式计时关闭 NVTX/profiler。

两侧均为 FP16 激活、target/draft KV 和卷积状态，FP32 递归状态；
FP8/NVFP4 权重和有效配方不变。CUDA Graph 开启、外层 verify Graph 关闭、
MTP 固定 depth 3；本次单独启用的是 backend 内的完整 attention Graph。

| 原生模型中位数 | C22 基线 | 完整 attention Graph |
| --- | ---: | ---: |
| Prefill，包含首 token（ms） | 654.386 | 655.547 |
| Decode，后续 1023 个间隔（ms） | 9539.096 | 9389.917 |
| 每轮 Prefill＋Decode（ms） | 10192.324 | 10043.754 |
| TPOT（ms） | 9.324630 | 9.178805 |

候选 Decode 的 5 次结果为 9377.991–9394.052 ms，全部低于基线
9536.387–9544.930 ms；合计区间分别为 10033.355–10052.323 ms 和
10190.773–10203.673 ms。合计中位数先对每轮两阶段求和，再取中位数。
排除权重加载、初始 16K 构建和服务层开销。

先前独立进程的 2 轮预热/3 轮测量筛选为 Decode 降低 0.64%、合计降低
0.58%，方向一致、幅度不同；保留两组原始数据，不将某次百分比视为跨运行
常数。正式收益采用上表，不将 Prefill 的观测变化归因为此 Decode 优化，
也不跨版本累加百分比。这是一个冻结输入场景，不代表完整矩阵或任务质量评测。

## 瓶颈和实现

已有时间线中 3320 次四行 attention 的内部区间合计约 1363.82 ms，
计算/拷贝并集约 1266.39 ms、内部空隙约 97.43 ms。该诊断不包含阶段首个
kernel 之前的全部 host 工作，不能当作模型关键路径的严格上限。
仅两个 MR kernel 间的空隙约 8.74 ms，所以本次捕获完整阶段。

| 步骤 | 输入/输出 shape | Dtype |
| --- | --- | --- |
| 输入量化及现有 Q/K/V 投影 | `[4,2048]` → Q/G `[4,8192]`、K/V 各 `[4,512]` | FP16 → E4M3 投影输入；E4M3 权重；FP16 输出 |
| Split、head norm、RoPE | Q/G `[4,16,256]`、K/V `[4,2,256]` | FP16；positions I32 `[4]` |
| KV 追加＋设备元数据 | K/V → cache `[21632,2,256]`；`[valid,start]` | FP16 原样复制；I32 `[2]`，8 bytes |
| MR scan/reduce＋gate | Q/G＋有效 KV → `[4,16,256]` | FP16 I/O；F32 partial max/sum `[64,169]`、output `[64,169,256]` |
| 现有量化及输出投影 | `[4,4096]` → `[4,2048]` | FP16 → E4M3 投影输入；E4M3 权重；FP16 输出 |

模型逻辑容量 21507，128-row blocked 物理容量 21632。追加 kernel 从稳定的
设备 positions 读取起点，同时写入两份 KV 和整数元数据。MR 根据这些元数据
选择有效分块，保留原来的浮点运算和归约顺序；没有增加 KV/权重量化或修改
GDN、GEMM、MoE 的数学过程。原 Q1 host-mapped 元数据接口保留原合同。

模型只对持久文本 M4 绑定使用新路径，native 准备阶段限制在已验证的
SM101/14 SM。每层保留提交态/影子态两个物理缓存库的 Graph，以 12 个
不暴露指针的设备地址身份识别绑定；Graph 持有全部绑定，替换旧请求绑定前
同步，销毁 Graph 后才释放存储。positions 更新在 Graph 外按原顺序执行；
每次 replay 内先写元数据，再消费它，无 CPU host-mapped 更新竞态。
临时 prefix、图像、普通 scalar、其他行数和未选择的设备继续原路径。

`APXINF_QWEN35_CUDA_GRAPHS=1` 时默认准备新路径；
`APXINF_QWEN35_FP16_ATTENTION_GRAPH=0` 可关闭。设置全局 Graph 为 0 或
不设置它时，不因此自动开启新 Graph。

## 算子与硬件指标

实际公开 L3 接口的完整阶段原生短测，2 轮预热、3 轮测量：

| 有效 KV | 缓存 | 原路径（µs） | 新路径（µs） |
| --- | --- | ---: | ---: |
| 20484 | 热态 | 418.016 | 394.372 |
| 20484 | 驱逐后 | 430.712 | 405.364 |
| 21504 | 热态 | 420.444 | 396.976 |
| 21504 | 驱逐后 | 433.436 | 407.880 |

四种情况均通过预先冻结的 ≥5% 且按 3320 次计 ≥50 ms 机会量门槛。
它们是完整 CUDA event 区间，包含 launch 供给空隙，不是纯 kernel 时间。

配对 node-level NSYS 的 16 个完整阶段，忙碌并集为 6.141856→6.208768 ms，
内部空隙为 0.529856→0.151264 ms；176 次 kernel＋32 次 D2D copy 变为
192 次 kernel，新增 16 次追加/元数据 kernel 替代拷贝。MR scan 保持
93 registers/thread、75392-byte shared memory；固定容量 grid 从 81×2
增至 85×2，无效分块提前返回。元数据有少量开销，主要节省来自空隙减少。

实际接口的 NCU application-range 覆盖 16 次完整阶段及其 Graph/API 空隙：

| 范围指标 | 原路径 | 新路径 |
| --- | ---: | ---: |
| SM throughput（% sustained peak elapsed） | 20.11 | 44.92 |
| MCC GPU read throughput（% sustained peak elapsed） | 25.87 | 57.70 |
| MCC GPU write throughput（% sustained peak elapsed） | 2.09 | 4.64 |
| 动态指令数 | 271321088 | 271670352 |
| L2 hit rate（%） | 12.62 | 12.57 |

这些百分比不是单个 kernel 的 FLOP/带宽利用率。NCU 插桩范围时长
15.745→7.061 ms 放大了 host launch 的影响，不能用于宣称模型加速；
正式模型结果来自独立原生计时。

完整 Decode 的实际 Graph-level NSYS 核实：3320 次完整 M4 attention
移入 Graph，36520 次原 eager kernel launch 和 6640 次 async memcpy
从该路径消失；Graph launch API 13612→16932。其余 52742 次可见 kernel、
34 种完整 XYZ/寄存器/共享内存配置和次数完全一致；MTP NVTX 阶段各 332 次。
GPU Graph 事件为 13609→16925，比简单加 3320 少四条，来源未确定；
不声称该计数证明隐藏节点逐一等价。内部节点由实际公开接口的 node-level
采集、相同 native 对象以及数值/模型检查共同验证。

## 验收与复现

实际公开接口通过 19 个有效长度及 split 边界的输出、partials、完整 KV
逐位对照，覆盖变化输入/位置、只读性、非有限 inactive partials 和绑定释放
后的 Graph replay；原 Q1 元数据与 redzone 回归通过。新增独立 CPU oracle
还覆盖 12 个最短、tile、8K 和物理末行位置：Q=0、追加后的所有有效 V=1/4，
无 gate 时输出必须恰为 FP16 1/4，追加前故意破坏目标 V 行，验证写入和
大量无效分块不会污染结果。

Target/draft 的 18 个原始状态协议（各 9 个）通过，覆盖部分接受、提交、
快照、恢复、尾部和缓存库交换。它是存储/协议检查，包含 GPU checkpoint
的 CPU 独立切片，未声称独立验证 GDN 数学。最终默认版本仅改变 host
启用谓词，复用该已启用实现的协议结果；所有 native 对象保持一致。
正式两侧全部 14 次生成的 1024 个完整 token ID 数组及每个 MTP 字段一致：
332 rounds、996 proposals、1328 verified rows、692 committed accepted tokens。
未放宽精度阈值。

144 个 inference native 对象中，141 个与 C22 字节一致；两个 attention
对象改变，suffix FMHA 因公共头依赖重编译，但两个 GPU 函数的指令和控制字
与基线一致。GEMM/attention namespace 与 131/74 文件的配方库均不变，
没有重调优或跨 namespace 重命名。额外边界测试只增加测试文件，没有改变
模型/native 源码或产物，不触发模型重测。

最终 ELF SHA256：
`25682999931b760d972e0bd77374ff8ea0a574620e52b487ce606a0bb314dd83`。
driver SHA256：`46b7ec05221d5fe1a319ce1fcb56928d6f8ba7824005b7302638274219f00d42`。
采用 receipt 的源文件哈希/ELF 身份；driver 打印的历史 `source_revision`
不代表实际构建版本。在同一板级租约、频率和池策略下复现：

```bash
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export LD_LIBRARY_PATH=/opt/data/users/ChenxiHe231/work/qwen36-fp16-16k4k1k-profile/run-20261211/lib:/usr/local/cuda/lib64
export APXINF_QWEN35_CUDA_GRAPHS=1 APXINF_QWEN35_VERIFY_GRAPHS=0
export APXINF_QWEN35_MTP_FIXED_DEPTH=3 APXINF_REQUIRE_RECIPES=1 APXINF_NVTX=0
export APXINF_FP16_FUSED_PREPARE=0
export APXINF_FP16_FUSED_RECIPES=/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/recipes-c17-fixed-model
unset APXINF_QWEN35_FP16_ATTENTION_GRAPH
/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/ram-build/bin/qwen36_fp16_profile_c23_final \
  /opt/data/models/Qwen3.6-35B-A3B-NVFP4 \
  --qwen35-activation-storage fp16 --qwen35-kv-cache fp16 \
  --qwen35-draft-kv-cache fp16 --qwen35-moe-activation nvfp4 \
  --tuning-dir "$APXINF_FP16_FUSED_RECIPES" \
  --prefix-tokens 16384 --input-tokens 4096 --max-new 1024 \
  --kv-capacity 21507 --mode mtp --warmups 2 --repeats 5 \
  --profile-phase none --tokens-output /absolute/task-owned/tokens.json
```

公开回归位于 `tests/fp16_fused_attention.rs` 和
`tests/fp16_attention_append_edges.rs`，通过板级租约执行对应 ignored GPU tests。
[结构化结果、每轮时延、配方、产物和原始报告哈希](fp16-attention-graph-20261215.json)
保存复现证据；原始报告保留至 2027-01-14。完整矩阵、合并验收及模型质量
仍需另行验收，不由这一个性能场景替代。
