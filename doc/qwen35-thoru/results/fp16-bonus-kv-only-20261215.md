# Thor-U FP16 bonus 行仅生成 K/V — 2026-12-15

将已有 K/V-only materialization 设为 FP16 激活＋FP16 target/draft KV 的默认策略。
相对 C26 `fb60fec2` 的原 FP16 默认路径，正式 **Decode 降低 2.80%**，
Prefill＋Decode 合计降低 2.62%；Prefill 基本不变。
旧版本显式设置 `APXINF_QWEN35_MTP_KV_ONLY_MATERIALIZE=1` 已能选择此实现，
本项复用现有算子并验证、修改默认配置，没有新增 CUDA kernel。

## 正式模型对照

Thor-U SM101/14 SM、CUDA/驱动 12.8、cuBLASLt 120804；同一启动
`058042cc-3b08-4bd0-8d49-3398ca109b47`、同一租约，GPU 1530 MHz、CPU 最低频率
2601 MHz，EMC 未锁频且策略相同，40 GiB 大页池。双方分别 2 轮预热、5 轮测量；
先新默认、再 C26 基线，顺序与先前短测相反。正式计时关闭 profiler/NVTX，
无在线调优或 fallback，冻结的 131/74 文件配方库原字节保留。

初始 KV 16384＋新增输入 4096＋输出 1024 token，逻辑容量 21507、物理
容量 21632。激活存储、target/draft KV、卷积状态 FP16，递归状态 FP32；
既有 FP8/NVFP4 投影、检查点和非量化参数保持不变。MTP 固定 depth 3，
全局 Graph 和固定 verifier 阶段 Graph 开启；`VERIFY_GRAPHS=0` 关闭的是
附加 decoder 一致性自检。C23 完整 attention Graph、C26 suffix 流水保持启用。

| Native 中位数，ms | C26 完整物化 | 新 FP16 默认 |
| --- | ---: | ---: |
| Prefill，新增 4K＋首 token | 629.989 | 629.994 |
| Decode，后续 1023 个间隔 | 9414.747 | 9150.957 |
| 每轮 Prefill＋Decode | 10044.620 | 9780.951 |

Decode 五次范围：基线 9392.176–9425.377 ms，
候选 9140.966–9165.495 ms，没有重叠。
合计先对每轮两阶段求和再取中位数，不由两行独立中位数相加。
计时排除权重加载、初始 16K 构建和服务层开销。Prefill 未修改，其微小变化不计收益；
不跨版本累加百分比。

同一 C26 ELF、独立进程设置现有开关 0/1 的 2 轮预热/3 轮测量短测，
Decode 降低 3.17%、合计降低 2.99%。正式结果使用编译后的新默认版本，开关未设置。

## 保留和省去的计算

完整接受 draft 并发出 bonus 时，还必须将最后一个 proposal 消费成一行 MTP K/V。
原 FP16 默认路径继续计算了该行的 query、attention、输出投影、routed/shared MoE
和 final hidden。发布只保留 K/V 及位置；下一轮从 target 的新 hidden 和 pending
输入开始，相关 scratch 在使用前重新写入。现有 KV-only 分支已保留相同的 FC、
K/V 投影、key norm、RoPE 和缓存追加，发布前的同步与出错后的排空规则保持原样。

| 保留步骤 | 输入 → 输出 | dtype |
| --- | --- | --- |
| embedding 与双 RMSNorm | token `[1]`、target hidden `[1,2048]` → 两份 `[1,2048]` | token I32；张量 FP16 |
| 拼接、FC、input norm | `[1,4096]` → `[1,2048]` | FP16 存储，原累加规则 |
| K/V 投影 | `[1,2048]` → K、V 各 `[1,512]` | FP16 |
| key norm、RoPE | K `[1,2,256]`、位置 `[3,1]` → K `[1,2,256]` | K FP16；位置 I32 |
| 追加缓存 | K、V 各 `[1,2,256]` → 对应物理行 | FP16；分页存储 `[169,128,2,256]` |

MTP dense 权重沿用已有 FP16 加载转换，本项没有新转换或校准。
正常 draft、target verify、接受判定、输出数量和逻辑上的 bonus 行物化均保持原有工作量。

## NSYS 与 NCU 证据

私有探针使用真实检查点 MTP 权重、确定性 FP16 hidden/token/有限缓存前缀，
同一冻结模型配方。两组代表位置、三种变化输入及热态/64 MiB 读写驱逐后，
12 组 2 warm/3 measured 对照均通过冻结门槛：单行实际 eager 边界约
2.3→0.75 ms，下降约 67%–69%。这是含 native 准备、同步和启动间隙的 host wall，
不是纯 kernel 时间，亦不作为模型收益。首次探针在冷态准备阶段被既有算子的
rank-2 约束拒绝；修正私有驱逐张量布局并改用实际模型冻结配方后完成，没有调整验收阈值。

配对单行 NSYS/NCU：35→9 个 kernel，10→3 次 GEMM；每行 device synchronize
10→3 次、stream synchronize 21→7 次、device-properties 查询 30→9 次。
候选 kernel 的名称、XYZ 和资源配置是原路径的子集，没有新增数值 kernel。

真实完整 Decode 的配对 NSYS 中，恰好省去 **4212 次 kernel**，
与探针每行差值 26×162 次 bonus 物化在名称、完整 XYZ、寄存器、共享内存及次数上完全匹配。
没有新增可见 kernel。GraphLaunch API 两侧均为
16932 次，NVTX 阶段计数一致。

| 真实 Decode 可见调用 | C26 | 新默认 |
| --- | ---: | ---: |
| M1 MR attention | 1158 | 996 |
| MTP grouped MoE，FC1＋FC2 | 2316 | 1992 |
| target M4 head | 332 | 332 |

每轮仍为 332 rounds、996 proposals、1328 verified rows、692 accepted tokens、
162 bonus tokens。Graph 事件隐藏内部节点且可能丢失部分关联，不能只由 Graph
事件总数证明内部工作等价；原生对象身份、精确的可见调用差值及完整输出另行验证。

以下 NCU 是探针中单个实例，真实权重、合成输入；SM 活跃周期并非综合
SM throughput/FLOP 利用率，也不等于整个 Decode 利用率。

| 实例 | 原路径 SM 活跃周期 / MCC GPU read | 新路径 |
| --- | ---: | --- |
| 保留的 FC GEMM | 55.42% / 91.54% | 55.14% / 90.24% |
| M1 MR attention | 96.70% / 88.43% | 省去 |
| routed MoE FC1 | 93.76% / 88.14% | 省去 |
| routed MoE FC2 | 95.28% / 74.00% | 省去 |

保留的 FC 仍接近带宽峰值。本项减少了无用的计算、读流量和 native 准备/同步，
不声称保留 kernel 的利用率或执行速度提高。以上各百分比分母不同，不相加，
不混合 NCU kernel 时长与 NSYS host 范围计算所谓全阶段利用率。

## 精度、生命周期和产物

六组变化输入的完整物理 K/V 缓存逐字节等于原完整物化，有限性、未覆盖区域
CPU poison ledger、元数据和输入只读检查通过；该检查已成为维护的忽略 GPU 测试
`fp16_bonus_materialization_kv_only_matches_full`，默认开关未设置时实测通过。
18 项 target/draft 状态协议的整条 JSON、发布缓存/GDN/快照摘要均与完整路径基线一致，
覆盖深度 1/2/3、部分/完整接受、提交和恢复。协议中的 GDN oracle 是同轮 GPU
checkpoint 的独立 CPU 切片，不声称独立验证 GDN 数学。

正式 14 次及短测 10 次生成的完整 1024 token ID 数组和全部 MTP 字段一致。
冻结 token 数组与逐轮原始值见结构化结果，没有放宽任何精度门槛。
146 个 native 对象与 C26 字节一致（144 个推理链接、2 个仅架构检查），
GEMM/Attention namespace 及配方原字节不变，没有调优、fallback、别名或重标配方。
原生缓存复用 C26 的已校验归档，没有重复构建或复制检查点。

最终 ELF SHA256：`2844ae13a99ad386f1ff7d356ed725581bff845df4cd112b9e4c2be6aa63984e`。
使用源文件/ELF 哈希确认构建；driver 的历史 `source_revision` 不代表此次源版本。

## 复现与范围

同一精度配置默认启用；模型构造前设置
`APXINF_QWEN35_MTP_KV_ONLY_MATERIALIZE=0` 选择完整物化，`1` 显式选择既有
KV-only 实现。BF16/FP8 的既有默认规则保持原样。本轮没有加入新的物化 session
或 Graph 组合，也没有加入已撤回的 C27 位置缓存。

在统一板级租约、相同频率/40 GiB 池策略下，使用相同 driver/配方和如下配置：

```bash
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export LD_LIBRARY_PATH=/opt/data/users/ChenxiHe231/work/qwen36-fp16-16k4k1k-profile/run-20261211/lib:/usr/local/cuda/lib64
export APXINF_QWEN35_CUDA_GRAPHS=1 APXINF_QWEN35_VERIFY_GRAPHS=0
export APXINF_QWEN35_MTP_FIXED_DEPTH=3 APXINF_REQUIRE_RECIPES=1 APXINF_NVTX=0
export APXINF_FP16_FUSED_PREPARE=0
export APXINF_FP16_FUSED_RECIPES=/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/recipes-c17-fixed-model
unset APXINF_QWEN35_MTP_KV_ONLY_MATERIALIZE
/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/ram-build/bin/qwen36_fp16_profile_c28_final \
  /opt/data/models/Qwen3.6-35B-A3B-NVFP4 \
  --qwen35-activation-storage fp16 --qwen35-kv-cache fp16 \
  --qwen35-draft-kv-cache fp16 --qwen35-moe-activation nvfp4 \
  --tuning-dir "$APXINF_FP16_FUSED_RECIPES" \
  --prefix-tokens 16384 --input-tokens 4096 --max-new 1024 \
  --kv-capacity 21507 --mode mtp --warmups 2 --repeats 5 \
  --profile-phase none --tokens-output /absolute/task-owned/tokens.json
```

[逐轮结果、完整 token/MTP、NCU/NSYS、原始文件哈希及资源回收记录](fp16-bonus-kv-only-20261215.json)。
原始证据保留至 2027-01-14。本次覆盖一个冻结文本输入；完整上下文/提示矩阵、
最终合并 2 warm/10 measured 矩阵和独立模型质量评估不属于本项已验证范围。
