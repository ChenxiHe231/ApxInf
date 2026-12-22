# 带图 MTP：标量顺序批量验证

## 统一图文 Decode

图文使用同一套候选词表、投影、门控和 attention 策略。位置参数仍按输入计算。
BF16 和动态 FP8 KV 采用按标量顺序计算的批量 verifier，每种行数只准备一组
双缓冲执行计划。固定尺度 FP8 KV 的两端都逐行验证，纯文本由此失去原来的
批量路径，尚未在此配置上测量性能。部署前检查两种词表宽度和标量顺序
attention 所需的配方，详见[执行策略](IMAGE_CONTEXT_REUSE.md)。

### Thor-3 同输入对照

Qwen3.6-35B-A3B-NVFP4，NVFP4 激活，动态 FP8 KV。8,128 输入 token、两张图，
各预热 2 次、测量 10 次。两版每次都生成相同的 1,024 个 token、262 轮，
首 token 归 TTFT。复用完整输入时，Decode 中位耗时从 6.331107 降至
6.152642 ms/token，下降 2.82%。新版包含 SM110 20 SM 的四行 FP8 投影优化。
旧版带图已经使用标量顺序验证和窄词表，不能把此收益单独归因于策略统一。

### 同进程切换初筛

各区段预热 2 次、测量 3 次。表中是 Decode 中位耗时换算的 tok/s。
同长度输入内容不同，每种输入独立校验，不能把跨列差值当作加速收益。

| 输入与 KV | 文本 | 带图 | 切回文本 |
|---|---:|---:|---:|
| 8,128，两图，动态 FP8 | 159.7 | 163.1 | 160.6 |
| 8,128，两图，BF16 | 147.2 | 151.0 | 147.7 |
| 54,272，16 图，动态 FP8 | 129.2 | 127.1 | 130.2 |

45 次输出均通过逐 token 比较。带图使用既有冻结标量参考，文本使用同一构建
独立运行的标量输出。旧文本 MTP 在三组分别从第 2、19、50 个 token 起与标量
不同，不能声称与旧文本输出一致。单图 212-token 公开回归通过，标量、冷启动和
复用均与历史标量摘要相同。未改变精度阈值。以上均为构造输入，未计视觉塔和 TTFT。
两个词表宽度在 CUDA Graph 开启和关闭时均通过独立测试，候选投影与完整
词表对应位置的最低余弦为 1.0。测试首次直接检查宽词表前须按推理流程填入
热点词块。测试还覆盖权重重绑、部分提交、恢复和回退。复现时配置
`APXINF_QWEN35_CHECKPOINT` 和 `APXINF_QWEN35_PARITY_TUNING_DIR`，
在独占设备上分别用 `APXINF_QWEN35_PROTOCOL_GRAPHS=0` 和 `1` 运行以下命令。

```sh
cargo test --release -p apxinf-model --features qwen35-cuda --lib \
  qwen35moe::mtp_runtime::gpu_raw_protocol::real_checkpoint_shortlist_head_and_state_contract \
  -- --exact --ignored --nocapture --test-threads=1
```

[样本、构建及输入标识](results/unified-mtp-thor3-20261222.json)。

## 统一前的正式结果

Qwen3.6-35B-A3B-NVFP4，NVFP4 激活，Thor-3 SM110／20 SM，CUDA runtime 13.2。
每组 2 次预热、10 次测量，以中位数计分；同一模型执行文本／图像／文本区段，
再与未经修改的 Final 纯文本取最快值。所有请求开启自然 EOS 并输出完整匹配预算。

| 用例 | KV | 输出 token | 带图 TPOT（ms/token） | 最快有效文本 | 带图时延降低 |
|---|---|---:|---:|---:|---:|
| 8,128 输入 token、两图 | 动态 FP8 | 1,024 | 6.331821 | 6.442272 | 1.71% |
| 8,128 输入 token、两图 | BF16 | 1,024 | 6.867625 | 7.348314 | 6.54% |
| 中文、512 输入 token、单图 | 动态 FP8 | 512 | 6.639025 | 7.076613 | 6.18% |
| 212 输入 token、单图 | BF16 | 1,024 | 7.049021 | 7.220659 | 2.38% |

共 192 次正式请求、1,378 次正式资源采样；短输入的准备与初筛采样另行保留。每个输出逐 token 等于独立冻结参考；首 token
计入 TTFT，Decode 分别计其后 1,023／511 个间隔。这些数值不包含视觉编码和
TTFT 收益。输入是构造的规划用例，不能替代原始 34 步回放或视觉任务质量评分。

前三组各 993 份、短输入组 1,294 份 recipe 前后字节不变，禁止在线调优和缺失配方回退；GPC 1,575 MHz、
EMC 4,266 MHz、CPU 2,601 MHz 的观测值保持不变。测试未改变频率策略。
实际维护源码、ELF、权重、输入、全部样本和历史阶段见
[结果记录](results/image-mtp-scalar-order-thor3-20261216.json)。

## 精度修复及支持范围

原 32K 候选在 212-token 单图动态 FP8 输入的第 753 个输出与标量分歧。
逐节点观察定位到第 9 层、逻辑位置 398 的共享专家门控：标量值 −1.6796875、
普通批量值 −1.671875。两侧输入、归一化、路由、专家编号／权重及共享专家输出
逐位相同；门控差异使该层 571 个 BF16 输出值变化。

修复为带图 verifier 的 BF16 GDN A/B 和共享专家门控选择已有 LegacyCublas
数值策略，保持批量执行。共享门控和 GDN 门控各通过 96 组输入、6 组变输入
Graph 的 selected-M1 逐位比较及输入／权重只读检查。该完整失败用例的冷启动、
前缀复用两次 MTP 均恢复为冻结标量输出，未修改原余弦阈值 0.9999 或冻结输出。

Thor-1 CUDA 13.0 上，当前标量、MTP 冷启动／复用及独立旧候选标量也全部输出
相同的 1,024 token。旧候选 35 不是未经修改的 Final。另一个原版 Final 产物 5016
用 CUDA 13.2 编译，在 Thor-1 上从首 token 起不同；其输出单独保留，不能用该
跨构建差异直接判定本轮 verifier 回归，也未用新输出替换旧参考。

13.0 默认调频下另有一组 2 次预热、10 次测量：带图 6.872017 ms/token、最快
当前文本 7.020943 ms/token。前置文本存在阶段性变化，CPU 动态频率继续记录；
此组保留为默认策略观测，不与 Thor-3 的稳定条件验收混算。

维护的公开入口回归测试
[`qwen35_image_mtp_scalar_order`](../../crates/apxinf-model/tests/qwen35_image_mtp_scalar_order.rs)
已在 Thor-3 实际通过。仓库内含 16 KiB 无损输入，不依赖外部图片：同一模型进程
依次执行标量、MTP 冷启动、MTP 全前缀复用，三次完整 1,024-token 输出相同，
复用长度分别为 0／0／212。两种模式使用相同的 checkpoint-aware prefill，
自然 EOS、输入只读与 strict recipe 要求保持开启；这是精度回归，不计性能收益。
复现方法见[测试说明](../../crates/apxinf-model/tests/fixtures/qwen35_image_mtp/README.md)。

54,272-token／16 图、动态 FP8 KV 的当前实现已通过独立标量与 MTP 冷启动／复用
的完整 1,024-token 比较，但 **2 次预热、3 次测量的初筛尚未达标**：带图中位数
7.997453 ms/token，最快有效文本为 7.553877 ms/token，慢 5.87%。带图 266 轮、
文本 263 轮；每轮中位耗时分别为 30.756958／29.382401 ms。因此继续定位额外
每轮开销，未扩大正式测量，也未将该结果计入上面的四组通过用例。

当前其余短输入／多图、32K／54K／16 图的完整矩阵及 Final 集成仍未完成。
此前 32K／16 图 BF16 精度和 proposer profiler 属于修复前候选，明确保留在历史
阶段；它们不自动替代共享门控修复后的范围验收。完整单图分歧的输入和同构建标量／MTP 对照继续保留，未用历史用例替代新范围验收。

以下 64K 历史阶段解释 attention 分组的收益来源，不是当前全部支持范围的验收。

## 64K 候选的 BF16 正式模型结果

同一 Qwen3.6-35B-A3B-NVFP4 权重，NVFP4 激活、BF16 target KV，普通 greedy，
自然 EOS 开启。两侧均为 8,128 个输入 token，带图输入含两图、616 patches；
纯文本对照使用等长场景描述。每次生成 1,024 token，首 token 计入 TTFT，
其后 1,023 个间隔计入 Decode。这里比较 Decode TPOT，不包含视觉编码或 TTFT。

各组 2 次预热、10 次正式测量，表中为中位数。当前候选的三组共享同一次模型
加载和同一组权重，依次运行文本、带图、文本；再与独立原版纯文本对照取最快值。

| 实现与请求 | TPOT（ms/token） | Decode 每轮（ms） | 每轮输出 token |
|---|---:|---:|---:|
| 原版 Final 纯文本 | 7.337953 | 28.983388 | 3.949807 |
| 上一版带图候选，BF16 attention 保留逐行调用 | 9.119760 | 35.882640 | 3.934615 |
| 当前候选，前置纯文本 | 7.356922 | 29.058286 | 3.949807 |
| 当前候选，带图 | **6.952454** | **27.355087** | 3.934615 |
| 当前候选，后置纯文本 | 7.325189 | 28.932936 | 3.949807 |

当前带图相对上一版带图候选时延低 23.76%；该对照是先前的未合入候选，
不能把这个百分比表述为相对 Final 的收益。带图两版输出及验证轮数一致。
全部 60 次请求（10 次预热、50 次计分）均输出完整 1,024 token，逐模态与
冻结输出一致；原版独立标量在同一 Thor-3 环境下也与带图输出完全相同。
不同 CUDA 环境的历史输出保持分别记录，没有用新输出替换旧精度基准。

正式执行要求已有 recipe，禁止在线调优和缺失配方回退；888 份 recipe
前后字节未变。原版基线缺失的真实键在单独准备进程中补足，没有改名复用
其他运行时的键。548 次资源采样均为 GPU GPC 1,575 MHz、EMC 4,266 MHz、
CPU 2,601 MHz；没有外来 GPU 进程。测试未修改频率策略。

逐样本、输入/权重/ELF 身份及原始证据路径见
[结果记录](results/image-mtp-scalar-order-thor3-20261216.json)。
硬件域为 Thor-3 SM110、20 SM、CUDA runtime 13.2；不与 Thor-1 的绝对时延混算。
输入是构造的规划用例，不是原始 34 步业务回放，也不是独立的视觉任务质量评分。

## 实现及精度要求

带图继续生成的文本使用压缩位置后的等步长三轴坐标。目标验证恢复多行执行，
同时保留与标量一致的 FP8 投影累加和 attention 归约顺序。图文分别保留 GDN
Graph profile，并随物理状态交换；普通 prompt chunk 继续使用原有计算。
小 BF16 GDN A/B 与共享专家门控投影使用已有 LegacyCublas 数值策略，先验证其与当前 M1 输出一致。

BF16 attention 通过 `kv_cache_attention_scalar_order` 表达标量顺序语义。
物理分组、设备检查和实际 M1 recipe 资格判定由后端负责；合格的行共享一次
attention 执行，其余情况退回精确的前缀受限 M1 调用。新数值策略使用独立
recipe 键，不能继承其他数值模式的结果。普通 BF16 M4 曾在完整生成的第 499 个
token 与标量分歧，已被拒绝，没有通过放宽阈值接纳。

proposer 在图像上下文中先使用 32,768 行 prefix 和两个独立的 128 行 hot tile，
遇到第三种集合外 tile 后事务性扩至 131,072 行。纯文本保持原宽度及单 hot tile。
两种宽度保留 tail 和完整词表回退，目标始终验证完整词表。固定 scale FP8 target KV
保留逐行验证。

当前精度证据包括独立 Torch reference、FP8 投影逐行一致性、BF16 attention
888 组输入和 30 组变输入 Graph（覆盖至 65,536 key）、只读/guard/拒绝边界、
真实 checkpoint 的部分提交/丢弃/重试/快照/绑定和图文切换。先前 64K 候选在 Thor-1
的动态 FP8 KV 32K/54K、16 图冷启动及复用各 1,024 token 已与冻结标量输出一致；
这不替代相同范围的正式性能验收，也不证明 BF16 长上下文已经完成。

## 成对 profiler

正式计时结束后，单独对上一版带图候选和当前实现各采一份 Decode trace。
两侧均先预热两次，采集下一次生成；相同输入、完整 1,024 token 输出，
同为 260 轮验证，recipe 字节保持不变。

| 观察项 | 上一版带图候选 | 当前候选 |
|---|---:|---:|
| Attention 执行次数 | 10,400 | 2,700 |
| FA2 kernel launch，含 combine | 20,800 | 5,400 |
| FA2 GPU 时间区间并集 | 2,193.268 ms | 233.840 ms |
| 全部 GPU 活动区间并集 | 8,597.475 ms | 6,638.483 ms |
| GPU 活动之间的空隙 | 1,217.531 ms | 816.861 ms |
| `cudaMalloc` 次数 | 31,955 | 8,855 |

当前包含 2,610 次分组合格的 packed attention 和 90 次边界 M1。
主要投影、MoE、完整 target head 的工作量保持一致。这些观察支持收益来自
attention 分组及资源准备次数减少，而非改变输出长度或提高草稿接受率。
区间并集和供给空隙不是完整的关键路径依赖图，API 时间还可能包含 GPU 等待；
不能将这些数字相加作为额外模型收益。正式模型收益仅采用前面的无 profiler 计时。

32K 策略另采一份动态 FP8 图像 trace，与前次同配置旧 64K 图像 trace 对照；
未重复采集旧基线。两侧输出完整 1,024 token，同为 262 轮，完整 draft head 均调用
15 次；prefix 投影均为 771 次，网格由 512 个 block 降为 256 个。其可见 kernel
时间和为 232.211→127.029 ms，remapped argmax 为 39.959→20.991 ms；第二个
hot tile 额外增加约 4.873 ms 可见 kernel 工作。主要 target/MoE 工作量保持一致，
支持收益来自较小 proposer 投影与 argmax，而非降低输出长度或改变接受工作量。
旧 trace 没有独立频率采样，这些时间仅为诊断观察，不能代替正式计时或当作完整
关键路径占比；正式收益只使用上面的无 profiler 测量。

其余模型用例结果后续在本页补充。算子筛选中的倍数不作为模型收益。

## 复现当前动态 FP8 KV 对照

以下命令复现本提交 32K 策略测量产物的同进程文本／图像／文本三个区段。所用 ELF、输入、
独立原版输出及冻结 recipe 的身份在结果 JSON 中；原始产物保留至 2027-01-15。
已有正式计时目录只读使用，不重新启动已结束的控制器或覆盖其日志。执行前按
共享锁和 60 GiB 可用内存门槛调度；这是完整模型测试。

```bash
~/.codex/skills/disk-hygiene/scripts/board-lock.sh thor-3 -- env \
  APXINF_REQUIRE_RECIPES=1 APXINF_QWEN35_CUDA_GRAPHS=1 \
  APXINF_QWEN35_GRAPH_GDN=full APXINF_FA2_PACKED_GQA=0 \
  PROBE_REUSE=1 PROBE_EOS=1 PROBE_REQUIRE_BUDGET=1 \
  /home/wwxq/users/ChenxiHe231/work/image-mtp-production-20261215/thor3-single-shared-gate-legacy/bin/shared-gate-paired \
  /home/wwxq/public/models/Qwen3.6-35B-A3B-NVFP4 \
  /home/wwxq/users/ChenxiHe231/work/image-mtp-production-20261215/thor3-scope-inputs/multi-8k-image.bin \
  /home/wwxq/users/ChenxiHe231/work/image-mtp-production-20261215/thor3-scope-inputs/multi-8k-text.bin \
  /home/wwxq/users/ChenxiHe231/work/image-mtp-production-20261215/thor3-shared-gate-formal-qualified/multi8k-dynamic/recipes \
  1024 2 10 \
  /home/wwxq/users/ChenxiHe231/work/image-mtp-production-20261215/thor3-current-scope/multi-8k-fp8_dynamic/results/paired-gold.json \
  fp8_dynamic
```

该命令要求输出匹配独立冻结 token 序列、完整生成 1,024 token 且自然 EOS 开启；
每段前 2 次为预热，其后 10 次计分。原版纯文本和旧 64K 图像也必须用同域已准备
recipe、相同输入长度／输出预算单独测量；最终文本对照取原版和两个当前文本段
中位数的最小值，不能只与较慢段比较。recipe 准备另起进程，不计入正式时间。
