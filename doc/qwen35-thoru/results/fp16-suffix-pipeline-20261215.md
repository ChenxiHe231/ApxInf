# Thor-U FP16 suffix FMHA 加载流水 — 2026-12-15

相对 `f5aeb0c8`，将已验证的两组 FP16 Prefill 尺寸的 K/V 加载槽位从
4 增到 8，保持 N64 tile、因果顺序和浮点归约规则。**新增 4K 的模型 Prefill
时延降低 4.16%**；Prefill＋Decode 合计观测下降 0.46%。Decode 代码没有
变化，其观测波动不归因于本项优化。

## 正式模型结果

Thor-U，SM101/14 SM，CUDA/驱动 12.8，cuBLASLt 120804；同一启动
`058042cc-3b08-4bd0-8d49-3398ca109b47`、同一资源租约。GPU 锁定
1530 MHz，CPU 最低频率 2601 MHz，EMC 未锁频且策略相同，40 GiB 大页池。
两侧分别 2 轮预热、5 轮测量；正式计时关闭 profiler/NVTX，无调优或 fallback。

初始 KV 16384＋新增输入 4096＋生成 1024 token，逻辑容量 21507、物理
容量 21632。激活存储、target/draft KV 和卷积状态为 FP16，递归状态 FP32；
检查点及既有 FP8/NVFP4 投影和非量化参数保持不变。MTP 固定 depth 3，
全局 Graph 开启、外层 verify Graph 关闭，C23 的完整 attention Graph 保持开启。

| 原生模型中位数（ms） | C23 基线 | 深流水 |
| --- | ---: | ---: |
| Prefill，新增 4K＋首 token | 659.287 | 631.838 |
| Decode，后续 1023 个间隔 | 9415.425 | 9392.606 |
| 每轮 Prefill＋Decode | 10070.378 | 10024.444 |

候选 Prefill 五次为 628.352–633.907 ms，均低于基线 654.953–661.003 ms；
两阶段合计分别为 10018.249–10029.579 ms 和 10063.888–10078.210 ms。
合计中位数先对每轮两阶段求和，再取中位数，不由两行独立中位数相加。
正式计时排除权重加载、初始 16K 构建和服务层开销。

先前 2 轮预热/3 轮测量筛选为 Prefill 降低 4.29%、合计观测下降 0.36%，
方向一致。Decode 短测与正式对照的观测变化分别为 0.09% 和 0.24%；其 GPU
代码未变，EMC 未锁频，不能把这些变化或合计的全部下降归因于新 kernel。
此前同一 C23 二进制的近期测量已超出旧正式范围，本轮采用新鲜的同租约
成对对照，避免混用不同时段。没有跨版本累加百分比。

## 算子、shape 与 dtype

| 场景 | Q / 输出 | K/V | 计算 |
| --- | --- | --- | --- |
| 正式新增输入 | `[1,4096,16,256]`，FP16 | 各 `[1,20480,2,256]`，FP16 | FP16 Tensor Core 输入，FP32 score/softmax/累加 |
| 初始 KV 构建，次要算子对照 | `[1,16384,16,256]`，FP16 | 各 `[1,16384,2,256]`，FP16 | 相同 |

只增加 K/V 环形加载槽位，让 TMA 读取有更长的前瞻距离。Q/K/V 的布局、
缩放、N64 分组、mask 和输出 dtype 保持不变，没有增加激活或 KV 量化。
每 CTA 共享内存从 98608 增至实际 **131440 bytes**，寄存器仍为 168；
每次调用仍只启动一个 kernel，且不使用持久工作区。最初的共享内存估算偏高，编译期检查在 GPU
运行前拦下了错误的估计下限；核实实际布局后保留硬件上限检查。

原生算子短测，2 轮预热、3 轮测量，准备好的 Graph event 区间：

| Q / KV token | 缓存 | 原路径（ms） | 深流水（ms） | 降低 |
| --- | --- | ---: | ---: | ---: |
| 4096 / 20480 | 热态 | 12.738 | 9.392 | 26.27% |
| 4096 / 20480 | 驱逐后 | 12.749 | 9.396 | 26.30% |
| 16384 / 16384 | 热态 | 22.801 | 17.801 | 21.93% |
| 16384 / 16384 | 驱逐后 | 22.807 | 17.810 | 21.91% |

这些是合成输入的算子筛选结果，含 Graph 区间开销；初始 16K 构建也不在
正式新增输入的计时内，不能把次要场景的节省加进正式模型收益。

## NSYS 与 NCU

真实完整 Prefill 的配对 NSYS 中，两侧均有 10 次 suffix FMHA。其 GPU
耗时合计及区间并集均为 **126.740→101.813 ms**，实际模型中的该部分降低
约 19.7%，低于合成输入短测的 26.3%。其余 **1372 次 kernel、45 种完整
XYZ/寄存器/共享内存配置的次数完全一致**，NVTX 阶段计数也一致。
本 Prefill 范围没有 GraphLaunch 调用或 GPU Graph 事件；不重复采集 Decode
时间线，其未改动代码由 native 对象审计及正式模型对照验证。

相同合成输入、相同实际 GPU 指令的配对单 kernel NCU：

| NCU 指标 | 4 槽位 | 8 槽位 |
| --- | ---: | ---: |
| SM throughput（% sustained peak elapsed） | 71.95 | 90.93 |
| Tensor pipe active（% sustained peak elapsed） | 55.77 | 75.57 |
| MCC GPU read（% sustained peak elapsed） | 9.59 | 9.64 |
| 活跃 warp（% sustained peak active） | 24.99 | 24.98 |
| long-scoreboard stall（% per warp active） | 50.85 | 45.64 |
| L2 hit（%） | 92.46 | 94.67 |

低 MCC 并不意味着访存延迟可以忽略。更深的加载流水提高了 Tensor pipe 的
活跃比例，而寄存器和活跃 warp 比例基本不变。以上百分比使用不同分母，
不相加，也不等同于全 Prefill 的 FLOP 或带宽利用率。

真实检查点和相同初始 16K＋新增 4K 输入还补采了第一个 suffix 实例：
Tensor pipe active **69.16%**、MCC GPU read **9.52%**，
该实例 NCU 时长 10.279 ms，168 registers/thread、131440-byte shared memory。
这里仅采直接 Tensor/MCC 指标，没有采真实实例的综合 SM throughput。
采集以 max-new=1 结束在首 token，首 token 与冻结结果一致；这是一条真实
Prefill kernel 的计数，不覆盖 Decode，不作为全阶段性能计时。首轮含综合
SM 指标的应用重放触及 300 秒采集上限；缩减计数后成功，没有改动模型代码
或正式验收门槛。

## 数值和产物验收

15 组私有算子检查覆盖短行、尾部、真实新增输入和初始 KV 构建，每种输入
变化三次：全量输出逐位一致、有限性、输入只读、边界和变化输入 Graph
检查通过，小尺寸另有独立 CPU attention 参考。实际公开 L3 的小尺寸
参考检查通过；两组真实大尺寸还通过 Q/K=0、V=1/4、1/2、−1/4 的精确
CPU oracle 和变化输入 Graph 回放。

18 项 target/draft 原始状态协议（各 9 项）通过，覆盖接受、提交、快照、
恢复和缓存库交换。此项是存储/协议及独立 CPU 切片检查，不声称独立验证
GDN 数学。最终默认版本只修改 host 启用谓词，三个 suffix GPU kernel 的
全部指令和控制字与已验收启用版本完全一致，复用该协议结果。

正式两侧共 14 次生成的完整 1024 个 token ID 和全部 MTP 字段一致；短测
另有 10 次完整生成一致。每轮均为 332 rounds、996 proposals、1328 verified
rows、692 committed accepted tokens。没有放宽精度阈值。

144 个链接 inference 对象中，140 个与 C23 字节一致。4 个变化对象包括
suffix、两个通用 CUTLASS 对象和 host Attention tuning key；通用对象中三个
GPU 函数及原有 BF16/FP16 suffix 的指令和控制字保持一致，新 kernel 与配对
NCU 的版本一致。两个架构检查对象仅用于编译，不参与链接。

GEMM namespace 保持 `gemm-kb1-75baa00a288980c143dc1d2443bd30dd`；通用
Attention namespace 按真实头文件修改更新为
`attention-kb1-d3eb8db60bd49aef935b7b279258f1f8`。131/74 文件的冻结模型和
协议库原字节保留，没有跨 namespace 重命名或别名。所测 FP16 suffix/MR
路径直接调用固定 kernel，已在严格模式下通过，没有生成新配方。

最终模型 ELF SHA256：
`3f184c12d726004723bb96a8fac586d6935c6c61b93bda790c5480d0aeb34cb9`。
driver SHA256：`46b7ec05221d5fe1a319ce1fcb56928d6f8ba7824005b7302638274219f00d42`。
采用源文件/ELF 哈希确定产物；driver 的历史 `source_revision` 不代表实际构建版本。

## 复现

SM101/14 SM、上述两组尺寸默认开启；`APXINF_QWEN35_FP16_SUFFIX_KV8=0`
关闭。其他尺寸、BF16 和其他设备沿用原流水。开关在第一次调用时读取。
在统一板级租约及相同频率/大页池策略下运行：

```bash
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export LD_LIBRARY_PATH=/opt/data/users/ChenxiHe231/work/qwen36-fp16-16k4k1k-profile/run-20261211/lib:/usr/local/cuda/lib64
export APXINF_QWEN35_CUDA_GRAPHS=1 APXINF_QWEN35_VERIFY_GRAPHS=0
export APXINF_QWEN35_MTP_FIXED_DEPTH=3 APXINF_REQUIRE_RECIPES=1 APXINF_NVTX=0
export APXINF_FP16_FUSED_PREPARE=0
export APXINF_FP16_FUSED_RECIPES=/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/recipes-c17-fixed-model
unset APXINF_QWEN35_FP16_SUFFIX_KV8
/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/ram-build/bin/qwen36_fp16_profile_c26_final \
  /opt/data/models/Qwen3.6-35B-A3B-NVFP4 \
  --qwen35-activation-storage fp16 --qwen35-kv-cache fp16 \
  --qwen35-draft-kv-cache fp16 --qwen35-moe-activation nvfp4 \
  --tuning-dir "$APXINF_FP16_FUSED_RECIPES" \
  --prefix-tokens 16384 --input-tokens 4096 --max-new 1024 \
  --kv-capacity 21507 --mode mtp --warmups 2 --repeats 5 \
  --profile-phase none --tokens-output /absolute/task-owned/tokens.json
```

公开检查见 `tests/fp16_fused_attention.rs` 的 suffix 两项参考/Graph 测试。
[结构化结果、逐轮时延、完整精度和产物哈希](fp16-suffix-pipeline-20261215.json)
保存证据。原始 NSYS/NCU 保留至 2027-01-14。此结果覆盖一个冻结业务输入，
不替代完整上下文/提示矩阵、合并验收或独立模型质量评测。
