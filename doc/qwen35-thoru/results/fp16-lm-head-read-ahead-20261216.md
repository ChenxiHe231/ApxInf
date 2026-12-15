# Thor-U FP16 lm_head 下一 K 段权重提前读取 — 2026-12-16

相对 `6d84260c`，在初始 KV 16K＋新增输入 4K＋输出 1024 token 的 FP16 路径中，**Decode 时延降低 0.58%，Prefill＋Decode 降低 0.52%**。完整 token、所有 MTP 字段和状态协议一致。改动为 kernel 内的寄存器提前读取，权重及激活精度保持原值。

## 正式模型对照

Thor-U，SM101/14 SM，CUDA/驱动 12.8，cuBLASLt 120804，同一启动。GPU 1530 MHz、CPU 最低/最高 2601 MHz；EMC 未锁频，两侧策略相同。统一三把板级锁、40 GiB 大页池，Graph 开启、verify Graph 关闭，MTP 固定 depth 3。配方准备与计时分开，正式计时禁止调优和 fallback，关闭 NVTX/profiler。

激活、target/draft KV、卷积状态均为 FP16，递归状态为 FP32，原 FP8/NVFP4 权重格式不变。短测先基线后候选，各 2 次预热/3 次测量；正式对照使用**同一最终 ELF**，顺序反向，各 2 次预热/5 次测量。

| 原生 host 阶段中位数 | C47 基线 | 提前读取 | 时延变化 |
| --- | ---: | ---: | ---: |
| Prefill，包含首 token（ms） | 590.931 | 593.468 | +0.43% |
| Decode，后续 1023 个间隔（ms） | 9002.501 | 8950.387 | −0.58% |
| 每轮 Prefill＋Decode（ms） | 9593.481 | 9543.642 | −0.52% |
| TPOT（ms） | 8.800099 | 8.749157 | −0.58% |

正式 Decode 的基线区间为 8997.242–9007.582 ms，候选为 8947.221–8955.042 ms；全部候选值低于全部基线值。合计区间分别为 9591.655–9598.513 和 9537.907–9548.601 ms。合计中位数先逐轮相加，再取中位数。

Prefill 观测增加 2.537 ms（0.43%），两侧区间重叠。该阶段仍使用原 M1 头，不对这个小幅变化单独作归因。以上时间排除权重加载、初始化、初始 16K KV 构建和服务层开销；不跨版本累加百分比。短测 Decode 降低 0.71%，方向与正式结果一致。

## 瓶颈、shape 与 dtype

既有整段 Decode 时间线中，M4 lm_head 调用 332 次，GPU 时间预算约 552 ms。原 kernel 每次读取当前 K64 段的压缩权重和 block scale，解码、写入共享内存、执行 WMMA，再进入下一段。此前的 MCC 读吞吐约 65%，仍存在数据供给方面的探索空间；这些 kernel 时间预算不直接当作关键路径占比。

| 张量/步骤 | Shape / 布局 | Dtype |
| --- | --- | --- |
| 输入激活 | `[4,2048]` | FP16 |
| 逻辑权重 | `[248320,2048]` | NVFP4 |
| 压缩 codes | `[1940,32,128,32]`，每 byte 两个 E2M1 | E2M1Pair |
| block scales | `[1940,32,128,4]` | FP8 E4M3 |
| 全局 scale | `[1]`，完整 dot 后使用 | FP32 |
| 当前共享权重段 | 逻辑 `[128,64]`，实际行 stride 72 | FP16 |
| WMMA 累加 | M 维补零到 16，分布在 warp fragments | FP32 |
| 输出 logits | `[4,248320]` | FP16 |

新实现保留当前段的数据，在解码和计算前发出下一段 codes/scale 的真实读取，放入寄存器。每个 CTA 仅前看一个 K64 段，约 4.5 KiB 压缩数据；最后一段不继续读取。物理地址、总权重读取范围、cache policy、原 half2 解码、WMMA 顺序、FP32 全局缩放和 FP16 舍入均保持。提前读取的不是另一份权重副本；既有共享内存与存储拥有关系沿用原实现。

## 算子与 profiler

三个变化输入、冷热缓存共六种配置，2 次预热/3 次交错测量，每个样本含 4 次完整准备好 Graph 算子区间；冷缓存每次先驱逐 64 MiB，排除驱逐时间。正式尺寸的原生区间改善 7.18%–7.29%，按 332 次调用折算为 38.70–39.55 ms 的串行预算，达到事前冻结的门槛。它不是模型收益。

| 代表实例 NCU | 原 FP16 WMMA | 提前读取 |
| --- | ---: | ---: |
| 插桩时间（μs） | 1606.912 | 1508.832 |
| SM throughput（% sustained peak elapsed） | 45.13 | 42.53 |
| MCC GPU 读吞吐（%） | 65.38 | 69.63 |
| MCC GPU 写吞吐（%） | 0.15 | 0.18 |
| 执行指令数 | 62,126,560 | 54,971,840 |
| Registers/thread | 56 | 64 |
| L2 hit（%） | 1.03 | 0.98 |

SM 百分比下降伴随指令工作减少和更短的执行时间，不能解释成性能更差，也不是 FLOP/MFU。MCC 读、写的分母各自独立，不相加。提前读取和编译器生成的循环指令减少共同出现，现有计数不能拆分二者贡献。寄存器增加后理论寄存器限制仍为 4 CTA/SM；两侧均无 local spill，共享内存布局不变。本轮没有采集 achieved occupancy，因而不声称它实测不变。

最终模型成对完整 Decode NSYS 中，可见 kernel 数量均为 23750；332 次旧 head 全部替换为新 head。其余 23418 次可见 kernel 的名称、完整 XYZ、寄存器、共享及 local memory 和调用次数一致。head 的累计 GPU 时间为 541.789→501.001 ms。NVTX 次数与 Graph launch API 次数一致；CPU API 多 1 次设备属性查询和 1 次 `cuLaunchKernel`，这些计数差异不作性能归因。

Graph 级采集不展开内部节点；数学与存储行为还由产物指令、原生对象、状态协议和完整模型结果共同验证。NSYS/NCU 有采集开销，其时间不能与原生阶段时延相减来分摊收益。

## 验证与产物

私有检查覆盖 N8192/248320 的完整 FP16 输出逐位一致、三个变化输入、重复 Graph、只读输入/权重/scale、保护区、CPU double 抽样和全输出 one-hot 精确 oracle。首次辅助 N8192 检查误用了会选择 SIMT 的入口；辅助基线已修正为原有已编译 WMMA，正式尺寸仍比较原生产入口，修正前后候选 GPU 指令相同，精度门槛未变。

公开算子测试覆盖 FP16/BF16、所有有限 E4M3 scales/E2M1 codes、变化输入 Graph 和输出保护区，四行分别检查 K=0/63/64/2047，覆盖跨段及最终边界。默认启用和独立进程 opt-out 均通过。18-case target/draft 原始快照、提交、回滚记录与已接受 C29 完全一致；短测、正式 14 次生成及两次 profiler 的完整 1024 token 序列与全部 MTP 字段一致，包括 332 rounds、996 proposals、1328 verified rows、692 accepted tokens。

最终模型 ELF 的原有 1097 个可提取 GPU 函数指令与控制字保持一致，新增的一个函数与私有数值/性能探针、最终 protocol ELF 的 GPU 指令完全一致。146 个 native 对象中 6 个字节变化：2 个未链接的架构探针、tuning key、conv3d 和两个 NVFP4-A16 对象；GPU 数学变化范围由上面的指令审计确认。

头文件自然改变 GEMM namespace 至 `gemm-kb1-bcfe0f6956fd1642fec84989dd5dcdc2`；attention namespace 不变。当前后端逐一验证原 147 个 GEMM 配置的支持域、CPU 全输出 oracle、Graph 和 guards，并写出当前 key；模型 91＋40 attention、协议 56＋18 attention，共 131/74 个文件冻结。所有配置选择与基线一致，计时不调优、不 fallback。

- 模型 ELF SHA256：`d50acf4bcc2fac9998c1797cc8e83f4679640c34647e353798d8eafb5d7b6188`
- Protocol ELF SHA256：`5af836f5ea2d9938e0b9e2d60047b506c3de12939a5c6573180d33e323eadab6`
- 原生缓存 SHA256：`33e67f72ac022ad19195dd87583750105e08dba24e3f14d003e164478ecd39a9`，146 objects/480 members，2 个架构探针不链接。
- Driver SHA256：`46b7ec05221d5fe1a319ce1fcb56928d6f8ba7824005b7302638274219f00d42`；历史打印的 source_revision 不作为本轮身份。

原始报告、ELF、配方和 SHA 已保存到本地；私有板上探针、成对 RAM traces 和重复测试缓存经 SHA 与全部进程引用检查后回收，最终模型/协议/原生缓存及 C47 基线受保护。全部资源租约恢复频率、大页池至 7380，无遗留 GPU/编译进程，三把锁空闲。

## 复现

在报告同一硬件、统一板级资源租约和频率/大页池策略下运行；此命令使用已冻结的模型与新配方 bank。`APXINF_FP16_LM_HEAD_READ_AHEAD=0` 在首次调用前设置，可选择原 loader；同一新 ELF 的 opt-out 仍使用新 namespace 的配方。

```bash
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export LD_LIBRARY_PATH=/opt/data/users/ChenxiHe231/work/qwen36-fp16-16k4k1k-profile/run-20261211/lib:/usr/local/cuda/lib64
export APXINF_QWEN35_CUDA_GRAPHS=1 APXINF_QWEN35_VERIFY_GRAPHS=0
export APXINF_QWEN35_MTP_FIXED_DEPTH=3 APXINF_REQUIRE_RECIPES=1 APXINF_NVTX=0
export APXINF_FP16_FUSED_PREPARE=0
export APXINF_FP16_FUSED_RECIPES=/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/recipes-c57-fixed-model
unset APXINF_FP16_LM_HEAD_READ_AHEAD
/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/ram-build/bin/qwen36_fp16_profile_c57_final \
  /opt/data/models/Qwen3.6-35B-A3B-NVFP4 \
  --qwen35-activation-storage fp16 --qwen35-kv-cache fp16 \
  --qwen35-draft-kv-cache fp16 --qwen35-moe-activation nvfp4 \
  --tuning-dir "$APXINF_FP16_FUSED_RECIPES" \
  --prefix-tokens 16384 --input-tokens 4096 --max-new 1024 \
  --kv-capacity 21507 --mode mtp --warmups 2 --repeats 5 \
  --profile-phase none --tokens-output /absolute/task-owned/tokens.json
```

公开 GPU 检查：`cargo test --release -p apxinf-cuda-new --test fp16_fused_attention fp16_lm_head_packed_dequant_reference_and_graph -- --ignored --nocapture --test-threads=1`，同样通过统一资源租约。

[结构化结果、每轮计时、配置、产物及报告 SHA](fp16-lm-head-read-ahead-20261216.json) 保存本轮复现信息。证据见 `devlocal/fp16-thoru-opt/evidence/c57-*`。原始证据保留至 2027-01-15；有效 ELF/原生缓存保留至被新版本替代。本轮只验收该冻结场景，未做完整 15-case、最终 2warm10 或新的 TRT/任务质量比较，未推送。
