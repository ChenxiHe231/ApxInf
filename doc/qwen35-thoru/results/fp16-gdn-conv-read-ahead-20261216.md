# Thor-U FP16 GDN Prefill 输入提前读取 — 2026-12-16

相对已接受的 `c452dd23`（C57），初始 KV 16K＋新增输入 4K＋输出 1024 token 中，**Prefill 正式时延降低 1.38%**。Prefill＋Decode 合计观测降低 0.30%。本轮修改集中在 GDN 卷积输入的读取顺序；激活、KV、权重及状态精度保持原配置。

## 原生模型对照

Thor-U，SM101/14 SM，CUDA/驱动 12.8，cuBLASLt 120804，同一启动。GPU 1530 MHz、CPU 最低/最高 2601 MHz，EMC 未锁频且策略相同。三把统一锁、40 GiB 大页池，Graph 开启、verify Graph 关闭、MTP depth 3。使用相同的已冻结 131/74 配方，关闭调优、fallback、NVTX 和 profiler。初始 16K KV 构建、加载与初始化不在阶段计时内。

激活、target/draft KV、卷积状态为 FP16，递归状态为 FP32；原投影/MoE 权重量化格式不变。短测先基线后候选，各 2warm3；正式对照反向，各 **2warm5**，候选使用同一最终 ELF。

| Host 阶段中位数（ms） | C57 基线 | 输入提前读取 | 时延变化 |
| --- | ---: | ---: | ---: |
| Prefill，包含首 token | 591.519 | 583.342 | -1.38% |
| Decode，后续 1023 个间隔 | 8970.048 | 8948.495 | -0.24%（观测） |
| 每轮 Prefill＋Decode | 9559.749 | 9530.869 | -0.30%（观测） |

Prefill 基线范围为 589.413–594.170 ms，候选为 581.455–584.848 ms，全部候选值低于全部基线值。合计范围分别为 9558.476–9564.577 和 9529.355–9533.702 ms；合计中位数先逐轮相加再取中位数。

短测 Prefill 降低 2.01%，合计降低 0.072%。Decode 在短测与正式对照中方向不同，其相关计算未修改；可重复归因集中在 Prefill，表中合计数字保留完整场景的观测结果。本报告不把 Decode 差异视为解码优化收益，也不跨版本累加百分比。

## 热点、shape 和 dtype

既有完整 Prefill 中，该卷积调用 30 次、累计 GPU 预算约 41 ms；原 NCU 的读吞吐约 17%、SM throughput 约 54%，适合检查数据供给。41 ms 是算子预算，不能直接当作模型关键路径占比。按原生算子短测折算，约 10.7 ms 的预算值得进入模型验收。

| 张量/步骤 | Shape | Dtype |
| --- | --- | --- |
| 投影后的 QKV 输入 | `[4096,8192]` | FP16 |
| 深度卷积权重，4 tap | `[8192,4]` | FP16，与基线相同 |
| 输入/最终卷积窗口 | `[8192,4]`，每通道从旧到新 | FP16 |
| 当前/未来输入寄存器 | 每线程 4 个值，前看 1 个时间步 | FP32，由 FP16 转换 |
| 四 tap 累加、SiLU、Q/K 范数 | 每 head 128 维 | FP32，中间保留原 FP16 舍入 |
| Q / K | 各 `[4096,16,128]` | FP16 |
| V | `[4096,32,128]` | FP16 |
| decay / alpha | 各 `[4096,32]` | FP32 |
| 后续递归状态 | `[32,128,128]` | FP32，未修改 |

每个 CTA 仍处理 4 个 token，256 个线程，原 head 映射不变。新实现保留当前输入，在当前步卷积、SiLU 和 Q/K 归一化前，集中发出下一步四个 FP16 值的真实读取；最后一步不再读取。随后轮换寄存器中的 current/next。权重读取、全局输入地址集合、4 tap FFMA 顺序、各 part 的 warp 归约顺序、所有 FP16 舍入点和 FP32 alpha 均保持。原最终窗口复制紧随同一流上的计算。

选择仍在原 fixed-op 内部：只对 FP16、4096 token、16/32 heads、SM101/14 SM 的不重叠存储启用。首次使用前设置 `APXINF_FP16_GDN_CONV_READ_AHEAD=0` 可选原 loader。其他 dtype、shape、设备保持原实现；模型 API、配方、workspace 和 Graph 拥有关系沿用原路径。

## 算子与 profiler

三种变化输入、稳态/冷缓存共六种配置，2warm3 交错测量，每样本含四个完整 Graph 算子区间；冷缓存每次区间前驱逐 128 MiB，驱逐时间排除。原生算子区间改善 **25.75%–25.92%**，按 30 次调用折算 10.73–10.80 ms 串行预算。原生区间包含 Graph 调度供给，不能称为纯 kernel 时间。

| 代表实例 NCU | 原 temporal4 | 输入提前读取 |
| --- | ---: | ---: |
| 插桩时间（μs） | 1415.26 | 1028.32 |
| SM throughput（%） | 53.65 | 79.62 |
| MCC GPU 读吞吐（%） | 17.59 | 24.21 |
| MCC GPU 写吞吐（%） | 15.45 | 21.27 |
| Long scoreboard（% active warp） | 59.22 | 32.92 |
| Issue active（%） | 56.19 | 77.44 |
| 执行指令数 | 65,044,551 | 70,139,973 |
| Registers/thread | 56 | 64 |
| L2 hit（%） | 37.73 | 40.06 |

读取仍会产生等待，但 long scoreboard 从约 59% 降到约 33%，issue active 增加，与提前供给隐藏读取延迟一致。SM throughput 不是 FLOP/MFU；指令增加而耗时缩短，体现执行供给改善。MCC 读、写分母独立，不相加；long scoreboard 的分母为 active warp，不能直接当作整段时间占比。寄存器 56→64，两侧均无 local spill、共享内存为零，寄存器容量仍允许 4 CTA/SM；本轮未测新 achieved occupancy。提前读取、集中发出和编译器调度共同变化，现有计数不拆分各自贡献。

最终完整 Prefill 成对 NSYS 中，可见 kernel 数量为 1382/1382；恰好 30 次旧卷积替换为新卷积，其累计 GPU 时间为 **41.346→30.709 ms**。其他 1352 次可见调用的名称、完整 XYZ、寄存器、共享/local memory 和次数一致，NVTX 次数一致。新增 CPU device-support 查询不作为 GPU 计算收益。Profiler 有采集开销，不能用其时间与原生 host 阶段相减来分摊收益。

## 正确性与产物

私有原生对照加载已接受 C57 的实际 cubin；没有重编译一个较慢的基线。三种变化输入的完整 Q/K/V FP16、alpha FP32 逐位相同，并通过有限性、只读输入/权重/窗口/decay、保护区和变化输入 Graph。正信号后补充覆盖所有有限 FP16 code 的输入、有限权重跨度采样，以及正负零、次正规数、最大有限输入和 decay −80..80，完整输出保持逐位一致。

生产使用的安全 compatibility 入口在默认和独立进程 opt-out 下，通过 64-token fallback 与 4096-token specialization 的独立字面值检查：非零/零历史、末 token 变化、完整 Q/K/V/alpha、最终卷积窗口、Graph 重放、guards 和无效 epsilon。BF16 公开 causal-prologue 两项通过。18-case target/draft 原始状态、提交、回滚记录与已接受 C29 完全相同；短测 10 次、正式 14 次、profiler 2 次生成的完整 1024 token 序列及所有 MTP 字段一致。

最终模型保留原 1098 个 GPU 函数的全部指令/控制字，新增一个函数的 1600 个 word 与私有探针和最终 protocol ELF 完全一致。146 个 native 对象中仅两个 GDN 对象及两个未链接的架构探针字节变化，144 个推理对象构成实际 archive。GEMM/Attention 自然 namespace 与 C57 相同，原冻结 131/74 配方逐字节保持，无 retag/调优/fallback。

- 模型 ELF SHA256：`080479ec6e87d856a6be57c06643ac02a09a7993ec455ce4917797958c687775`
- Protocol ELF SHA256：`6b31d8b0e26559bbee2f3d9ea149986b9eb5e50b9fead4f46e71e41f9091f37e`
- 新 kernel 指令/控制字 SHA256：`20a00c65a68d6931158ce91a826531fd31069cd9c10ef38de1b33f6fc13e86d1`
- Native cache SHA256：`45bba21872f0e4f6c6e408aafe1142980ce9588f9762326218cc515e8f49a2cf`，146 objects/480 members。
- Driver SHA256：`46b7ec05221d5fe1a319ce1fcb56928d6f8ba7824005b7302638274219f00d42`；历史打印的 source_revision 不作为产物身份。

提交前仅整理两行 C++ 空白，逐行 token 与总行数保持一致；最终 ELF 保持上述 SHA，没有触发 GPU 重跑。模型/协议 ELF、有效 native cache 和 C57 对照保留；私有探针及 traces 已取回本地并核对 SHA。重复编译产物经 root 全进程引用检查和三锁保护回收，全部资源租约恢复频率、大页池至 7380，无遗留计算进程。原始证据保留至 2027-01-15，有效恢复产物保留至替代版本通过。

首次 NCU 子进程缺少 cubin 环境变量，在目标卷积执行前退出；已补齐环境并复用成功的同 ELF NSYS 基线，不重做原生性能筛选。源码与预算、负收益的 C61 router 侧流预取均有独立日志。本轮只验收该冻结场景，未做完整 15-case、最终 2warm10 或新的 TRT/任务质量评估。

## 复现

在同一硬件、统一板级租约和上述频率/大页池策略下，使用已冻结模型与 C57 配方：

```bash
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export LD_LIBRARY_PATH=/opt/data/users/ChenxiHe231/work/qwen36-fp16-16k4k1k-profile/run-20261211/lib:/usr/local/cuda/lib64
export APXINF_QWEN35_CUDA_GRAPHS=1 APXINF_QWEN35_VERIFY_GRAPHS=0
export APXINF_QWEN35_MTP_FIXED_DEPTH=3 APXINF_REQUIRE_RECIPES=1 APXINF_NVTX=0
export APXINF_FP16_FUSED_PREPARE=0
export APXINF_FP16_FUSED_RECIPES=/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/recipes-c57-fixed-model
unset APXINF_FP16_GDN_CONV_READ_AHEAD
/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/ram-build/bin/qwen36_fp16_profile_c62_final \
  /opt/data/models/Qwen3.6-35B-A3B-NVFP4 \
  --qwen35-activation-storage fp16 --qwen35-kv-cache fp16 \
  --qwen35-draft-kv-cache fp16 --qwen35-moe-activation nvfp4 \
  --tuning-dir "$APXINF_FP16_FUSED_RECIPES" \
  --prefix-tokens 16384 --input-tokens 4096 --max-new 1024 \
  --kv-capacity 21507 --mode mtp --warmups 2 --repeats 5 \
  --profile-phase none --tokens-output /absolute/task-owned/tokens.json
```

安全入口检查使用仓库环境 wrapper：

```bash
APXINF_CUDA_ARCH=sm_101 APXINF_CUDA_ARCH_CUTLASS=sm_101a \
bash crates/apxinf-cuda-new/test-new.sh test --release -p apxinf-cuda-new --lib \
  fp16_conv_prepare_causal_literals_and_graph -- --ignored --nocapture --test-threads=1
```

在独立进程加 `APXINF_FP16_GDN_CONV_READ_AHEAD=0` 运行相同检查验证原 loader。
[结构化结果、每轮计时、配置、产物与证据 SHA](fp16-gdn-conv-read-ahead-20261216.json) 保存完整复现信息。证据索引位于 `devlocal/fp16-thoru-opt/reports/c62-*`。
