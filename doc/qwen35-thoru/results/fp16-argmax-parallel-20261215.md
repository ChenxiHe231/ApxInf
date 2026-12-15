# Thor-U FP16 argmax 并行扫描 — 2026-12-15

相对 `e5f0ea39`，FP16 MTP 路径的选词扫描改为 14 个线程块并行读取，
再用一个 warp 合并结果。16K 初始 KV＋新增 4K＋输出 1024 token 的正式
对照中，**Decode 时延降低 0.80%，Prefill＋Decode 时延降低 0.72%**。
输出 token 和 MTP 工作量完全一致。

## 正式模型结果

同一次 Thor-U 启动、同一资源租约，基线和最终默认启用版本分别
2 轮预热、5 轮测量。SM101、14 SM，CUDA/驱动 12.8，cuBLASLt 120804，
GPU 1530 MHz、CPU 最低/最高频率均为 2601 MHz；EMC 未锁频，两侧策略相同。
40 GiB 大页池，固定配方，禁止调优和 fallback。Graph 开启、verify Graph
关闭、MTP 固定 depth 3，正式计时关闭 NVTX 和 profiler。

激活、target/draft KV、卷积状态均为 FP16，递归状态为 FP32；
FP8/NVFP4 权重格式及有效配方保持不变。

| 原生模型中位数 | C17 基线 | 并行 argmax |
| --- | ---: | ---: |
| Prefill，包含首 token（ms） | 660.579 | 659.156 |
| Decode，后续 1023 个间隔（ms） | 9593.914 | 9517.387 |
| 每轮 Prefill＋Decode（ms） | 10251.946 | 10177.692 |
| TPOT（ms） | 9.378215 | 9.303409 |

候选 Decode 的 5 次结果为 9514.971–9522.229 ms，全部低于基线的
9579.847–9597.856 ms；合计区间分别为 10172.773–10181.261 ms 和
10241.948–10258.435 ms。合计中位数取每轮两阶段之和，再取中位数。
这些是原生 host 阶段时延，排除权重加载、初始 16K 构建及服务层开销。
不将 Prefill 的观测变化归因为本次算子优化，也不跨版本累加百分比。

## 瓶颈与改动

原时间线中 argmax 共调用 2324 次，单次为一个 1024 线程的块，
GPU 时间合计约 101.9 ms。这是诊断预算，不能直接当作已证明的关键路径占比。
代表实例的 NCU 显示 SM 吞吐仅 0.93%、MCC GPU 读吞吐 1.34%，
long-scoreboard 等待 89.28%。这里的低百分比主要伴随扫描并行度不足，
不能据此推断整个模型有同等比例的可用算力。

| 张量/步骤 | Shape | Dtype |
| --- | --- | --- |
| target / draft logits | `[248320]` / `[131712]` | FP16 |
| 可选 shortlist remap | `[n]` | I32 |
| 14 块扫描的临时结果 | 14 个 `{value,index}`，共 112 bytes | F32＋I32 |
| 最终 token ID | `[1]` | I32 |

扫描每次向量读取 8 个 FP16，使用 `14×256` 线程；随后 `1×32` 线程归并。
比较原始列下标后再 remap，相等时选最低原始下标，忽略 NaN，全 NaN
返回第零列；无穷大和正负零保留相同规则。没有更改 GEMM、attention、
GDN 的算术、权重格式或量化精度。

临时空间在准备阶段分配，由 target verify profile / draft scratch 分别持有。
捕获的 Graph 保留临时空间和绑定存储；每次 argmax enqueue 不分配或同步。
设备、尺寸和对齐条件在 native 层选择：当前仅对 SM101/14 SM、上述两种
尺寸和 16-byte 对齐启用，其余走原实现。普通 scalar/prefill 首 token
仍使用原有入口。默认启用；独立进程设置
`APXINF_QWEN35_FP16_PARALLEL_ARGMAX=0` 可关闭。

## 算子与 profiler 证据

包含扫描、归并和两次 launch 的准备好 Graph 算子区间，2 轮预热、3 轮测量：

| FP16 logits 数量 | 缓存条件 | 原版（µs） | 新版（µs） |
| --- | --- | ---: | ---: |
| 248320 | 重复运行 | 56.388 | 9.546 |
| 248320 | 驱逐后 | 139.454 | 14.626 |
| 131712 | 重复运行 | 32.672 | 8.340 |
| 131712 | 驱逐后 | 77.738 | 12.420 |

这些是完整算子 CUDA event 区间，不是纯 kernel 时间，也不替代上面的模型结果。
独立配对 NCU 的扫描实例如下；新版本的归并 kernel 不包含在此 NCU 表中：

| 指标 | 原扫描 | 新扫描 |
| --- | ---: | ---: |
| NCU 插桩时长（µs） | 139.584 | 13.216 |
| SM throughput（% sustained peak elapsed） | 0.93 | 10.80 |
| MCC GPU read throughput（% sustained peak elapsed） | 1.34 | 14.14 |
| Long-scoreboard 等待（%） | 89.28 | 53.27 |
| 动态指令数 | 95781 | 82224 |
| Registers/thread（NSYS） | 16 | 26 |

SM throughput 不是 FLOP 利用率，MCC 读百分比也不是总内存利用率。
新扫描把工作分到 14 SM；active-warp 指标下降不能独立解释为性能回退。
配对 NSYS 中完整两阶段区间为 12.032 µs，其中扫描 9.152 µs、归并
2.112 µs；它们用于解释机制，正式收益采用原生模型计时。

最终实际模型的完整 Decode NSYS 核实，2324 次旧 argmax 全部替换为
2324 次 `14×256` 扫描和 2324 次 `1×32` 归并；其余 84614 次可见计算
kernel、47 种完整 XYZ launch/资源配置完全一致。可见 kernel 总数由
86938 变为 89262；CUDA launch API 增加 2324 次。Graph launch API
13612、async memcpy API 31124 均不变。零预热采集中，cudaMalloc
为 552→553 次，与 draft scratch 首次准备新增一个 workspace 的源码路径
一致；不是每次 argmax 分配。基线沿用已有 C17 trace，只比较次数/资源，
不作跨启动的时长归因。Graph 级时间线不展开内部 Graph 节点。
具体计数及原始报告 SHA256 见 JSON receipt。

## 正确性、产物与复现

私有算子检查 1056 个结果，覆盖 CPU/旧版精确对照、非有限值、相等值、
原始 FP16 编码、remap、尾部、非对齐、只读性、边界和变化输入 Graph。
最终公开 API 的两个 GPU 测试通过，另验证调用方释放 workspace 和绑定
后 Graph 仍持有它们。旧 FP16/BF16 kernel 指令和控制字与基线一致，
新 kernel 与已采集配对 profiler 的版本一致。

144 个 inference native 对象中，仅 sampling kernel 和适配器两个对象改变；
其余 142 个与 C17 一致。两份编译架构探针不进入链接归档。
GEMM/attention namespace 及 131/74 文件配方库均未改变，无重新调优。
两侧全部 14 次生成的完整 token 数组一致：1024 IDs，digest
`13994932f092040a`。每个 MTP 字段一致，包括 332 rounds、996 proposals、
1328 verified rows、692 committed accepted tokens。未放宽数值阈值。
这验证冻结场景的结果和工作量，不代表任务质量评测或完整模型矩阵验收。

最终 ELF SHA256：
`3e71508a4ceb980d36e2f18766abc8dfdd0d33119365e8a79d583742035677ef`。
独立 benchmark driver SHA256：
`46b7ec05221d5fe1a319ce1fcb56928d6f8ba7824005b7302638274219f00d42`。
driver 打印的历史 `source_revision` 不代表此次实际构建版本；采用 receipt
中的基线 commit、13 个源码文件哈希和 ELF 身份。

在同一板级锁、频率和大页池策略下运行，配方准备与正式计时分离：

```bash
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export LD_LIBRARY_PATH=/opt/data/users/ChenxiHe231/work/qwen36-fp16-16k4k1k-profile/run-20261211/lib:/usr/local/cuda/lib64
export APXINF_QWEN35_CUDA_GRAPHS=1 APXINF_QWEN35_VERIFY_GRAPHS=0
export APXINF_QWEN35_MTP_FIXED_DEPTH=3 APXINF_REQUIRE_RECIPES=1 APXINF_NVTX=0
export APXINF_FP16_FUSED_PREPARE=0
export APXINF_FP16_FUSED_RECIPES=/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/recipes-c17-fixed-model
unset APXINF_QWEN35_FP16_PARALLEL_ARGMAX
/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/ram-build/bin/qwen36_fp16_profile_c22_final \
  /opt/data/models/Qwen3.6-35B-A3B-NVFP4 \
  --qwen35-activation-storage fp16 --qwen35-kv-cache fp16 \
  --qwen35-draft-kv-cache fp16 --qwen35-moe-activation nvfp4 \
  --tuning-dir "$APXINF_FP16_FUSED_RECIPES" \
  --prefix-tokens 16384 --input-tokens 4096 --max-new 1024 \
  --kv-capacity 21507 --mode mtp --warmups 2 --repeats 5 \
  --profile-phase none --tokens-output /absolute/task-owned/tokens.json
```

回归测试：`cargo test --release -p apxinf-cuda-new --test fp16_argmax_workspace -- --ignored --nocapture --test-threads=1`，同样通过板级资源租约执行。
新构建应核实实际 backend 身份，不重命名或套用其他 namespace 的配方。

[结构化结果、每轮时延、配方及原始报告哈希](fp16-argmax-parallel-20261215.json)
保存本轮复现信息；原始证据保留至 2027-01-14。此前完整权重与部分权重
的 GDN 侧流预取均回退，未进入产品路径，也未计为本次收益。
