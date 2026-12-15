# Thor-U FP16 Prefill top-8 路由 — 2026-12-15

相对 C31 `a475a486`，正式 **Prefill 降低 3.22%**，
Prefill＋Decode 合计降低 0.11%。将 256 个专家的完整排序替换为
每 warp 一行、直接选择前 8 名，保留原 FP32 softmax 求和、并列分数规则及权重舍入。
本项使用按行组织与保序归约；此前 C19/C20 权重预取没有通过性能门槛。

## 正式场景与结果

Thor-U SM101/14 SM，CUDA/驱动 12.8、cuBLASLt 120804，同一启动
`058042cc-3b08-4bd0-8d49-3398ca109b47`。GPU 1530MHz、CPU 最低 2601MHz，EMC 未锁频且策略一致。
统一三把板级锁、40GiB 大页池。初始 KV 16384＋新增输入 4096＋输出 1024，
逻辑容量 21507、物理容量 21632；MTP depth 3、Graph 开启。激活存储、
target/draft KV、卷积状态 FP16，递归状态 FP32；原 FP8/NVFP4 投影、权重与其他参数不变。
`VERIFY_GRAPHS=0` 仅关闭额外一致性自检，原 verifier Graph 保留。

双方各 2 次预热、5 次正式测量；先候选后基线，与短测顺序相反，使用同一最终 ELF。
正式计时关闭 profiler/NVTX、调优和 fallback，131/74 个冻结配方的字节均未改变。

| Native 中位数，ms | C31 | C34 |
| --- | ---: | ---: |
| Prefill，新增 4K＋首 token | 633.301 | 612.934 |
| Decode，后续 1023 个间隔 | 9000.453 | 9010.832 |
| 每轮 Prefill＋Decode | 9634.678 | 9623.691 |

Prefill 五次范围：基线 630.726–636.733ms，
候选 609.020–614.188ms，无重叠。
合计五次范围也无重叠。合计按每轮两阶段相加后取中位数，排除权重加载、
初始 16K 构建和服务层开销。Decode 观察到增加 0.115%，本项未优化该阶段，
该变化没有归因；不宣称 Decode 收益或跨版本累加百分比。
短测各 2 warm/3 measured：Prefill 改善 3.65%，合计改善 0.21%。

## 实现、筛选与硬件指标

原 Prefill 每层使用一块 256 线程 CTA 处理一行并排序全部 256 个专家，40 次路由
在已有 NSYS 中合计约 25.1ms。它是筛选预算，不能把重叠 kernel 时间直接当关键路径占比。
新实现每 warp 处理一行，每个 lane 持有 8 个 logits，执行 8 次带 ID tie-break 的最大值选择。
指数逐元素计算，分母仍按专家 0…255 的原顺序用 FP32 相加，选中概率仍按 slot 0…7
顺序相加、再归一化。非有限行保留原 bitonic 比较顺序。

仅原有 `routed_moe_route_topk` 接口的 FP16 `[4096,256]`、top-k=8、SM101/14 SM
选择新内核；输出 ID `[4096,8]` 为 I32，路由权重 `[4096,8]` 为 FP32。
其他尺寸、dtype、设备及包含 assignment 构造的接口保留旧实现。没有新增公开 API、
配方、执行会话、GPU 分配或同步。1 行和 4 行未通过预定筛选门槛，未纳入新分派。

私有探针 2 warm/3 measured、交替顺序；每次冷态前驱逐 64MiB，驱逐在计时外。
最终 4096 行 hot 626.306→97.990µs，冷态 633.570→100.052µs，均减少约 84%。
计时为 Graph 内外部 event 区间，包含其供给开销，不标为纯 kernel 时间。

配对单 kernel NCU，同一合成 logits、application replay：

| 指标 | 原实现 | 新实现 |
| --- | ---: | ---: |
| GPU 时间 | 633.600µs | 100.032µs |
| SM throughput | 70.72% | 81.32% |
| MCC GPU read | 1.24% | 7.80% |
| barrier stall | 40.84% | 0.00% |
| 指令数 | 35,983,360 | 6,967,296 |
| 寄存器/线程 | 32 | 40 |
| 静态共享内存/CTA | 3088B | 16384B |

指令减少约 81%，支持消除完整排序与 CTA barrier 的解释。SM throughput 不是 FLOP/MFU，
MCC GPU read 不是完整 Prefill 带宽利用率；更高百分比不能单独证明优化。
新产物的 4880 个机器码/控制字与该 NCU 探针逐项一致，原 12 个 MoE GPU 函数也逐项一致。
144 个推理 native 对象中 143 个字节未变，另两个变化的 arch check 对象不参与链接。
GEMM/Attention namespace 均未改变。

实际完整 Prefill 配对 NSYS：恰好 40 次路由替换，路由区间并集
25.136→3.858ms；
其余 1342 个可见 kernel 的名称、完整 XYZ、寄存器、共享内存与次数完全一致，
阶段 NVTX 计数一致。这里只描述 GPU 时间线；正式模型收益取上方未插桩结果。

## 精度、复现与范围

短测 10 次、正式 14 次完整生成的全部 1024 token ID 与每个 MTP 字段均精确一致，
原 18 项 target/draft 状态协议完整 JSON 行一致。固定工作量为 332 rounds、996 proposals、
1328 target verified rows、692 accepted tokens、162 bonus tokens。
私有 42 项有限值与 24 项非有限值检查完整 ID/F32 权重逐位一致；含只读性、guard 和 CPU 参考。
正式 L3 测试覆盖 22 组输入、每组 3 次变化输入 Graph 重放，使用相邻 4097 行旧路径
作完整 GPU 参考，另有独立 CPU 参考、signed zero、ties、极值、非有限值和最小对齐视图。
原 F32 路由/BF16 combine 测试也通过。GPU 比较没有放宽阈值。

```bash
# 已持有板级租约、固定频率和大页池；正式 helper 的一次独立进程配置
APXINF_REQUIRE_RECIPES=1 APXINF_NVTX=0 \
APXINF_QWEN35_CUDA_GRAPHS=1 APXINF_QWEN35_VERIFY_GRAPHS=0 \
APXINF_QWEN35_MTP_FIXED_DEPTH=3 \
"$RUN/ram-build/bin/qwen36_fp16_profile_c34_final" \
  /opt/data/models/Qwen3.6-35B-A3B-NVFP4 \
  --qwen35-activation-storage fp16 --qwen35-kv-cache fp16 \
  --qwen35-draft-kv-cache fp16 --qwen35-moe-activation nvfp4 \
  --tuning-dir "$RUN/recipes-c17-fixed-model" \
  --prefix-tokens 16384 --input-tokens 4096 --max-new 1024 \
  --kv-capacity 21507 --mode mtp --warmups 2 --repeats 5 --profile-phase none
```

`RUN=/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214`；
另设置 `APXINF_FP16_FUSED_RECIPES=$RUN/recipes-c17-fixed-model`、`APXINF_FP16_FUSED_PREPARE=0`。
最终 ELF SHA256 `7a912c900f57f14283dbb6bd6d51de9a3f77b7694820bae2a7b066ded5a8f324`，
helper 源码 SHA256 `46b7ec05221d5fe1a319ce1fcb56928d6f8ba7824005b7302638274219f00d42`。
基线使用同目录的 `qwen36_fp16_profile_c31_final`，SHA256 `e8310f5283955b5b2450272e932c840633a099ca21b14ceb2dad918eec7d7318`。
正式 L3 检查：`cargo test --release -p apxinf-cuda-new --test fp16_route_top8 -- --ignored --nocapture --test-threads=1`，仍须板级租约。

[结构化结果](fp16-prefill-top8-20261215.json) 保存每轮数据、原始证据 SHA256、namespace、
配方身份及资源恢复收据。原始 NCU/NSYS 保存至 2027-01-14；所有租约恢复频率及原大页池。
源码/最新 native cache/当前 ELF 保留供后续优化复用，没有复制模型权重。
本次未重跑完整上下文矩阵、最终 2 warm/10 measured 或独立模型质量评估。
C32 批量 KV API 未达性能门槛、C33 跨分配二维传输被 CUDA 拒绝，均未接入或计入收益。
