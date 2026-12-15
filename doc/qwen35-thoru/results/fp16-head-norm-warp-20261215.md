# Thor-U FP16 Head RMSNorm 按行组织 — 2026-12-15

相对 C34 `3f3b4454`，正式 **Prefill 时延降低 2.40%**。
每个 warp 处理一行、用寄存器保留输入，消除跨 warp 的共享内存归约与 barrier，
保留原加法树、FP16 舍入和原地调用。此项是执行组织优化，未改变权重、量化格式或 KV 精度。

## 模型正式对照

Thor-U SM101/14 SM，CUDA/驱动 12.8、cuBLASLt 120804，同一启动
`058042cc-3b08-4bd0-8d49-3398ca109b47`。GPU 1530MHz，CPU 最低 2601MHz，
EMC 未锁频、策略相同；三把统一板级锁、40GiB 大页池。初始 KV 16384＋新增 4096＋输出 1024，
逻辑容量 21507、物理容量 21632。激活存储、target/draft KV、卷积状态 FP16，递归状态 FP32；
原 FP8/NVFP4 投影及权重不变。MTP depth 3，Graph 开启，`VERIFY_GRAPHS=0` 仅关闭额外自检。

双方各 2 次预热、5 次测量，候选先于基线，与短测顺序相反；使用同一最终二进制。
正式计时关闭 profiler/NVTX、调优和 fallback；131 个模型配方与 74 个协议配方逐字节不变。

| Native 中位数，ms | C34 | C36 |
| --- | ---: | ---: |
| Prefill，新增 4K＋首 token | 613.353 | 598.616 |
| Decode，后续 1023 个间隔 | 8983.421 | 8993.422 |
| 每轮 Prefill＋Decode | 9596.104 | 9592.908 |

Prefill 五次范围为基线 608.864–616.735ms、候选 598.029–599.486ms，无重叠。
Decode 观察到增加 0.111%，本项未改动其 GPU 数学，变化未归因。
合计中位数仅降低 0.0333%，五次范围有重叠，不宣称稳定的整段请求加速。
合计是每轮两阶段相加后取中位数，排除加载、初始 16K 构建及服务层开销。
短测双方各 2 warm/3 measured：Prefill 降低 1.955%，Decode 增加 0.094%，合计降低 0.0323%。

## 为什么选择该热点

既有 C34 时间线中，Q Head RMSNorm 10 次约 12.078ms，K 10 次约 1.529ms。
原实现每个 256 列 head 使用 256 线程，八个 warp 分别归约，再经共享内存合并。
这些时间作为筛选预算，不能直接视为关键路径占比。

新实现每个 warp 持有一行的 8 组寄存器值，依次重现原八棵 32-lane 加法树；
随后把八个 partial 放在 lane 0…7，其余为零，重现原最终归约。
`rsqrtf`、归一化到 FP16、`1+weight` 到 FP16、最终乘法到 FP16 的位置均不变。
四个 warp 共用 128 线程 CTA，无 CTA barrier 或共享内存 partial。
先载入全部输入再写回，支持现有 `head_rms_norm(data, weight)` 的原地调用。

只在 FP16、width=256、rows=65536 或 8192、epsilon=1e-6、SM101/14 SM
使用新内核，`APXINF_FP16_HEAD_NORM_WARP=0` 可关闭。其他域使用原分派。
没有新增公开 API、配方、内存分配或执行缓存；符合尺寸时查询当前设备属性，开销计入模型结果。

私有探针 2 warm/3 measured，实际原地调用，输入 reset 和每次冷态前的 64MiB 驱逐均在计时外：
Q 冷态 1122.378→296.270µs，K 冷态 145.392→43.032µs。
两者按各 10 次估算约 9.285ms 串行节省，仅作筛选，不当作模型收益。
其外部 event 区间包含 Graph 供给开销，不标为纯 kernel 时间。

## 配对 NCU 与实际模型 NSYS

同一合成输入、原地调用，reset/驱逐在 capture 范围外，application replay 单 kernel：

| 指标 | Q 原实现 | Q 新实现 | K 原实现 | K 新实现 |
| --- | ---: | ---: | ---: | ---: |
| GPU 时间，µs | 1119.680 | 293.600 | 145.056 | 42.016 |
| SM throughput | 58.75% | 82.35% | 56.70% | 72.09% |
| MCC GPU read | 11.00% | 41.99% | 10.57% | 36.66% |
| MCC GPU write | 7.99% | 31.30% | 0.01% | 0.03% |
| barrier stall | 17.57% | 0.00% | 17.00% | 0.00% |
| L2 requested bandwidth，GB/s | 59.98 | 228.70 | 58.08 | 200.41 |
| 寄存器/线程 | 16 | 32 | 16 | 32 |
| 动态共享内存/CTA | 32B | 0B | 32B | 0B |

更高吞吐与 barrier 消失支持线程组织和寄存器缓存的解释；逻辑输入输出范围不变，
不宣称 DRAM 字节减少。SM throughput 不是 FLOP/MFU，MCC read/write 也不是完整阶段利用率。
K 的 DDR 写百分比很低不代表没有写输出，它可能主要经过缓存。
新内核 528 个机器码/控制字与该 NCU 探针一致；原 39 个 MLP GPU 函数逐项一致。
144 个链接对象中 142 个字节不变，两份 MLP 对象变化；两个 arch-check 对象不参与推理链接。
GEMM 和 Attention namespace 均未改变。

实际完整 Prefill 的配对 NSYS 恰好替换 20 次 head norm：Q 10 次、K 10 次，
区间并集 13.583→3.306ms。
其余 1362 个可见 kernel、44 种完整 XYZ/资源配置及次数均一致，阶段 NVTX 计数一致。
Graph 级时间线隐藏的节点不能推断为消除了计算；其余路径由源码、对象/机器码与模型输出共同核验。
NSYS 插桩时间不替代正式 native 时延，也不把 kernel 节省强行等同于整体收益。

## 精度、复现及未验证范围

短测 10 次、正式 14 次生成的全部 1024 token ID 和每个 MTP 字段精确一致：
332 rounds、996 proposals、1328 verified rows、692 accepted tokens、162 bonus tokens。
原 18 项 target/draft 状态协议的完整 JSON 行与冻结基线一致；它们使用小上下文，
大尺寸 head norm 的精度由独立完整 GPU 逐位测试和 16K＋4K＋1K 输出共同覆盖。

私有 32 项检查覆盖两个尺寸、两种 epsilon、四组输入及原地/非原地，完整输出逐位一致。
维护的 L3 检查有 16 组输入，各 3 次原地 Graph 重放及一次非原地调用，
以相邻 65537/8193 行旧路径作完整 GPU 参考。覆盖只读性、guard、2 字节对齐视图、
零、subnormal、最大有限值、NaN/Inf；CPU 原加法树沿用 2 FP16 ULP 界限。
原 zero-centered norm 两项 GPU 测试也通过，没有放宽冻结门槛。

```bash
# 已持有板级租约、固定频率和大页池；双方独立进程
APXINF_REQUIRE_RECIPES=1 APXINF_NVTX=0 \
APXINF_QWEN35_CUDA_GRAPHS=1 APXINF_QWEN35_VERIFY_GRAPHS=0 \
APXINF_QWEN35_MTP_FIXED_DEPTH=3 \
"$RUN/ram-build/bin/qwen36_fp16_profile_c36_final" \
  /opt/data/models/Qwen3.6-35B-A3B-NVFP4 \
  --qwen35-activation-storage fp16 --qwen35-kv-cache fp16 \
  --qwen35-draft-kv-cache fp16 --qwen35-moe-activation nvfp4 \
  --tuning-dir "$RUN/recipes-c17-fixed-model" \
  --prefix-tokens 16384 --input-tokens 4096 --max-new 1024 \
  --kv-capacity 21507 --mode mtp --warmups 2 --repeats 5 --profile-phase none
```

`RUN=/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214`，另设
`APXINF_FP16_FUSED_RECIPES=$RUN/recipes-c17-fixed-model`、`APXINF_FP16_FUSED_PREPARE=0`。
最终 ELF SHA256 `d0ef75fd306e9ac591838aefc9009222846ae6aa16db813853caf6a94fa3dc58`；
基线 `qwen36_fp16_profile_c34_final` 的 SHA256 为
`7a912c900f57f14283dbb6bd6d51de9a3f77b7694820bae2a7b066ded5a8f324`。
helper 源码 SHA256 `46b7ec05221d5fe1a319ce1fcb56928d6f8ba7824005b7302638274219f00d42`。
L3 检查：`cargo test --release -p apxinf-cuda-new --test fp16_head_norm -- --ignored --nocapture --test-threads=1`，须板级租约。

[结构化结果](fp16-head-norm-warp-20261215.json) 保存每轮时延、原始 NCU/NSYS 的 SHA256、
配方/产物身份和资源恢复收据。原始证据保留至 2027-01-14；租约均恢复时钟及大页池。
当前 native cache、源码、模型/测试 ELF 保留复用，没有复制检查点。
本次未重跑完整上下文矩阵、最终 2 warm/10 measured 或独立模型质量评估。

此前 C35 比较现有 FP8 Tensor Core GEMM：CUTLASS 冷态回退 5.37%，cuBLASLt 冷态仅改善 0.96%，
均未达冻结性能门槛，未接入产品或计为收益；没有继续 tactics sweep。
C19/C20 侧流权重预取仍保留无收益结论。
