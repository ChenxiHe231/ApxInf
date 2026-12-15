# Thor-U FP16 输出 gate 向量访存 — 2026-12-16

相对 C46 `b4898ce6`，正式 **Prefill 时延降低 0.85%**。
每线程读取 data/gate 各一个 16 字节向量，独立计算 8 份原 FP32 sigmoid/除法，
保留原 FP16 舍入后原地写回。未改变权重、量化格式、KV、数学表达式或公开 API。

## 模型正式对照

Thor-U SM101/14 SM，CUDA/驱动 12.8、cuBLASLt 120804，同一启动。
GPU 1530MHz、CPU 最低 2601MHz、EMC 未锁频且策略相同；三把统一锁、40GiB 大页池。
初始 KV 16384＋新增 4096＋输出 1024；激活、target/draft KV、卷积状态 FP16，
递归状态 FP32，原 FP8/NVFP4 投影不变，MTP depth 3、Graph 开启。

双方各 2 次预热、5 次测量，候选先于基线，与短测顺序相反；同一最终候选 ELF。
正式计时关闭 NVTX/profiler、调优与 fallback；131＋74 配方逐字节不变。

| Native 中位数，ms | C46 | C47 |
| --- | ---: | ---: |
| Prefill，新增 4K＋首 token | 598.070083 | 593.004722 |
| Decode，后续 1023 个间隔 | 9005.593202 | 8991.828239 |
| 每轮 Prefill＋Decode | 9603.690321 | 9582.105507 |

合计中位数观察到降低 0.2248%。
Prefill 五次范围：基线 596.112–599.740ms，
候选 590.277–594.908ms。
合计五次范围：基线 9597.017–9605.333ms，
候选 9578.311–9591.454ms。
合计按每轮相加后取中位数，排除权重加载、初始 16K 构建及服务层开销。
短测 2＋3：Prefill 降低 1.555%、合计降低 0.0562%。
Decode 差异在两种顺序下方向不同，不将其归因于本项优化；其 GPU kernel 数学未改变。
不跨版本叠加百分比。

## 数据路径和适用域

data/gate 均为 FP16 `[4096,16,256]`，data 原地更新，每次逻辑读 64MiB、写 32MiB。
原实现每线程处理一个元素，65536 个 256 线程 CTA；新实现为 8192 个 CTA，
每线程处理 8 个元素并合并访存，逐元素保留 `float(data)/(1+__expf(-float(gate)))` 和最终 FP16 舍入。
它是 attention 的 sigmoid 输出 gate，未改为 GDN 的 SiLU gate。

仅在 FP16、16777216 个稠密元素、两份绑定均按 16 字节对齐、SM101/14 SM 时启用。
`APXINF_FP16_OUTPUT_GATE_VECTOR=0` 使用原分派；其他尺寸、设备、BF16 与较低对齐视图保持原路径。
无新分配、资源缓存或配方，设备查询开销包含在模型计时中。

最新 C46 时间线中该算子 10 次约 8.144ms，是算子预算而非关键路径占比。
私有 2＋3 筛选，三组变化输入的冷/热态均约 771–772→393–395µs，改善约 49%，
按 10 次估算约 3.77–3.79ms。每次都从只读原始输入重置 data；reset 与 128MiB 驱逐在 event 计时外。
event 区间包含 Graph 供给开销，不称为纯 kernel 时间，且不替代模型验收。

## NCU 与实际 Prefill NSYS

配对 NCU 仅采一个实际 gate kernel，application replay、cache-control/clock-control none，
独占板卡且保持相同频率。模型新 kernel 的 976 个机器码/控制字与它完全一致。

| 指标 | 原算子 | 向量访存 |
| --- | ---: | ---: |
| GPU 时间，µs | 760.896 | 361.760 |
| SM throughput | 33.42% | 54.14% |
| MCC GPU read | 32.39% | 68.15% |
| MCC GPU write | 12.20% | 25.80% |
| 执行指令计数 | 21,788,898 | 12,465,873 |
| 寄存器/线程 | 16 | 25 |

指令减少和更高有效带宽支持访存组织的解释；数学工作未删除。
SM throughput 不是 FLOP/MFU，MCC 读写分别报告、不相加，也不是完整阶段利用率。
原五份 split/gate GPU 函数逐字一致；144 个推理对象中其余 142 个字节不变，
两个 arch-check 对象不参与推理链接，GEMM/Attention namespace 不变。

实际完整 Prefill 恰好替换 10 次 gate，kernel 区间并集
8.177152→3.521632ms。
其余 1372 个可见 kernel、45 种完整 XYZ/资源配置和调用次数一致，NVTX 阶段计数一致。
Graph 级跟踪隐藏的节点不代表消除了计算；插桩时延不替代 native 模型计时。

## 精度、产物和复现

- 24 次 native 运行的完整 1024 token 序列与所有 MTP 字段一致；18 份快照/回滚完整记录与已接受 C29 逐项一致。
- 公共默认与关闭路径共 48 组检查，使用两字节视图强制原 GPU 算子作为对照，覆盖原地完整位值、变化输入 Graph、相邻尺寸、BF16、只读 gate 与边界；包含 NaN/Inf、signed zero、subnormal。独立 CPU 有限值检查保持冻结的 2 ULP 上限。
- 最终模型 ELF：`5511bbedefddc6449a1bc27e45862637dce7bf7f4a825789d59bcef7032be509`；协议 ELF：`73cbcc342d978aa8bd95d5c4df4559855d4591be10a658759b1aa41bb8d13478`。
- 接受 native cache：`a3f34ce30fc9a402e15f1f6d2ef3a0293540eb4d8582a4df8574f398eb72dcc6`。12 份原始 profiler 文件均已本地 SHA 核对，保留至 2027-01-15。
- 完整命令、源文件和产物 SHA、配方域、范围、资源恢复记录见同名 JSON；复现遵守统一板级锁和相同频率/大页策略。

仅声明上述单个 Thor-U 场景；未跑完整 15-case、最终 2＋10 矩阵或新的 TRT 独立质量对照。
