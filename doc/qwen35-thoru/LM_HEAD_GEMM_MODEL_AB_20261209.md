# Final lm_head 统一 GEMM：Qwen 整模型 A/B（2026-12-09）

**本次统一 GEMM 集成在三个已测 4K 场景中均有 Decode 回退，未通过性能验收。**

对照修改前 `5b451031` 与修复后的 `54b586a9`。最初接入版本 `95b90cb4` 在 MTP 完整词表/shortlist 切换时发生 prepared GEMM cache miss，无法完成该整模型请求；`54b586a9` 为每个草稿深度和 head 模式分别保留执行会话，并在 head 地址重绑定时清理旧会话。本文新版本包含这项正确性修复，不能把修复本身称为性能收益。

## 整模型结果

以下正式结果全部来自 **Thor-3**；Thor-2 的先行短测单独保留，未跨机器合并。Decode 吞吐按全部计分 token 间隔数/全部计分 Decode 墙钟计算，TTFT 为计分请求中位数。

| 4K 输入场景 | 修改前 Decode tok/s | 修改后 Decode tok/s | 吞吐变化 | 修改前 TTFT ms | 修改后 TTFT ms |
|---|---:|---:|---:|---:|---:|
| lcg4k-scalar | 75.14 | 71.92 | -4.28% | 390.79 | 393.17 |
| lcg4k-mtp | 113.71 | 107.03 | -5.87% | 397.70 | 396.71 |
| text4k-mtp | 131.73 | 123.77 | -6.05% | 400.74 | 400.34 |

TTFT 基本持平，回退集中在 Decode。包括 prefill 的完整生成吞吐也下降：

| 场景 | 修改前完整生成 tok/s | 修改后完整生成 tok/s | 变化 |
|---|---:|---:|---:|
| lcg4k-scalar | 73.12 | 70.06 | -4.18% |
| lcg4k-mtp | 109.01 | 102.88 | -5.62% |
| text4k-mtp | 125.39 | 118.16 | -5.77% |

## 条件和有效性

- Thor-3，SM110 / 20 SM，CUDA/驱动接口 13.2，cuBLASLt 130401；原位使用 `Qwen3.6-35B-A3B-NVFP4` 权重。
- target MoE 使用 NVFP4 激活，target KV 为 dynamic FP8，draft KV 为 FP8 static scale 1；head 保持 BF16 输入和 NVFP4 权重。MTP 固定 depth 3 / verify 4，保留默认 Thor Graph 路径。
- 每个版本、每个场景均为 2 次预热 + 10 次正式请求，共 60 次计分、12 次预热。每次完整消费 4096 输入并生成 1024 token，不复用上下文、不按 EOS 提前结束；首 token 归 TTFT，后续 1023 个间隔归 Decode。
- 模型加载与首次 Graph 准备排除在计分外。GPU/CPU/EMC 策略未调整；按加载及预热时长推定的计分窗口内，500 ms sysfs 采样均观察到 GPU 1575 MHz。CPU 和 EMC 没有锁频。
- 两个版本使用独立封存的 release ELF，复测版本顺序与短测相反；CPU 输入绑定覆盖层在两个 ELF 中相同，只扩展私有 benchmark 的输入 IDs，不改变产品执行代码。
- 所有同模式重复输出完全一致，修改前后同场景输出 digest 一致，两组 MTP 的验证/接受等完整工作计数一致，没有放宽精度或重复一致性要求。修改前基线本身无法通过 scalar/MTP 的跨模式输出相等检查，因此两个模式独立对照，未宣称二者数学行为相同。
- 正式进程关闭在线调优和缺配方回退，配方字节前后不变。未变算子的既有实测选择只做有来源记录的 build ID / Spec 9→10 元数据迁移，kernel/provider/config 选择保持相同；新增 quant=5 的五种实际 head 尺寸在独立进程中真实调优。迁移记录和全部原始选择保留在原始资产中。

## 配对 profiler

独立 Nsight Systems 采集使用同一 4K 输入、256 输出、MTP depth 3；两版本的输出和 88 轮工作计数一致，配方未变。以下是 GPU kernel 均值，**不混入上面的正式模型计时，也不把 kernel 耗时总和当作关键路径占比**。

| Head 尺寸 | 每版调用数 | 修改前均值 μs | 修改后均值 μs |
|---|---:|---:|---:|
| M=4, N=248320, K=2048 | 88 | 1298.03 | 2404.07 |
| M=1, N=131072, K=2048 | 264 | 589.49 | 851.25 |
| M=1, N=512, K=2048 | 264 | 33.06 | 7.43 |
| M=1, N=128, K=2048 | 264 | 32.87 | 6.18 |
| M=1, N=248320, K=2048 | 1 | 1133.79 | 1601.22 |

完整词表 M=4 原先实际调用 WMMA，新 GEMM 路径调用 SIMT；prefix 投影也变慢。小 tail/hot 投影变快，但整模型仍回退。M=1 完整词表在本次 MTP trace 中只有 prefill 的 1 次 Stage All 调用，不能把这一项当作充分的独立 M1 kernel 性能验收。

之前 #268 的算子 A/B 对照的是普通 tiled SIMT 实现；Final 已有 Stage All / WMMA 优化，二者的基线不同。因此之前的算子提升数字不能证明 Final 整模型性能不回退。后续应在统一 GEMM 内部保留/恢复有效的高性能候选，再重新验收。

## 证据与边界

[逐请求数据、版本/ELF/配方哈希、时钟采样汇总及 profiler 分组](model-microbench/evidence/lm-head-gemm-model-ab-20261209.json)。原始日志、封存 ELF、输入哈希和选择迁移来源位于：

- Thor-2：`/home/wwxq/users/ChenxiHe231/work/lm-head-gemm/run-model-ab-20261209`，仅短测与准备/修复验证。
- Thor-3：`/home/wwxq/users/ChenxiHe231/work/lm-head-gemm/run-model-ab-20261209-thor3`，正式复测和配对 profiler。

全部代表短测均出现回退后，没有继续扩大为完整 15-case 验收。结论限于上述三个 4K 整模型场景，不代表 SM101、其他 KV 精度、HTTP/AIOS 或质量数据集验收。首次 profiler 因结束策略终止应用的失败记录仍保留；第二次完整配对采集成功。原始 trace 保留 30 天，紧凑证据长期保留。
