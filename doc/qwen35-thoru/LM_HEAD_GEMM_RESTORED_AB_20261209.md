# Stage All / WMMA 收回统一 GEMM：Qwen 整模型验收（2026-12-09）

**Thor-3 的三组正式 A/B 未见显著回退：标量基本持平，两组 MTP 吞吐分别提高 1.37% 和 1.16%。**

对照原优化 Final `5b451031` 与 `df80e824` 加本次恢复实现。此前 canonical-only 集成的 [4.28–6.05% Decode 回退](LM_HEAD_GEMM_MODEL_AB_20261209.md) 是另一组历史结果，不与本次百分比累加。

## 整模型结果

| 4K 场景 | 原 Final Decode tok/s | 本次 Decode tok/s | 吞吐变化 | 原 TTFT ms | 本次 TTFT ms |
|---|---:|---:|---:|---:|---:|
| lcg4k-scalar | 75.186 | 75.051 | -0.18% | 390.62 | 391.34 |
| lcg4k-mtp | 114.531 | 116.096 | +1.37% | 396.63 | 394.79 |
| text4k-mtp | 131.601 | 133.124 | +1.16% | 402.52 | 401.11 |

预先记录的无回退判据为 TPOT 相对变化的独立 bootstrap 95% 区间上界不超过 2%，并要求输出及完整 MTP 工作计数一致。标量 TPOT 区间跨零，未证明加速；两组 MTP 的区间均低于零。

| 场景 | TPOT 相对变化的 95% 区间 |
|---|---:|
| lcg4k-scalar | [-0.30%, +0.61%] |
| lcg4k-mtp | [-1.99%, -0.63%] |
| text4k-mtp | [-1.81%, -0.43%] |

## 调用与存储

组网始终调用 `ops::gemm`：A 为 BF16 `[M,K]`，W 为 NVFP4 codes、E4M3 block scales 及 live device F32 global scale。权重加载时由后端 `PreparedBlockScaledWeight` 准备配对的压缩表示，完整 head 和 prefix 共享存储；模型不实现 packing 或选择 kernel。GEMM 内部对完整词表 M1 使用原 Stage All、M4 使用原 WMMA，其他 prepared 尺寸使用原 tiled SIMT 分行。小 tail/hot 保留可更新的 canonical GEMM 绑定。

准备后的 head 占 286064640 bytes（272.8125 MiB），预算上限为 512 MiB，launch workspace 为零。相对 canonical-only 集成增加一份压缩存储；原优化 Final 已保留 canonical 与 tiled 两份，因此不是相对原 Final 新增一份完整权重。没有完整 BF16 权重矩阵，也没有将 BF16 激活量化为 FP4。Spec 10 不变，增加物理 layout 6，invalid layout 5 继续拒绝；新构建需要重新准备 GEMM recipes。

## 条件与检查

- Thor-3，SM110 / 20 SM，CUDA/驱动接口 13.2，cuBLASLt 130401；两版使用同一检查点和同一 CUDA 工具链。模型加载不计入生成指标。GPU 范围 315–1575 MHz、CPU governor 等策略未调整，验收前后读取一致；保留 500 ms 频率采样，未宣称全程锁频。
- 每版每场景 2 次预热、10 次正式请求，共 60 次计分。每次消费 4096 输入、生成 1024 token，不复用上下文或按 EOS 提前停止；首 token 归 TTFT，后续 1023 个间隔归 Decode。
- target KV 为 dynamic FP8，draft KV 为 unit-scale FP8；target MoE 为 NVFP4，MTP depth3 / verify4，沿用默认 Thor Graph。标量与 MTP 分别比较，不宣称二者跨模式输出相等。
- 正式进程禁止调优与 fallback，六个 arm 的 recipes 字节均未改变。78 个未改 quant0..4 的已有实测选择仅迁移 build namespace；新增 quant5 形状在独立进程调优。
- 所有同模式重复输出一致，前后输出 digest 及完整 MTP 计数相同。
- 两项 CUDA 算子测试在 Thor-1 CUDA13.0 和 Thor-3 CUDA13.2 均通过；覆盖独立数值 oracle、预算拒绝、共享切片、M17 分行、live global scale、Graph 和 prepared handle 生命周期。
- Thor-3 新增 GEMM 路径 memcheck：0 errors。真实检查点 head 的 M1/2/3/4 与 legacy 全元素 max_abs=0，eager/Graph 与 argmax 一致；独立进程的 strict shortlist/state/rebind 检查通过。
- 固定输入 benchmark 的 `--input-ids` 支持采用前后 ELF 中相同的已测代码，现作为可复现入口保留。输入是 little-endian u32，长度和 vocabulary 范围均校验；坏长度及非法 token 的拒绝检查通过。

初次 Thor-3 链接发现共享 Cargo 原生产物来自另一工作树且缺少 provider，未用于任何模型结果。上述新版本来自隔离目录的完整构建。原 Final 使用既有封存 ELF，正式请求重新测量；前后 benchmark 输入覆盖层 SHA256 完全相同。

## 独立配对 profiler

同一 4K/256、MTP depth3 请求，2 次预热后只采集 1 次请求。两版输出、工作计数及配方均一致。以下为 CUPTI kernel 时间，按 kernel 与 grid 分组；不并入正式模型计时，不相加推断关键路径占比。

| Head 尺寸 | 每版调用数 | 原均值 μs | 本次均值 μs |
|---|---:|---:|---:|
| M4 full vocabulary | 88 | 1288.08 | 1287.62 |
| M1 prefix131072 | 264 | 595.41 | 590.98 |
| M1 tail512 | 264 | 33.19 | 7.46 |
| M1 hot128 | 264 | 33.03 | 6.38 |
| M1 full vocabulary (one prefill sample) | 1 | 1223.62 | 1128.32 |

M4 已恢复原 WMMA，prefix 也使用原 tiled SIMT，耗时维持原水平；小 tail/hot 保留 canonical GEMM 的较短耗时，与 MTP 收益方向一致。M1 完整词表只有一个 prefill 样本，只确认 Stage All 路径，不能作为独立算子加速结论。

## 复现与证据

[逐请求结果、ELF/输入/源文件/recipe 身份、时钟汇总和 profiler 分组](model-microbench/evidence/lm-head-gemm-restored-model-ab-20261209.json)。原始资产位于 Thor-3：

`/home/wwxq/users/ChenxiHe231/work/lm-head-gemm/run-restore-packed-20261209`

```bash
RUN=/home/wwxq/users/ChenxiHe231/work/lm-head-gemm/run-restore-packed-20261209
APXINF_REQUIRE_RECIPES=1 APXINF_FA2_PACKED_GQA=0 APXINF_QWEN35_MTP_FIXED_DEPTH=3 \
  "$RUN/bin/fast-qwen35_mtp_bench" /home/wwxq/public/models/Qwen3.6-35B-A3B-NVFP4 \
  --mode mtp --qwen35-kv-cache fp8_dynamic --qwen35-moe-activation nvfp4 \
  --tuning-dir "$RUN/recipes-after" --prompt-tokens 4096 --max-new 1024 \
  --warmups 2 --repeats 10
```

标量改为 `--mode scalar`；文本 case 添加 `--input-ids "$RUN/inputs/text4k.ids"`（SHA256 `5e7e684a98aafd38c846bb5db8b290fb8b8ae255b42b6f39919a1c40e562480a`）。原版封存 ELF 和 recipes 来源、完整命令及严格性标记见 JSON。当前源码可直接构建含同一输入接口的 benchmark。

结论仅覆盖本次三个 4K 整模型场景，不代表 SM101、其他 KV/上下文、HTTP/AIOS 或质量数据集验收。Thor-1 已完成 CUDA13.0 编译和算子检查，其整模型 A/B 仍待有线网络完成检查点部署，没有混入本文结果。原始 trace 保留 30 天（至 2027-01-08），紧凑证据长期保留。
