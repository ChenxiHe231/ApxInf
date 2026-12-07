# AIOS 完整模型参考与 recipe 恢复检查

后续更新见 [整模型质量追踪](AIOS_FULL_MODEL_QUALITY_20261206.md)：同一历史下的
FP8 选择敏感性已定位到非法工具名前缀；另查实 106-tool fixture 的音乐说明
与实际注册能力不一致。本页保留 2026-12-04 阶段记录，不代表最终精度通过。

本轮完成了官方源码参考、同输入逐层状态与 logits 对照，并修复了完整工具表
运行中实际出现的 **3 个 recipe 恢复缺口**。59 条冻结请求的回复内容及 token
数不变，缺配方 fallback prepare 从 **100 降为 0**。

**没有定位到可确认为数学计算错误的 kernel；没有完成完整模型精度验收，也没有
正式 TTFT、TPOT 或端到端收益比例。** 工具表完整时，新路径仍生成了一次
未注册工具名，不能把 XML 能解析或单 GEMM 通过作为模型质量通过。

紧凑结果见 [证据清单](evidence/aios-full-model-reference-20261204.json)。原始请求、
张量、诊断补丁和参考程序保存在本工作树的
`devlocal/recipe-coverage/full-reference-20261204/`；原始张量保留至 2027-01-03。

## 对照身份与参考口径

- Final 复核为 `96c62086b4c12fa5ba6a477dbc7d9afab59e1fcf`；计算产物对应
  合并源码 `3f570423414808c84438dd4be0cbd29d36951f32`。
- 使用同一 Qwen3.6-35B-A3B-NVFP4 检查点、NVFP4 MoE activation、动态 FP8 KV、
  Graph/full GDN、上下文复用和 KV 容量 69635。没有换为 FP16/BF16 KV 的 TRT engine。
- 官方拓扑、GDN recurrence、RMSNorm、RoPE、Attention 和 MoE 的基础实现来自
  [Transformers v5.17.0 固定提交](https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py)。
  板上模型文件与该版本逐字节核对；SHA256 为
  `42b6ca1cd9a2f0754c3dec97f0708dfa7e97e1b6edd9fac88f3139e4e36316c2`。
- 参考显式适配部署的 static FP8 投影和 W4A4 NVFP4；量化/反量化依据
  [NVIDIA ModelOpt NVFP4 定义](https://github.com/NVIDIA/Model-Optimizer/blob/0.44.0/modelopt/torch/quantization/qtensor/nvfp4_tensor.py)。
  融合 FC1 的 FP32 SwiGLU、共享 global alpha、稳定的专家 tie policy、加权 BF16
  slot 和 FP32 顺序归约均单独记录。它不是未经适配的一次 `from_pretrained`。
- 动态 FP8 KV 每 token/head 一个 FP32 scale。prefill 使用 BF16 反量化视图；
  decode 直接用 FP8 payload × FP32 scale，通过官方 eager attention 做 FP32 参考计算。
  不能把 prefill 的 BF16 反量化视图沿用到 decode 来冒充同一计算口径。
- 这是当前量化检查点的完整计算参考，不是另一份未量化权重的真值。不同合法的
  GEMM 累加/缩放位置仍可能经量化和 MoE 放大；不能挑选有利的参考变体下结论。

参考没有调用 ApxInf 的计算 kernel。观测用的模型补丁已从产品代码撤回，诊断
ELF、补丁和输入身份单独保留。所有这些运行均不用于性能计分。

## 同一失败请求的逐层检查

原失败请求为 10512 个输入 token：8099 prefix + 2413 append，seed=0，
temperature=1、top_k=20、top_p=0.95，max_tokens=4096。

官方 tokenizer 复现了相同 token 数；按检查点重新 lookup 的 embedding 与实际
服务逐值相同。独立实现的 counter RNG/sampler 复现了归档新旧 logits 的首 token。
参考重跑的初始 logits 逐位一致。不是更换 seed、改 greedy 或替换模型输出。

检查覆盖：

- prefix 和 append 的全部 40 层输出；30 层 GDN 的 conv/recurrent state；
  10 层动态 FP8 K/V payload 和 scale。
- 原 55-token 失败历史的每一步 logits。新路径的 55 次采样全部复现原输出。
  teacher forcing 只用于保持诊断历史相同，不作为实际生成质量通过。
- 错误参数头之前和之后的全部层 hidden、Graph GDN bank 及动态 FP8 KV。
  独立参考状态对照有 800 项，全部为有限值；这不等于数值精度阈值通过。
- native 观测开关前后 54 行 decode logits 逐字节相同。原有 KV prefix 的
  payload/scale 在 append 后不变，没有在这些检查中发现越界写入或缓存污染。

首个新旧数值差异仍是第 0 层 static-FP8 GDN QKV，M/N/K=2413/8192/2048。
其稀疏舍入差异和 F64 操作数核对见
[原始投影证据](AIOS_RECIPE_NUMERICS.md)。本轮追加后，第 0 层 GDN recurrent
新旧相对 L2 为约 `2.87e-8`，conv tail 相同；差异随后传播。不能把“最先不相同”
直接写成“最先算错”。

官方参考实际生成 34 token，XML 合法，但使用了该旧输入工具表中不存在的
高德工具，因此不能当作业务正确答案。在固定的 `<parameter=lang` 历史后，
直接 FP8 KV 参考对 `>` 的概率约为 0.00423，对 `=` 约为 0.26159；同一随机抽样
选择的是 `2`。这没有证明新 recipe 精度通过，也不足以证明某个算子算错。
旧前缀本身并未提供相关工具 schema，应先分清输入、模型语义和计算精度。

## 修正完整 demo 的验收输入

旧 50 条冻结请求每条只有 28 项内置工具，缺少高德、博查、瑞幸、飞书等 MCP
schema；历史里已经有未注册工具调用。它可保留作错误路径回归，不能作为正常
完整 MCP demo 的质量或性能验收 fixture。

保留镜像 MCP 脚本和 schemas，重新运行同一组 12 个用户场景后，模型实际看到
106 项工具。两边真实模型回复驱动后续流程，没有注入参考回复来固定分支。
下单、消息发送等有副作用的服务使用镜像内已核实的无网络 mock。

| 检查 | 原 b08 | 最新服务 + 准备库 |
|---|---:|---:|
| 完整用户场景 | 12 | 12 |
| 实际模型调用 | 56 | 59 |
| XML/SSE 格式错误 | 0 | 0 |
| 回复中的未注册工具调用 | 0 | 1 |

新路径的剩余错误为 `mcp__cloudmusic__cloud_music_my_playlists` 未注册。
不能因为 SSE 未报错就把它计为正确；已有 lenient parser 未被放宽。
设备导航等外部/模拟服务失败也单独保留，两边都没有被标为全部业务目标成功。
两边后续请求和输出长度不同，这不是正式性能 A/B，不能计算改善比例。

新增 `scripts/validate_aios_fixture.py` 将 fixture 完整性、回复协议、历史中的
未注册调用分开报告，**明确不评估模型数值精度、业务成功或性能**。例如：

```bash
python3 scripts/validate_aios_fixture.py /ABS/PATH/corpus.json \
  --require-tool-prefix mcp__amap__ --require-tool-prefix mcp__bocha__ \
  --require-tool-prefix mcp__luckin__ --require-tool-prefix mcp__lark__
```

该命令拒绝旧 50 条 fixture；新 106-tool fixture 有效，但仍正确报告新路径的
一次未知工具名。注册完整并不自动等于模型回复正确。

## 三个实际恢复缺口与修复

| M | N | K | 原运行中 fallback prepare |
|---:|---:|---:|---:|
| 4459 | 2048 | 4096 | 40 |
| 4664 | 2048 | 4096 | 40 |
| 6644 | 512 | 2048 | 20 |

这三处是 static FP8 投影，不是动态 FP8 KV 量化算子。已有 M 邻域的几何覆盖
没有确保实际候选可恢复；几何覆盖和 provider restore 必须分别验收。

只读 interposer 已核对具体原因：M=4459/4664 借用的 M=4096 记录、M=6644
借用的 M=6656 记录都存了 cuBLASLt heuristic **序号 7**。实际这三个 M
请求 8 个 heuristic 时只返回 **7 个**，合法序号为 0..6，因此恢复失败后
进入 cuBLAS。序号不是能任意跨 M 复用的稳定算法标识；距离窗口
`abs(donor_M - M) <= max(256, M/8)` 只是候选资格，不能保证该序号存在。
这不是 FP8 KV 的 shape 分桶规则，也不能通过放宽精度阈值解决。

在独立进程为这些真实 M 准备 key 后，只新增这三个精确记录。最终选择
`1 1 1 0`，与实际 fallback 使用的 cuBLAS/BF16 无损展开计算方式相同。
没有把它伪装为原生 FP8 加速，没有改 namespace、阈值、seed 或 parser。
其余 1986 份记录保持原样。

新增 `gemm-range-exclusions-v1.txt`，将三个修复 key 排除在 range donor 之外，
原 range index 字节不变。精确命中仍有效，相邻长度不因此换数值路径。
更新后的 `build_gemm_range_index.py --check` 会验证该约束，planner 也不会把
exact-only 修复当作额外区间覆盖。**必须一并保留生成的 index 和 exclusion 文件；
原生 runtime 不直接读取 exclusion sidecar，删除 index 后的目录扫描不具备此约束。**

用完全相同的 59 条请求、配置和顺序重放：回复 payload 与 token 数 **59/59 相同**，
fallback prepare **100 → 0**，运行前后配方哈希不变。未知音乐工具调用也保持不变，
因此这个修复不能被计为模型精度修复或正式性能收益。

目标输入域仍为 1..65536；MTP teacher-forcing 的相关 BF16 族最多 2048 行，
speculative/verify 族最多 4 行，不能机械地把所有族都扩到 64K。
原有 82 个准备、86 个恢复 case 的二进制及记录身份未变，64K 证据复用。
没有穷举每个整数 M 的 provider 恢复，更没有据此宣称全部上下文模型精度通过。

## 交付与未完成项

recipe 包共有 1989 份记录，包含三个 exact-only 修复；原生 build ID 仍是
`gemm-kb1-e6cb7011a92e22f8de45cfabcc3883e3`，必须配合配套分支的服务使用。
包与 manifest 在工作树的 `devlocal/recipe-coverage/full-reference-20261204/delivery/`。

仍未完成：一次未注册音乐工具名的模型质量问题、冻结完整模型精度准入指标，
以及通过正确性之后的正式性能 A/B。本轮没有以兼容库改变输出、放宽阈值、
改变采样或增加格式约束来宣称这些项目已解决。
