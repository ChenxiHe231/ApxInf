# Final 上游小修复与 Thor-2 配方重建（2026-12-08）

两项代码已分别合入 Final：

| 提交 | 内容 | 验证 |
| --- | --- | --- |
| `64868dc6e3dc1d01baec8c23adb45e2986bf1873` | 上游 #170：没有候选或只有一个 BOS/EOS 候选时，避免复制完整词表；歧义情况保留原选择规则 | Tokenizer 17 项测试通过 |
| `20281649e194b6b9b1e4ffe3be55071803830912` | 从上游 #212 仅移植 RMSNorm + precomputed RoPE 的 backing allocation 留存修复与回归，避免 capture 钉住 arena lease | `rope_precomputed` 四项 GPU 测试通过 |

没有引入 #208 的 Graph-replay autotuner，也没有修改本轮 native kernel、候选编号或数学定义。
配方重建使用同一 Final 源码和冻结的程序产物；新包是显式选择的功能/形状验收包，
没有替换原默认包，也没有声明模型加速。

## 配方范围与结果

新目录：
`configs/tuning/nvidia/thor-sm110/cuda13.2-cublas13.4/aios-dynamic-fp8-kv-64k-20261208`。

- Thor-2：SM110 / 20 SM，显式编译 `sm_110a`；CUDA toolkit 13020、runtime/driver 1302、cuBLASLt 130401。
- Qwen3.6-35B-A3B-NVFP4，NVFP4 MoE 激活、动态 FP8 KV；输入上限 65,536、输出上限 4,096、KV 容量 69,635。
- 1,581 个本轮测量生成的配方：1,563 GEMM + 18 普通 Attention 契约。没有复制旧配方文件或替换旧 namespace。
- GEMM 构建 ID：`gemm-kb1-cc31b9241c0598330dcf1f542de84f21`；Attention：`attention-kb1-a301c3816f5503c0e397622f19b8f496`。

13 类 GEMM 的声明域：9 类目标模型投影/router/shared expert 各 `M=1..65536`，
2 类 MTP teacher forcing 各 `M=1..2048`，2 类 speculative 投影各 `M=1..4`，
共 593,928 个不同 Spec。普通 Attention 的 18 个契约单独重测，
其中 query=1 的 4K decode bucket 实际恢复/执行了全部 4,096 个长度；
不据此宣称普通 Attention 的完整 64K 覆盖。

首轮全域扫描发现 1,227 个长度会回退。补测以下四个原生 FP8 锚点后，
受影响三类各 65,536 个长度复查均无回退：

| M | N | K |
| ---: | ---: | ---: |
| 28848 | 512 | 2048 |
| 9293 | 4096 | 2048 |
| 5617 | 8192 | 2048 |
| 28492 | 8192 | 2048 |

随后四类 FP8 GEMM 均实际执行每个整数 `M=1..65536`：262,144 次 prepare、
262,144 次 enqueue，全部为原生 FP8 `provider2 / implementation2 / version1`，
无 API 错误、无运行时 fallback，常量输入抽样误差为零，输出红区检查通过。
这是完整形状恢复/执行证据，不能替代全输入精度或模型业务验收。

## 路由数值准入

只按算子计时选优的初版，在 8 个模型 case 中有一个 `scalar-unseen-257` 输出摘要改变。
重复诊断结果稳定；仅替换 BF16 `[M,2048] × [2048,256]` router 一类为原路径，
即可恢复该 case 的原摘要。没有通过放宽阈值接受初版。

最终对该类的全部 152 个锚点重新测量当前候选，再独立计时原已验证的数值选择，
并完成精度、Graph 与独立恢复。以路由数值一致性作为准入，
最终采用原已验证选择；它不保证是本轮计时最优。93 条记录相较初版选择发生变化。
文件仍由当前 native 引擎生成真实 key，未复制或改名旧 cache key。

路由更新后重新扫描该类全部 65,536 个长度，无回退。FP8 配方字节及范围索引完全未变，
因此复用前述 262,144 次 FP8 执行证据，未重跑不受影响的 GPU 矩阵。

最终有效精度集合包含 245 个不同的 family/M case：有符号、非周期的伪随机可表示输入，
NVFP4 非均匀 A/B block scale，完整输出对照独立 BF16 cuBLAS，另检查至多 128 个不同 FP64 点。
冻结阈值为 `max_scaled ≤ 0.08`、`relative_l2 ≤ 0.05`、`cosine ≥ 0.9999`；
本集合实际误差均为零，Graph 输出逐位一致，完整输入只读及输出红区通过。
初版的路由精度结果已由最终 152 个路由 case 替代，未将重合 case 重复计数。

## 模型恢复验证

关闭 autotune，在独立进程分别验证原包和新包。最终 8 组输出摘要全部与原包一致：

| Case | 前缀 | 新输入 | 输出 | Scalar |
| --- | ---: | ---: | ---: | --- |
| scalar-8 | 0 | 8 | 8 | 是 |
| mtp-8 | 0 | 8 | 8 | 否 |
| scalar-unseen-257 | 0 | 257 | 8 | 是 |
| mtp-teacher-boundary-2049 | 0 | 2049 | 8 | 否 |
| scalar-64k | 0 | 65536 | 8 | 是 |
| mtp-64k | 0 | 65536 | 8 | 否 |
| mtp-append-at-64k | 61440 | 4096 | 8 | 否 |
| mtp-64k-plus-4k | 0 | 65536 | 4096 | 否 |

没有调优或 fallback，验证前后配方哈希不变。此处使用显式 synthetic shape plan，
不等同于真实服务器 prefix-cache 命中、正常 AIOS 业务闭环或物理 IVI 验收。

本轮没有正式模型性能 A/B。包含加载、capture、输出等开销的诊断总耗时，
原包约 96 秒，计时初版约 96 秒，路由修正后约 276 秒，存在需要后续解释的变慢信号；
不能把这些诊断耗时当成 TTFT/TPOT 或加速结果。`performance_result=false`、
`model_quality_accepted=false` 保留，新包不作为已验收加速优化，也不切换默认配置。

## 使用与复现

构建必须使用与包一致的架构，并遵守工作区统一锁与磁盘规则：

```bash
APXINF_CUDA_ARCH=sm_110a APXINF_CUDA_ARCH_CUTLASS=sm_110a APXINF_NVCC_PARALLELISM=2 \
  cargo build --locked --release --features qwen35-cuda,server
python3 scripts/run_qwen35_aios_fp8_server.py /absolute/apxinf /absolute/checkpoint \
  --recipe-dir /absolute/aios-dynamic-fp8-kv-64k-20261208 --check-only
```

显式使用新包时去掉 `--check-only`。原默认目录保持原状；本包不能套用到 Thor-U。

实际测量/检查源码保存在 `checks/retune_gemm_20261208.cpp`、
`checks/retune_attention_20261208.cpp`、`checks/retune_stable_router_20261208.cpp`，
以及原有 `checks/native_fp8_domain_20261207.cpp`。
`recipe_*_20261208` 输入文件分别固定全部 GEMM/Attention 契约、精度集合、路由集合与完整域。
GEMM 行格式为 `family_id` 加 recipe-v11 的 28 个 op 字段；域文件多一列 `maximum_m`。

在匹配的 native archive、生成头文件目录和 CUDA 库上，用 C++17 编译这些检查程序。
链接参数与 [原生域检查说明](AIOS_NATIVE_FP8_DOMAIN_AND_FIXTURE_20261207.md) 相同。
`retune-gemm tune` 使用空目录实测；路由再用 `stable-router BANK CONTRACTS OUT BASELINE_BANK`
独立重测并按数值准入选取，随后合入当前 key 的新测量文件并重建索引。
`restore` 和 `precision` 使用新进程且不调优；Attention 的 `restore` 另检查完整 4K bucket。
任何重新测量仍需完整域/模型检查，不能假定未来的计时选择与本次相同。

紧凑证据和实际产物 SHA256：
[final_upstream_recipes_20261208.json](results/final_upstream_recipes_20261208.json)。
原始证据在 Thor-2 的个人 `work/tokenizer-graph-recipes`，包括首次失败、四个补测、
路由隔离与重测记录；原始诊断数据保留至 2027-01-07。没有复制模型权重或新建 venv。
