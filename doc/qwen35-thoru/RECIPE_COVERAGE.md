# Qwen3.6 AIOS recipe 缺口与 64K 范围

2026-12-04 已在最新 Final 基线上重新完成准备和恢复检查，交付 1,986 条配方。
最新结果、配套源码与使用方式见 [本轮准备报告](RECIPE_PREPARATION_FINAL_20261204.md)。
该结果仍不代表完整模型正确性或正式性能验收通过；下文为上一轮记录。

适用配置：Qwen3.6-35B-A3B-NVFP4、NVFP4 MoE、动态 FP8 KV、单卡
Thor（SM110a）、CUDA Graph/full GDN。调查基于 Final
`b08c3faf01bb1933f727e22ef3044ea00e3c4b3d`。FP8 KV 与投影 GEMM
的精度是两回事；本模型同时执行 FP8、BF16、NVFP4 GEMM。

**后续更正：** recipe 零 fallback 已核实；完整 AIOS 成功验收未通过。
此前 44 条 HTTP 200 响应中有 6 条 SSE 流错误，不能称为全部模型请求成功。
正式性能对比在正确性门禁停止。后续还确认旧测试挂载遮住了 MCP 脚本/
schema，原轨迹含大量 unknown-tool 错误，不代表正常业务 demo。见
[性能门禁与诊断报告](AIOS_RECIPE_PERFORMANCE.md)。

## 实际缺口

原始服务与原始 recipe 库执行完整 AIOS 流程：12 次 AIOS 请求、50 次模型
HTTP 请求，均成功。GEMM 日志记录 19,500 次 fallback **准备事件**，涉及
447 种日志可见合同、9 种几何族。这不是 kernel 次数，也不能据此推算耗时占比。

| GEMM | fallback 准备次数 | 原因 |
|---|---:|---|
| FP8 unit-scale 投影 | 6,240 | 冷启动/追加长度落在已有 M 锚点的复用窗口之外 |
| BF16 router、GDN a/b 等 | 7,140 | 缺精确 recipe，原代码未开放这类范围复用 |
| NVFP4 shared expert | 6,120 | 缺精确 recipe，原代码未开放这类范围复用 |

全部日志可见 shape 与归因见 [447 条缺口记录](model-microbench/evidence/recipe-fallback-shapes-20261203.csv)。

代表实际尺寸为冷启动 M=8099、追加 M=477/687，及其它工具返回后变化的
长度。原始 FP8 库的 M=4 到 4096 之间有大缺口。Attention 本次未产生通用
recipe fallback 日志：动态 FP8 KV 走模型专用小批量/后缀 attention 路径，
不能套用静态 attention 的 4096 bucket 来解释。

## 修复与支持域

保留精确 recipe 优先、完整 family key、策略/设备/库/布局检查和实际 Spec
的 provider prepare。扩展 M 邻域复用到普通 BF16/F32 累加及 sf_vec=16 的
NVFP4 block GEMM；排除可原地重排的权重、其它 numerics 和融合语义。
不把借用配置写成虚假的精确 recipe。旧库只通过源码指纹白名单兼容，
没有关闭 build identity 检查。

对请求 M、供体 D，现有窗口为：

```text
abs(D-M) <= max(256, floor(M/8))
```

每个 namespace 最多尝试最近的 16 个供体。除 M 和明确认可的 build alias 外，其余 key
字段保持相同，包括 N/K、精度、量化、scale 合同、布局、对齐和 workspace。
这不是固定的 2K/4K bucket，也不保证邻近配置是该长度的最快配置。

依据真实调用链分析，默认文本配置的 13 族分为：

| 族 | (N,K) | M 域 |
|---|---|---|
| FP8 target 投影 | (8192,2048)、(4096,2048)、(512,2048)、(2048,4096) | 1..65536 |
| BF16 target/router | (1,2048)、(32,2048)、(256,2048) | 1..65536 |
| NVFP4 shared expert | (512,2048)、(2048,512) | 1..65536 |
| BF16 MTP teacher forcing | (2048,4096)、(512,2048) | 1..2048，受内部 chunk 限制 |
| BF16 MTP proposer/materialization | (8192,2048)、(2048,512) | 1..4 |

M 表示本次实际处理的行数：冷启动对应输入 chunk，复用对应新增后缀，
固定 Decode/verifier 对应 1..4。不能把每一族都扩成虚构的 64K M 域。
KV 的实际长度另由 prefix+suffix+已生成 token 决定。
服务上限为 65536 输入、4096 输出时，物理容量预留 69635（含 3 lookahead）。

范围分析使用窗口的精确整数反函数，检查所有 1..65536 的几何覆盖，
只为缺口生成少量锚点。GPU 调优使用实际热点及代表锚点，不枚举全部 M。
几何覆盖不是可恢复性证明：独立验证发现 FP8 (N8192,K2048) 在
M=16383/16385 时邻居配置不可恢复；周边扩展验证又发现 (N2048,K4096) 的 M=24001。
已增加这三个实测锚点及周边验证。
规划器包含这三个已知的 Thor/CUDA 配置边界。

另修复短 prefix 的 Graph 缓存生命周期：4-row 临时 Prefill 原先可能占用
固定 verifier 的持久投影执行缓存，随后因绑定地址不同导致 capture miss。
现在只有 session 持有的 Decode/verifier scratch 可缓存这类执行。

## 准备与验证方法

先构建 `qwen35_recipe_prepare`，在已持有共享板锁的会话执行以下步骤。
权重和 recipe 使用绝对路径；复制/硬链接现有库到个人目录，保留原库。
规划器需要包含相关族的已测 seed 库；它不能凭空生成空库的配置。

```bash
cargo build --release -p apxinf-model --no-default-features \
  --features qwen35-cuda --example qwen35_recipe_prepare

python3 scripts/plan_qwen35_recipes.py \
  --recipes "$RECIPE_DIR" --binary "$PREPARER" \
  --current-build gemm-kb1-e6cb7011a92e22f8de45cfabcc3883e3 \
  --compatible-build gemm-kb1-bb23d65e2247664ba58ac5c3284fd7bb \
  --checkpoint "$CHECKPOINT" --observed-log "$SERVER_LOG" \
  --max-input-tokens 65536 --max-output-tokens 4096 \
  --plan tuning-plan.json --report geometry.json

"$PREPARER" "$CHECKPOINT" --plan tuning-plan.json \
  --tuning-dir "$RECIPE_DIR" --autotune
python3 scripts/build_gemm_range_index.py "$RECIPE_DIR" --operator gemm
python3 scripts/build_gemm_range_index.py "$RECIPE_DIR" --operator attention

# 独立进程，不开 autotune；held-out-plan 包含未调优长度及边界。
"$PREPARER" "$CHECKPOINT" --plan held-out-plan.json \
  --tuning-dir "$RECIPE_DIR" --allow-range 2>restore.log
```

这些 build ID 只适用于本修复对应的原生源码；后续源码变化应重新核对，
不能任意添加兼容 alias。规划器检查传入 build 字符串是否存在于二进制，
但这不替代对 alias 的源码审查。

plan 格式：`{"kv_capacity":69635,"cases":[{"id":"append",
"prefix_tokens":8099,"input_tokens":477,"output_tokens":8,"scalar":false}]}`。
每个 case 重置模型状态，再执行 prefix、suffix 和指定输出长度；scalar=false
显式走 greedy/MTP。真实服务的 sampling 配置另由 AIOS 请求决定。

验收必须核对日志中 **零 `source=fallback` / `fallback-after-tune`**、
确实存在算子诊断，并核对 recipe 与索引前后 SHA 不变。`--allow-range`
成功退出本身不保证无 fallback。默认不带此选项是 strict exact-only，
会有意拒绝范围复用；不能用 strict 模式验证 serving 的范围覆盖。
更新库后重建索引并重启服务，避免进程内旧索引掩盖新记录。

## 验证口径与限制

覆盖 BF16/NVFP4 独立有符号 oracle、非平凡 scale、只读输入/权重/scale、
输出边界、64K、Graph replay；另检查 FP8 odd-M、原有 NVFP4 冻结 reference、
strict 拒绝和旧 namespace 精确恢复。模型侧包含短 prefix、scalar/MTP、
未调优长度、64K 冷启动/追加和输出尾部验证，完整 AIOS 再单独重放。
最终 AIOS 重放记录 11 个固定步骤、44 次模型 HTTP 200，timeline 完整；
后续逐 SSE 审计发现其中 6 条流错误，成功流为 38/44，完整生成成功结论撤回。
20,370 次 GEMM 准备事件中 fallback 为 0，其中范围恢复 12,870 次。
导航本轮未触发基线额外的追问，不能按两次请求数量比较性能。
新增 742 条实测 recipe，连同原库共 1986 条；原库保持不变，最终服务期间
recipe SHA 不变，索引一致性检查通过。64K 输入 + 4096 输出在 scalar/MTP
均通过无调优、零 fallback 检查。频率已恢复，GPU 无残留任务。

维护证据见 [recipe-coverage 记录](model-microbench/evidence/recipe-coverage-20261203.json)。

默认 AIOS 未显式设温度，继承 checkpoint 的 sampling 配置；因此 scalar
是正常生成策略，不属于 recipe fallback。另用 greedy/MTP 补充验证。

两条固定真实输入的原始服务短筛选（2 轮预热、3 轮测量）显示 native TTFT
降低约 35%/41%；采样输出长度不同，不能据此比较 Decode 或全流程总时延。
这不是正式性能验收。另用最终源码的相同二进制做成对 Nsight 路径诊断：
8099-prefix 后追加 477、再生成 8 token 的捕获区间，原始稀疏库出现
260 次通用 unpack，准备库为 0；未把重叠 kernel 耗时相加当作关键路径占比。
与每个尺寸专门精确调优的最快 prepared 路径相比，
仅用邻近锚点的早期短筛选还慢约 4%–6%；因此保留热点精确调优，范围复用
负责未知长度。不能宣称所有长度都最快，也未完成模型质量完整矩阵验收。

本次板上验证使用 Thor-2；Thor-U 物理链路断开，未在 Thor-U 重跑。
图片、其它精度/布局/策略及多卡需要另行建立支持域，不能套用本记录。
