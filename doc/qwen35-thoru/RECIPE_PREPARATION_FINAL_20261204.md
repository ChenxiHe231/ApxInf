# 最新 Final：动态 FP8 KV recipe 准备结果

2026-12-07 发布更新：当前 1,989 条记录已纳入
[仓库内 recipe 包](../../configs/tuning/nvidia/thor-sm110/cuda13.2-cublas13.4/aios-dynamic-fp8-kv-64k/README.md)。
最新完整 demo 两条路径均无未注册工具调用，但新路径仍有 140 次 fallback；
全域恢复审计仍有 899 个族×M 缺口，完整精度及正式性能未验收通过。
下文是 2026-12-04 历史抽样结果，“覆盖检查通过”不代表全域恢复通过；
旧版 Final 缺少范围复用的说明也仅指当时的 `96c62086`。

更新：完整模型参考、106-tool 实际 demo 和三个新发现的恢复缺口见
[完整模型参考检查](AIOS_FULL_MODEL_REFERENCE.md)。旧 50 条请求缺少 MCP schema，
不能作为正常完整 demo 的质量验收；当前仍有一次未注册工具名，模型精度及正式
性能验收仍未通过。新增精确 recipe 的 59 条重放已做到输出不变、fallback=0。

2026-12-04 已完成配方准备与独立恢复检查。配套源码以最新 Final
`96c62086b4c12fa5ba6a477dbc7d9afab59e1fcf` 为基线，保留已授权的
BF16/NVFP4 长度范围复用、Graph 绑定生命周期修复；合并版本为
`3f570423414808c84438dd4be0cbd29d36951f32`，分支
`codex/aios-recipes-final-20261204`。

**recipe 覆盖检查通过；完整模型正确性及正式性能验收仍未通过。**

## 原 1986 记录阶段的配方与验证

| 项目 | 本轮结果 |
|---|---:|
| 实测 recipe 总数 | 1,986 |
| 复用已有记录 / 新增记录 | 1,986 / 0 |
| GEMM / 保留的通用 Attention 记录 | 1,952 / 34 |
| 完整 key 的 GEMM 族 | 13 |
| 准备 case | 82，fallback=0 |
| 独立、关闭调优的恢复 case | 86，fallback=0 |
| 最新服务的冻结请求重放 | 50，recipe fallback=0 |
| 重放中无 SSE 错误 / 有 SSE 错误 | 49 / 1 |

本轮确实执行了准备流程。原生计算源码与已有配方版本相同，已有精确记录
均可恢复，因此没有重新测量已有配置、编造新记录或重命名 namespace。
新版服务重新构建，旧模型权重、原配方库和归档服务二进制均保持不变。
准备器 ELF 校验为同一份已验证产物，SHA256：
`74c0026b55e10c45c027f4770c7eff3feb61a93decb2d765b8076d0500b22dd6`。
新版服务 ELF SHA256：
`0271990c4dd46c9c51a2516eed89d50929a1aff0cacdb98f37d78527c76705fa`。

准备阶段记录 38,820 次 GEMM prepare；独立恢复阶段 44,911 次，其中
10,173 次通过 M 邻域恢复；实际服务重放 22,710 次，均命中精确/进程内配方。
这些是准备事件计数，不是 kernel 时间或性能提升。
恢复及服务重放期间，recipe 与索引 SHA 均不变。

## 支持范围

本包在 Thor-2、SM110a、20 SM、CUDA 13.2、cuBLASLt 130401 上验证，
配置为 Qwen3.6-35B-A3B-NVFP4、NVFP4 MoE、动态 FP8 target KV、
batch=1、Graph/full GDN、原生 MTP，最大输入 65536、配置输出上限 4096、
物理 KV 容量 69635。

| GEMM 族 | (N,K) | M 域 |
|---|---|---|
| FP8 target 投影 | (8192,2048)、(4096,2048)、(512,2048)、(2048,4096) | 1..65536 |
| BF16 target/router | (1,2048)、(32,2048)、(256,2048) | 1..65536 |
| NVFP4 shared expert | (512,2048)、(2048,512) | 1..65536 |
| BF16 MTP teacher forcing | (2048,4096)、(512,2048) | 1..2048 |
| BF16 MTP proposer/materialization | (8192,2048)、(2048,512) | 1..4 |

区间检查遍历声明域的整数边界，规则为
`abs(D-M) <= max(256,floor(M/8))`，精确记录优先，M 以外的 key 字段不变。
没有 GPU 穷举每一个整数 M，也不声称每个长度都使用最快配置。
区间几何覆盖不等于所有 M 的 provider 可恢复性证明；86 个独立 case
实际检查了奇数/边界 M、MTP chunk 边界、8099-prefix 追加、64K 冷启动和
近容量追加。已知 16383/16385/24001 恢复缺口的实测记录也保留在包内。

本轮新跑的恢复 case 实际输出长度为 1/2/3/4/8。4096 是服务配置上限，
不能把本轮称为新的完整 4096-token 模型质量验收。上一轮长输出证据见
[已有覆盖报告](RECIPE_COVERAGE.md)。

动态 FP8 target KV attention 使用模型专用路径，本轮没有通用 Attention
prepare 报告。34 条通用 Attention 记录随原实测库保留，不宣称本轮均被执行。
图像、其它精度/布局/策略、其它设备/库版本及多卡需要另行准备。

## 使用配方包

文件：`qwen36-thor2-dynamic-fp8-kv-64k-final96-recipes.tar.gz`，202299 字节。
SHA256：
`47bc156f3da10a5359b64c5a4ece28f10cb59bdcb5385677276e4962c3bd3a8d`。
包内含 `recipes/`、两个索引、逐文件 SHA 清单、README 和启动脚本。

**需要使用配套分支构建的服务。** 原版 Final 尚无 BF16/NVFP4 范围复用，
不能仅把这个包放进原版 Final 就认为未知长度不会 fallback。
原生 build 为 `gemm-kb1-e6cb7011a92e22f8de45cfabcc3883e3`，经审查兼容的
父 namespace 为 `gemm-kb1-bb23d65e2247664ba58ac5c3284fd7bb`。
启动脚本会拒绝明显不匹配的原生构建；不能自行重命名包内 key。

解包后执行：

```bash
./run-server.sh /ABS/PATH/apxinf /ABS/PATH/Qwen3.6-35B-A3B-NVFP4 8000
```

本轮 Thor-2 上可直接使用：

```bash
/home/wwxq/users/ChenxiHe231/work/aios-recipe-coverage/run-20261204/delivery/run-server.sh \
  /home/wwxq/users/ChenxiHe231/work/aios-recipe-coverage/run-20261204/build-latest/apxinf_recipe_latest_20261204 \
  /home/wwxq/models/Qwen3.6-35B-A3B-NVFP4 8000
```

脚本固定已验证的精度/Graph/小行数策略，传入绝对 `--tuning-dir`，不开在线调优。
严格 exact-only 模式会拒绝范围复用，不能用它替代本轮 serving 恢复模式。
启动参数、匹配构建拒绝、包内文件完整性及两份索引均已检查。

## 仍未通过的门禁

最新版服务实际生成了全部 50 条冻结请求。第 10 条依旧生成 55 token，
报 `tool protocol error: invalid parameter name in tool call`；其余 49 条流
无错误。没有把 HTTP 200 当作成功，也没有更换 seed、放宽解析器或精度阈值。

该语料含旧 MCP 错误返回，只用于错误路径回归与真实 serving shape 覆盖，
不是正常业务 demo 的验收语料。零 recipe fallback 不代表完整 demo 正确性
通过，亦没有新的 TTFT、TPOT 或端到端改善百分比。

所有本轮 GPU 进程已退出，频率恢复，原库不变。任务新增保留文件约 132 MB，
没有超 1 GiB 单文件或临时下载残留。配方包与清单保留为交付件，原始日志按
30 天保留；不复制模型权重。

[本轮结构化证据](model-microbench/evidence/recipe-readiness-final96-20261204.json)
