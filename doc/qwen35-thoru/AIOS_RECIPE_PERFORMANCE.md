# AIOS recipe 修复：正式性能门禁未通过

`31f6f2d6e7432423bd5487fb8941e8966a9de21c` 已推送至
`ChenxiHe231/ApxInf:codex/aios-recipe-coverage`。
目前没有可接受的完整 demo TTFT、TPOT 或端到端加速百分比。
正式计时在正确性门禁停止，未执行计划的 5 轮正式测量。

## 固定对照与观察

对照原始 Final `b08c3faf` 与修复提交的归档二进制，分别使用冻结的旧 recipe
库和准备库。两边均为 Thor-2、NVFP4、动态 FP8 KV、Graph/full GDN、
69635 KV 容量、上下文复用、checkpoint sampling 和 max_tokens=4096。
固定同一份 12 步/50 次模型调用轨迹，显式 seed=0；输入包含原始工具返回、
时间文本和 schema。真实执行模型生成，参考 SSE 只用于保持 AIOS 工具分支一致。
服务及 AIOS 加载时间单独排除，计划为每版 2 轮预热、5 轮测量、整轮交替。

基线首次预热完整通过 50 条流，输入 token、复用 token、输出 token 数均与
原始捕获一致。修复版前 9 条流通过，第 10 条导航调用失败：

| 字段 | 观察 |
|---|---|
| 逻辑输入 | 10512 tokens |
| 复用前缀 | 8099 tokens |
| 新增 Prefill | 2413 rows |
| HTTP 状态 | 200 |
| 流内错误 | `tool protocol error: invalid parameter name in tool call` |
| 同一请求直接重放 | 错误复现 |
| 内部生成 token | 原版 63，修复版 55 |
| 修复版诊断中的 recipe fallback | 0 |

错误出现在生成之后的工具协议解析，代码位置为
[tool_calling.rs](../../crates/apxinf-serving/src/tool_calling.rs#L214)。
尚未取得出错的原始参数文本，不能据此断言是生成格式变化、解析兼容性，
还是数值差异导致的质量问题。未把成功绕过此错误当作正确性修复。

失败预热及 AIOS 随后的错误重试耗时全部排除，不作为性能结果。
依照工作区先正确性、后正式计时的门禁，先解决这条可重现错误再继续计时；
零 recipe fallback 本身不能证明可用的模型收益。

## 对上一份记录的更正

重新审计上一轮修复版完整重放的所有 SSE：44 条模型响应均为 HTTP 200，
其中 **6 条流实际带有 `expected '<parameter='` 错误**，成功流为 38/44。
原版 50 条流未发现 SSE 错误。此前“44 次模型请求全部成功”的表述不准确，
已在维护记录中撤回；HTTP 200、timeline 完整及零 GEMM fallback 都不足以
单独判定完整 demo 成功。

上轮算子范围、只读性、Graph 和合成长度验证继续作为各自范围内的证据；
35%/41% 的两条请求短筛选不能扩写为完整 demo 的正式收益。
当前 TTFT、TPOT、端到端正式对比结果均为 **未获得有效结果**。

## 复现证据与资源

[维护证据](model-microbench/evidence/recipe-performance-gate-20261203.json)
记录二进制、固定请求、原始错误流和控制器回执的 SHA。
私有请求/回复位于工作树 `devlocal/recipe-coverage/formal-20261203/`；
板上记录位于个人目录 `work/aios-recipe-coverage/run-20261203/formal-20261203-02/`。
不得把包含用户上下文和工具参数的原始请求加入 Git。

原库和准备库（含索引）前后校验和一致。我方模型服务、AIOS 容器及代理已退出；
控制器在释放共享锁前恢复频率，回执记录无残留 GPU owner、无清理错误。
另一个任务随后获得板锁；没有停止其任务或为诊断重复编译原生内核。
