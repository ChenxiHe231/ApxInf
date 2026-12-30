# AIOS recipe 修复：正式性能门禁未通过

> 2026-12-07 后续更正：当前包为1,997条，声明域全长度原生 FP8 执行覆盖已通过。
> 此前私有 demo 驱动漏启模拟车机、漏写真实新闻交接文件，导航/飞书环境失败不能
> 作为 recipe 数学错误或正常业务门禁的证据。官方参考也存在失败信息处理/渠道选择问题。
> [最新覆盖及归因报告](AIOS_NATIVE_FP8_DOMAIN_AND_FIXTURE_20261207.md)包含实际验证与限制；
> 以下保留历史阶段结果，完整正常业务及正式模型性能验收仍未完成。

2026-12-04 补充：旧 50-call fixture 缺少 MCP schema，不能直接代表完整业务
质量。官方源码整模对照、106-tool 实际运行和 3 个恢复缺口的修复见
[完整模型参考检查](AIOS_FULL_MODEL_REFERENCE.md)。正式性能验收仍未通过。

`31f6f2d6e7432423bd5487fb8941e8966a9de21c` 已推送至
`ChenxiHe231/ApxInf:codex/aios-recipe-coverage`。
目前没有可接受的完整 demo TTFT、TPOT 或端到端加速百分比。
正式计时在正确性门禁停止，未执行计划的 5 轮正式测量。

后续 [BF16 / FP8 数值定位](AIOS_RECIPE_NUMERICS.md) 已找到首个分叉：
追加 M=2413 的第一层 FP8 GDN QKV 从 cuBLAS fallback 换为原生 FP8 Lt。
完整投影仅 122 / 19,767,296 个输出不同，且新结果在这些位置更接近 F64；
模型 logits 仍明显分叉，工具输出可靠性未修复。不能把协议失败直接当作
新 kernel 算错，也不能据此绕过模型门禁。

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
后续已取得原始生成文本：参数头本身畸形，解析器拒绝正确。
另查明测试目录挂载遮住了 MCP 脚本和 schema，原捕获含大量 unknown-tool
错误，不能当作正常 MCP 业务 demo 基线。详见下文检查结论。

失败预热及 AIOS 随后的错误重试耗时全部排除，不作为性能结果。
依照工作区先正确性、后正式计时的门禁，先解决这条可重现错误再继续计时；
零 recipe fallback 本身不能证明可用的模型收益。


## 检查结论：生成语法错误与测试挂载错误

这两类问题已分别复现。没有放宽解析器、修改采样种子或将失败流算成成功。

### 原始生成文本已经损坏

直接调用模型导出原始 token 文本，在固定轨迹第 10 条请求中得到：

```text
<parameter=lang=zh-CN
</parameter>
```

参数头缺少 `>` 和正常的值区间；解析器取到的“参数名”包含后续关闭标签，
因此报 `invalid parameter name`。此前 44 条响应中另一条失败请求的真实参数头为
`<parameter\taddress>`（`\t` 为实际制表符），缺少 `=`，对应
`expected '<parameter='`。两条原始生成的 token 数分别为 55、69，与失败服务记录一致。

复用已编译模型库和原生实现，没有重编译 CUDA 内核。完整前 10 条回放与
只执行首条前缀缓存准备、再执行目标请求，得到逐字节相同的畸形输出。
这排除了把 SSE 分片或错误包装误当成生成语法错误的解释。

同一诊断二进制、输入、seed=0、Graph、NVFP4/动态 FP8 KV 下，只切换库：

| 选择 | 目标生成 token | XML 解析 |
|---|---:|---|
| 当前诊断程序 + 旧 recipe 库 | 89 | 通过 |
| 同一诊断程序 + 准备库 | 55 | 畸形参数头，拒绝 |

第一行不是原始 b08 服务：当前代码仍含新的范围复用逻辑，不能把它与
原始服务的 63 token 结果混为一谈。这组对照只证明配方选择会改变生成轨迹。
不同实现/累加顺序下，固定随机种子也不保证相同的 logits 或采样结果；
尚未据此确认某个 kernel 数值错误，更未确认 KV 内存或 recipe key 错配。

进一步只撤掉某一量化族的新增记录、保留其兼容旧库/缺省路径，检查同一请求：

| 单族对照 | 结果 |
|---|---|
| BF16 族恢复旧选择 | XML 可解析 |
| FP8 族恢复旧选择 | XML 可解析 |
| NVFP4 族恢复旧选择 | 仍失败，原始文本与准备库逐字节相同 |

这是单一冻结请求的定位实验，允许诊断性 fallback，不能作为性能数据或全域
精度结论。它把后续优先检查范围缩到 BF16/FP8 投影选择及其相互作用，
没有定位到唯一的错误 kernel。

也直接将真实原始文本交给旧解析器和仓库已有 JSON 兼容补丁
`2455829f09327a6ad2fbc04993cb9ea77b3edb1e` 的解析函数：两者都拒绝这两种
畸形 XML，均能接受旧库对照的 XML。已有 JSON 兼容补丁不覆盖此问题。

### 测试启动脚本遮住了 MCP 资源

旧启动方式把整个日志目录挂载为 `/opt/aios-prec`，该目录在镜像里还存有
`rr_mcp.py`、`mock_mcp.py` 和 `schemas/`。实际检查表明旧挂载下三者全部
不可见；镜像 MCP 配置又引用这些路径。原固定语料的 36 个去重工具名/参数
返回项中，30 项为 `Error: unknown tool ...`。这些数是去重语料项，不是工具
实际调用次数。unknown 条目也可能包含模型生成了错误工具名；挂载缺陷
是独立证实的问题，不等于已解释每一条工具错误的全部原因。

已经新增修正后的 [启动脚本](../../scripts/run_qwen35_aios_online_container.sh)，
只挂载两个输出位置：

```text
TIMELINE_ROOT/detailed   -> /opt/aios-prec/detailed
TIMELINE_ROOT/current_tag -> /opt/aios-prec/current_tag
```

离线 Docker 冒烟检查确认镜像脚本和 schema 保留、标签可读、日志写入可见。
另实际完成 Luckin/Lark/CloudMusic 三个 mock MCP 的 initialize 和 tools/list，
分别读到 8/1/12 个工具 schema；没有发起网络或业务工具调用。
这验证的是挂载与 mock 初始化，不是修正环境后的完整业务 demo。

原 12 步/50 次调用语料保留为错误路径回归材料，不应继续用于宣称正常业务
完整 demo 的性能收益。改挂载本身也不会把旧冻结输入的畸形 XML 自动修好。
先建立 MCP 可用、schema 和工具返回有效的冻结测试，再验证配方下的真实
输入/logits 与工具调用有效性，才能恢复正式 2+5 对比。

[本轮诊断证据](model-microbench/evidence/recipe-protocol-diagnosis-20261203.json)
记录同程序换库、三个量化族定位、两版解析器结果、输出 SHA 与资源恢复。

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
