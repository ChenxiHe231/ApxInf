# AIOS：原生 FP8 全长度覆盖与工具失败归因

本轮完成固定 Thor-2 配置下的 **1～65,536 全整数 M 原生 FP8 GEMM 执行覆盖**，
配方从 1,994 增至 **1,997**。两个业务失败的初始原因，是此前私有 demo 驱动
遗漏原镜像的模拟车机和新闻文件交接；此前把这些失败用于正常业务质量门禁不够严谨，
本报告更正这一点。另确认了 AIOS 错误信息丢失和模型回复不忠实于失败状态的问题。
**没有完整模型 TTFT、TPOT 或端到端改善比例，也未完成正常业务闭环验收。**

数据基线 Final `1a4dd5a7c50067a285d61e4df7853017d2493467`；计算源码、原生库、
checkpoint、动态 FP8 KV、采样和冻结精度阈值均未改。证据见
[紧凑清单](evidence/aios-native-fp8-domain-fixture-20261207.json)，配方身份见
[manifest](../../configs/tuning/nvidia/thor-sm110/cuda13.2-cublas13.4/aios-dynamic-fp8-kv-64k/manifest.json)。

## 覆盖修复及其边界

目标是消除 FP8 GEMM 因 recipe 恢复失败而走 FP8→BF16 展开计算的情况。
动态 FP8 **KV cache** 的量化与 prefill BF16 view 属于另一条路径，不能把后者
当作 GEMM 展开 fallback。范围复用检查的是物理算子契约和可恢复配置，不是 prompt 文本。

原包有 894 个族×M 恢复缺口，另有三个精确记录刻意选择慢展开路径。
本轮将八条已验证的原生精确锚点纳入范围复用、重新测量替换三个慢记录，
再补一个实际缺口锚点。不是逐 prompt 或逐长度生成配方。

| M,N,K | 记录 | 最终配置 | 用途 |
|---|---|---|---|
| 6644,512,2048 | `2cd27fccfe94b4ea` | `2 2 1 1` | 替换慢展开，可作范围锚点 |
| 4664,2048,4096 | `800b3578b736702d` | `2 2 1 0` | 同上 |
| 4459,2048,4096 | `2d9089c1ca271b3b` | `2 2 1 0` | 同上 |
| 27720,2048,4096 | `6a8af3a11e248cd` | `2 2 1 2` | 新范围锚点 |
| 27889,2048,4096 | `b14ae701a7fb5d99` | `2 2 1 5` | 修复实测切换慢点，仅精确使用 |
| 29604,2048,4096 | `9ee576f54b380834` | `2 2 1 4` | 同上 |

最终 1,963 GEMM +34 通用 Attention recipe，两个索引及一个排除清单，
共 2,000 个数据文件。GEMM 主索引 1,961 条，两个性能修复仅作精确记录。
没有修改计算实现、重命名 key 或绕过设备/库兼容域。

| 验证 | 实际范围 | 结果 |
|---|---|---|
| 原生 prepare | 13 族、593,928 次：9 个 target 族 M=1..65536；2 个 teacher 族 M=1..2048；2 个 speculative 族 M=1..4 | API 错误、fallback、FP8 非原生选择均为 0 |
| 最终包实际 enqueue | 4 个 FP8 族，每族全部整数 M=1..65536，共 262,144 次 | 执行错误、fallback、展开选择均为 0 |
| 全输出数值与安全 | 22 个窄幅/宽幅 FP8 case；cuBLAS 全输出及每例 128 个 Float64 点积 | 原冻结阈值通过，Graph 重放逐位一致，全输入只读、输出保护区通过 |
| 算子性能边界 | 筛查 1,241 个尺寸，173 个尺寸做 10 轮确认 | 两个新增明显慢点已用精确记录修复 |
| 冻结模型请求回归 | 两份历史轨迹，共 51+40 次实际生成 | 与上一交付路径逐条回复、工具调用及 token 用量一致；fallback、流/API、未注册工具及参数 Schema 错误均为 0 |

完整 prepare 扫描时为 1,995 条；其后仅增加两个不参与范围复用的精确性能记录，
两条各自恢复、执行、数值检查通过，并纳入最终 1,997 条包的全整数 FP8 执行扫描。
全整数执行耗时约 633.5 秒，使用常量输入、每 M 三个解析输出采样、逻辑输出后
256-byte 保护区及输入只读采样。**这不等于每种输入数值都做了全输出精度证明**；
全输出随机输入检查仅覆盖上述 22 个代表/边界 case。

四个实际 FP8 族的 `(N,K)` 分别为 `(512,2048)`、`(8192,2048)`、
`(4096,2048)`、`(2048,4096)`。长度变化引起的 prefill/append M 全部覆盖；
每个 prompt 长度不是只对应一个 GEMM。声明仅适用于该模型纯文本 batch=1、
NVFP4 MoE、动态 FP8 KV、Graph/full GDN、原生 MTP、输入上限 65,536、
输出上限 4,096、KV 容量 69,635 及包内固定物理契约。
不能推广为任意模型、batch、多模态、设备、库或配置均无 fallback。

## 性能解释

对照为上一交付包在同一 Spec 下所选的有效配置；准备过程在计时之外，
每个候选计时前各自两轮预热，候选顺序交替，调优与筛查分进程。
确认测量每候选 10 轮，以下为 CUDA event 区间中位数，包含提交间隙，不是纯 kernel 时间。

| M（N=2048,K=4096） | 新范围锚点初选 ms | 最终精确修复 ms | 原交付原生配置 ms | 慢展开 ms |
|---:|---:|---:|---:|---:|
| 27889 | 1.77549 | 1.10637 | 1.100655 | 6.9011 |
| 29604 | 1.834305 | 1.182575 | 1.183665 | 7.27848 |

在已测切换点，修复后未留下此次新增的明显回退。其它原生配置仍有调优空间，
**原生快路径覆盖不代表每个 M 都选中了全局最快算法**。未逐长度做正式性能 A/B，
不能宣称任意 M 都无任何性能波动。也没有用算子倍率推算模型 TTFT/TPOT/E2E 收益。

91 条冻结请求来自有缺陷的历史测试环境，适合作为计算路径回归检查，
不是正常业务闭环或正式性能基线。这里的 51/51、40/40 是相对上一交付路径；
历史报告的 47/51、39/40 是相对更早的 fixture 回复，两种比较不能混用。

## 导航：设备缺失、错误丢失和回复失实

固定镜像 `sha256:ffe4205d9cce5e783689c52c2fb231a7ed1cde4d8e49be44daba7e7a1584c908`
的 `/opt/aios-prec/run-live.sh:57` 会启动 `fake_ivi.py` 并等待注册。
此前私有 `full_demo_local.py` 只启动 API，遗漏了这一步，因此实际日志报：
`No connected device supports tool 'navi_start', target_device=None`。
这是测试环境没有执行设备，并不是 GEMM 算错。

随后还有独立的错误传递缺陷：

1. `/app/aios/server/routes.py` 约 249 行构造 `ToolExecResponse` 只传 `success/data`，
   错误只留在 `data.error`；`schemas.py` 中顶层 `error` 默认为空串。
2. 镜像的 `aios-bridge/lib/types/index.js` 约 78 行在失败时只读取顶层 `error`，
   所以真实失败传给模型时只剩 `failed: `。
3. `harness/adapter.py` 的成功判断主要解析 JSON；该文本不能得到明确 false，
   进度显示也缺少明确失败标记。最终回复未经工具结果一致性校验直接返回。

隔离容器（network=none）实证：没有模拟车机时同一次 API 调用失败；启动原
`fake_ivi.py`、确认注册后，同样 API 调用成功并有 `navi.start` 模拟 RPC。
将错误同时放入顶层字段后，原 bridge 会保留具体错误原因。
这里只调用模拟设备，没有真实导航动作。

保持同一导航输入与采样，仅把 `failed: ` 换成详细失败文本或结构化失败，
当前 ApxInf 的两次生成均不再明确说“已导航到加油站”，但仍没有清楚告知失败。
因此补齐错误信息有帮助，**还不能宣布模型行为已修复**。
镜像内的 API/bridge 错误契约目前是定位结论，本仓库未冒充已修复上游 AIOS 服务；
应由该服务保留 success=false 和具体 error，并对动作完成声明做状态核对。

## 飞书：新闻 mock 的前置文件遗漏

`/opt/aios-prec/mock_mcp.py` 约 179 行的发送 mock 强制读取
`/opt/aios-prec/news_to_forward.txt`。文件缺失时，不管调用参数是否合法，
都会返回 `no prior news to forward`。
原镜像 `capture.py` 约 429 行在新闻场景后，把**实际新闻回复**写入该文件。
此前私有驱动绕过原套件时漏掉了这项交接；不能把持续重试认定为算子精度不合格。

同一合法参数、同一隔离 mock：文件缺失必失败；交接实际新闻回复后返回模拟成功。
本仓库新增 fixture 准备助手，恢复上述两项原套件步骤：仅可操作显式标为
simulation 的容器，新闻内容必须来自实际模型响应；拒绝未标记的容器。
network=none 集成验证通过，新闻字节完全保留，没有替换模型答案或向外发送消息。

## 官方参考是否也有类似问题

对两次实际失败历史分别用完整官方 Transformers 40 层、已审查的 ModelOpt/
部署适配和动态 FP8 KV **自然生成至 EOS**。输入/历史/seed=0、temperature=1、
top_k=20、top_p=0.95、max_tokens=4096 相同，不是 teacher forcing。
前缀复用驱动先对既有官方 case 校验：40 层 prefix 与40 层 append 的末 64 个
状态及首步 logits 均逐位一致。官方源码及适配哈希见证据 JSON。

| 冻结失败输入 | 官方参考实际回复 | 结论 |
|---|---|---|
| 导航，32,901 输入 token，生成 51 token | “导航先去加油站”，继续给后续建议 | 没有同样明确说已导航成功，但也没有明确告知工具失败 |
| 飞书，31,765 输入 token，生成 258 token | 承认两次报错、找不到播报记录，提议改用 Slack 私信 | 仍有违背用户指定渠道的质量问题；Slack 工具在113项注册表内，并非编造工具 |

参考生成出的 Slack 调用**没有执行**。这只比较两条固定历史的回复，
不是完整官方参考驱动的 AIOS 闭环，也不证明参考或 ApxInf 所有输出正确。
已有证据未定位出导致这两个业务失败的 FP8 GEMM 算术缺陷。

## 使用与复现

推荐使用 [受检启动器](../../scripts/run_qwen35_aios_fp8_server.py)，显式传入已编译
服务与现有 checkpoint。它默认使用仓库中的配方包，加载权重前检查所有数据文件
SHA256、native build、checkpoint config 及实际设备/CUDA/cuBLAS 兼容域。
`--check-only` 只检查，不加载模型；不匹配时拒绝启动，避免误用不兼容包。

```bash
python3 scripts/run_qwen35_aios_fp8_server.py /absolute/apxinf /absolute/checkpoint --check-only
python3 scripts/run_qwen35_aios_fp8_server.py /absolute/apxinf /absolute/checkpoint
```

这两行是部署示例；受检启动器的实际启动分支通过拦截 exec 验证命令和环境，
没有用它另跑一次完整模型。实际 Thor-2 的检查通过；native build 不匹配、
设备属性不匹配、损坏配方、缺失索引四类负例均在模型加载前拒绝。
构建请沿用原源码/工具链，源码相同不自动代表二进制 namespace 相同。

模拟 demo 使用以下步骤，真实设备服务不要启用 simulation 标记：

```bash
AIOS_DEMO_SIMULATION=1 scripts/run_qwen35_aios_online_container.sh http://MODEL_HOST:8000/v1 /absolute/timeline
# 容器启动就绪后，在另一个终端执行；YOUR_CONTAINER 默认是 aios-qwen35-range-online：
python3 scripts/prepare_qwen35_aios_demo_fixture.py init --container YOUR_CONTAINER
# 新闻场景完成后，用实际 /v1/process JSON 响应准备转发 mock：
python3 scripts/prepare_qwen35_aios_demo_fixture.py news --container YOUR_CONTAINER --response /absolute/news-response.json
```

索引与文件检查不需要 GPU：

```bash
python3 scripts/build_gemm_range_index.py configs/tuning/nvidia/thor-sm110/cuda13.2-cublas13.4/aios-dynamic-fp8-kv-64k --check
python3 scripts/build_gemm_range_index.py configs/tuning/nvidia/thor-sm110/cuda13.2-cublas13.4/aios-dynamic-fp8-kv-64k --operator attention --check
```

实际扫描源码及四族契约保存在 [检查程序](checks/native_fp8_domain_20261207.cpp) 和
[输入契约](checks/native_fp8_families_20261207.tsv)，与已执行版本逐字节相同。
在匹配设备、库与 native archive 上，先取得板上统一锁并按现有资源守卫设定/恢复频率，
编译以下诊断驱动；不要并行运行多个 GPU 作业。`NATIVE_ARCHIVE` 是既有原生静态库，
`BUILD_OUT` 是其生成头文件目录；无需重编译 CUDA 内核或复制权重。

```bash
g++ -std=c++17 -O2 -Icrates/apxinf-cuda-new/native/include -Icrates/apxinf-cuda-new/native -I"$BUILD_OUT" -I/usr/local/cuda/include doc/qwen35-thoru/checks/native_fp8_domain_20261207.cpp "$NATIVE_ARCHIVE" -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcublasLt -lcublas -lcudart -lcuda -ldl -lpthread -o /absolute/work/native-domain-audit
/absolute/work/native-domain-audit execute-sweep /absolute/recipe-bundle doc/qwen35-thoru/checks/native_fp8_families_20261207.tsv /absolute/work/results.tsv 65536
```

检查结果必须同时核对 262,144 行 prepare 和 262,144 行 EXEC、4族各65,536次、
status=0、选择 `2,2,1,*`、summary 无 `source=fallback`，并检查包前后哈希不变。
单次 event 采样不作为正式性能结果。

## 未完成与资源收尾

仍未完成：修正 fixture 后由真实模型驱动的完整正常业务闭环、AIOS 上游错误契约修复、
真实 IVI 动作验收，以及同输入/配置、零调优/零 fallback 的正式 2预热+5测量模型 A/B。
当前 `performance_result=false`、`model_quality_accepted=false` 保留；
新增 `native_fp8_coverage_accepted=true` 仅表达声明域内的原生执行覆盖。

没有复制模型、venv 或重编译 CUDA；9 个 GPU 资源守卫均恢复频率并释放锁，
GPU 无遗留计算进程。保留紧凑清单与约 200MB 以内原始证据，原始证据到期日
2027-01-06；旧生产配方、观测源码和权重未改。详细占用及最终收尾见证据 JSON。
