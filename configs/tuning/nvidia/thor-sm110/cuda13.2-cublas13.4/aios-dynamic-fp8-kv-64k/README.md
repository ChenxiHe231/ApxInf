# Thor AIOS 动态 FP8 KV recipe 包

本目录包含 **1,997 条 recipe**（1,963 GEMM、34 通用 Attention）、两个范围索引、
一个精确排除清单。已完成固定配置下 **1～65,536 每个整数 M 的原生 FP8 GEMM 执行验证**：
4 个实际 FP8 算子族共 262,144 次执行，零 fallback、零慢展开选择、零执行错误。
这不是完整模型质量或 TTFT/TPOT/端到端性能验收。

[本轮报告](../../../../../../doc/qwen35-thoru/AIOS_NATIVE_FP8_DOMAIN_AND_FIXTURE_20261207.md)
记录覆盖证据、性能切换点、官方参考结果及此前 demo 测试环境遗漏的更正。
历史报告中的 894 个恢复缺口已消除。

## 数据变化与验证

相对上一 Final `1a4dd5a7` 的 1,994 条包：新增一个范围锚点及两个精确性能记录，
替换三个慢展开记录，放开八个已验证原生锚点参与范围复用。不是每个长度一条配方。
GEMM 主索引含 1,961 条，两个性能修复记录只用于精确匹配。

13 个族的 593,928 次实际 prepare 无 API 错误或 fallback。最终四个 FP8 族的
`(N,K)` 为 `(512,2048)`、`(8192,2048)`、`(4096,2048)`、`(2048,4096)`，
分别对 M=1..65536 全部实际执行。全长度常量数值采样、逻辑输出保护区、输入只读
采样通过；22 个代表/边界随机输入 case 通过全输出精度、Graph 和安全检查。

性能筛查 1,241 个尺寸、173 个尺寸做10轮确认，修复两个新增切换慢点。
原生路径仍有调优空间，不能保证每个 M 都是全局最快配置。
51+40 条冻结请求与上一交付路径逐条回复、工具及 token 用量一致，零 fallback
和协议/参数错误；这些历史请求来自有缺陷的 fixture，不能当作正常业务验收。

## 适用域与启动

- Thor-2，SM110a、20 SM；CUDA toolkit 13.2（13020），运行时/驱动 1302，
  cuBLASLt 130401。其它设备、库、布局或策略不在本次结论内。
- Qwen3.6-35B-A3B-NVFP4，纯文本 batch=1、NVFP4 MoE activation、动态 FP8 target KV、
  Graph/full GDN、原生 MTP、上下文复用。输入上限 65,536，输出上限 4,096，
  KV 容量 69,635。FP8 KV 与 FP8 GEMM 是不同路径。
- native build `gemm-kb1-e6cb7011a92e22f8de45cfabcc3883e3`；兼容父 namespace
  `gemm-kb1-bb23d65e2247664ba58ac5c3284fd7bb`。配套计算源码
  `3f570423414808c84438dd4be0cbd29d36951f32`，本轮未改计算或重编译 CUDA。
  不得重命名 key 绕过兼容检查。

推荐从仓库根目录运行 [受检启动器](../../../../../../scripts/run_qwen35_aios_fp8_server.py)：

```bash
python3 scripts/run_qwen35_aios_fp8_server.py /absolute/apxinf /absolute/checkpoint --check-only
python3 scripts/run_qwen35_aios_fp8_server.py /absolute/apxinf /absolute/checkpoint
```

启动器默认指向本目录并安装已测服务环境；在加载权重前检查数据 SHA256、native
build、checkpoint 配置和实际 CUDA/cuBLAS/设备域，不匹配即拒绝。
普通 `apxinf serve` 仍需显式 `--tuning-dir /absolute/path/to/this/directory`，
仓库中存在此包不会自动覆盖默认缓存。完整环境与参数见 manifest 和报告。
不要把此固定配置的覆盖结论推广到其它模型或 batch。

必须一起保留 `gemm-range-index-v1.txt`、`attention-range-index-v1.txt` 和
`gemm-range-exclusions-v1.txt`。运行时使用索引；删除索引后扫描目录可能重新把
两个精确性能修复当作范围 donor。关闭在线调优，正式计时前后核对配方哈希不变。

`manifest.json` 记录 **2,000 个数据文件**的 SHA256，以及分阶段验证状态。
源归档身份仅对应历史 1,989 条输入，当前数据身份以完整 files 哈希表为准。
`native_fp8_coverage_accepted=true`；`model_quality_accepted=false`、
`performance_result=false`。后两者表示整体验收尚未完成，不能由此推断算子数学不正确。
