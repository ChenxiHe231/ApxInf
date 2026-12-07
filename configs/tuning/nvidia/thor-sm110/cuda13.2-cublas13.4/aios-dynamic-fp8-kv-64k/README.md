# Thor AIOS 动态 FP8 KV recipe 包

本目录提交了 **1,989 条实测 recipe**（1,955 条 GEMM、34 条通用 Attention）、
两个范围索引、GEMM 精确修复排除清单和逐文件 SHA256 清单。
这是现有交付包的原样发布，未重新调优或改写任何 recipe、索引字节。
**完整模型精度与正式性能尚未验收通过，不能承诺任意 1～65,536 长度无回退。**

## 适用配置与使用方式

- Thor-2，SM110a、20 SM；CUDA toolkit 13.2（13020）、运行时/驱动 1302、
  cuBLASLt 130401。其它设备、库版本或计算策略必须重新确认兼容性。
- Qwen3.6-35B-A3B-NVFP4，NVFP4 MoE activation、动态 FP8 target KV，
  batch=1、Graph/full GDN、原生 MTP；输入上限 65,536，输出配置上限 4,096，
  KV 容量 69,635。动态 FP8 KV 和 FP8 GEMM 是不同计算路径。
- 原生 build：`gemm-kb1-e6cb7011a92e22f8de45cfabcc3883e3`；经审查兼容的父
  namespace：`gemm-kb1-bb23d65e2247664ba58ac5c3284fd7bb`。
  配套计算源码为 `3f570423414808c84438dd4be0cbd29d36951f32`，相关恢复修复随
  此次 Final 更新一同发布。不得重命名 recipe key 来绕过兼容检查。

在保持上述服务配置时，将现有 `apxinf serve` 命令的 `--tuning-dir` 指向
**本目录的绝对路径**。这是显式选择的独立目录，不会自动覆盖硬件默认缓存。
使用已有记录时关闭在线调优；原始完整启动配置见
[准备记录](../../../../../../doc/qwen35-thoru/RECIPE_PREPARATION_FINAL_20261204.md)，
其中历史归档的 `recipes/` 路径应替换为本目录。需要隔离可写缓存时复制本目录
全部数据文件，不要复制模型权重。

必须保留 `gemm-range-index-v1.txt`、`attention-range-index-v1.txt` 和
`gemm-range-exclusions-v1.txt`。运行时通过已生成索引排除只允许精确匹配的修复；
它不直接读取排除清单，删除索引后扫描目录可能重新引入这些范围 donor。

## 覆盖范围与已知限制

本包从 1,986 条原始记录增加三个精确修复：`(M,N,K)` 为
`(6644,512,2048)`、`(4664,2048,4096)`、`(4459,2048,4096)`。
三条都冻结实际 fallback 所用的 cuBLAS/BF16-unpack 选择 `1 1 1 0`，并排除为
范围 donor；它们消除旧冻结重放的准备缺口，不代表 FP8 算子加速或精度修复。

范围检查涉及 13 个实际 GEMM 族：9 族 M=1..65536、2 个 MTP teacher 族
M=1..2048、2 个 speculative 族 M=1..4。593,928 次实际 prepare 无 API 错误，
但仍有 **899 个族×M 组合 fallback**。34 条通用 Attention 记录随原包保留，
不能据此声称它们覆盖动态 FP8 KV 专用 attention 路径。

最新完整 demo 每条路径各 12 场景、113 个注册工具，两条路径均无 SSE/API 错误
或未注册工具调用；原路径 41 次、新路径 51 次模型调用。新路径仍有 **140 次
fallback prepare**，缺口 `(4409,2048,4096)`、`(4462,2048,4096)`、
`(4598,2048,4096)`、`(6631,512,2048)` 尚未修复。生成内容、调用次数不同，
不能从这轮推导 TTFT、TPOT 或端到端改善比例，也未认证所有业务目标及参数语义。

完整模型数值敏感性与最新质量结果见
[整模型质量追踪](../../../../../../doc/qwen35-thoru/AIOS_FULL_MODEL_QUALITY_20261206.md)。
已修复的工具注册问题不等于 recipe 整模型数值验收通过。

## 产物身份

`manifest.json` 记录全部 1,992 个数据文件的 SHA256，以及原交付包、测试二进制
身份和当前验收状态。源归档为
`qwen36-thor2-dynamic-fp8-kv-64k-gap-repair-20261204.tar.gz`，SHA256：
`8c17528e4f8f38ddb353a6f2cfdb9b678cd1ce8cfbece71652c837a18e941ad1`。
二进制哈希标识当时已测产物，不要求后续重新链接的服务具有相同 ELF 哈希。
