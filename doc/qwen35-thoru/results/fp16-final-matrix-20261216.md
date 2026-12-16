# Thor-U Final FP16 完整场景复测：2026-12-16

19项已接受的性能优化已合入并推送到 `ChenxiHe231/ApxInf` 的 `Final`。本表实测代码为 `96f4504d57790cbecc6d6138add15aba3ee80957`；MTP相关优化已合入，但本表全部关闭MTP，不能将这些结果解读为MTP性能。

| 场景 | 最新代码 |
| --- | --- |
| 冷 Prefill 8K | 1207.613 ms |
| 冷 Prefill 16K | 2749.271 ms |
| KV 4K＋新增 4K | 499.832 ms |
| KV 8K＋新增 4K | 540.609 ms |
| KV 16K＋新增 4K | 576.178 ms |
| KV 32K＋新增 4K | 721.516 ms |
| Decode 4K→输出 1K | 71.01 tok/s（14.083 ms/token） |
| Decode 8K→输出 1K | 69.39 tok/s（14.410 ms/token） |
| Decode 16K→输出 1K | 65.81 tok/s（15.195 ms/token） |
| Decode 24K→输出 1K | 63.12 tok/s（15.842 ms/token） |
| Decode 32K→输出 1K | 60.08 tok/s（16.643 ms/token） |

## 测量口径

- Thor-U，SM101、14 SM，CUDA/驱动12.8，cuBLASLt 120804。GPU固定1530 MHz；CPU最低/最高2601 MHz；EMC策略不变。独占三把板级锁，使用40 GiB大页池。
- 激活、target/draft KV、卷积状态为FP16；递归状态为FP32。checkpoint原有FP8/NVFP4权重格式不变，MoE激活量化为NVFP4。
- 冷Prefill按用户要求：每项在独立新进程中首次调用、KV为空、零预热、仅测1次，排除加载模型耗时；它不是多轮中位数，也不等于每层权重都强制从DRAM读取。
- 其余9项各2轮预热、10轮正式测量，报告中位数。已有KV的构建耗时不计入新增4K Prefill。
- 表中Prefill是模型host阶段耗时，包含首token选择；Decode生成1024个token，首token归Prefill，统计随后1023个间隔。吞吐由 `1023 / Decode中位耗时` 换算，TPOT为其倒数。这些均不是纯kernel时间。
- 输入为基准程序的固定seed合成token，greedy采样，禁用上下文复用。完整输入seed、KV容量及每轮计时见配套JSON。
- 正式进程关闭在线调优、fallback、NVTX和profiler，启用CUDA Graph；严格配方模式成功执行，冻结的158个配方前后哈希一致。逐次dispatch日志关闭以避免计时开销。

## 验证及本次重启排查

所有11项执行成功，输出长度正确，同一场景各轮完整输出token一致。该检查验证重复一致性，不是新的任务质量评测或TRT精度对照。

另行完成初始KV 16K＋新增4K＋输出32 token的scalar/MTP逐token一致性检查；它不计入上表，也不代表重新验收所有场景的MTP。

本轮先在不加载完整checkpoint的小任务中生成27个缺失shape的配方，再用原始Final二进制执行严格配方测试。小任务、完整矩阵及额外检查期间未观察到重启。之前完整模型准备阶段的自动重启根因仍未确定；当前成功不能证明硬件故障已修复。串口、内核及恢复日志保留在本地证据中。

频率策略和大页池已恢复，GPU计算进程已退出。临时RAM中的二进制在客户端归档并核对SHA后，经全进程占用检查安全卸载；有效配方、结果和源码/构建恢复包保留。

## 复现与产物

实测ELF SHA-256：`eef13e50f0c634578d72daa09ac28dd2e026844cc410acb5b20248d0fb43493e`。此ELF在先前启动中编译、归档并校验恢复；其构建boot ID与本轮执行boot ID分别记录，不因重启重新编译。2299个构建输入文件与实测Final修订核对通过。

板上结果：`/opt/data/users/ChenxiHe231/work/fp16-final-validation/run-20261216/measure-isolated-v2/`。配方：同级`recipes-isolated/`，GEMM namespace `gemm-kb1-bcfe0f6956fd1642fec84989dd5dcdc2`。原始输出、命令、每轮token与资源记录已取回本地；原始证据保留至2027-01-15。模型权重仅引用`/opt/data/models/Qwen3.6-35B-A3B-NVFP4`。

在同样的板级锁、频率和大页池保护下，以KV16K＋新增4K为例：

```bash
export LD_LIBRARY_PATH=/opt/data/users/ChenxiHe231/work/qwen36-fp16-16k4k1k-profile/run-20261211/lib:/usr/local/cuda/lib64
export APXINF_REQUIRE_RECIPES=1 APXINF_NVTX=0
export APXINF_QWEN35_CUDA_GRAPHS=1 APXINF_QWEN35_VERIFY_GRAPHS=0
export APXINF_FP16_FUSED_PREPARE=0
export APXINF_FP16_FUSED_RECIPES=/opt/data/users/ChenxiHe231/work/fp16-final-validation/run-20261216/recipes-isolated
/absolute/path/to/verified/qwen35_context_bench \
  /opt/data/models/Qwen3.6-35B-A3B-NVFP4 \
  --qwen35-activation-storage fp16 --qwen35-kv-cache fp16 \
  --qwen35-draft-kv-cache fp16 --qwen35-moe-activation nvfp4 \
  --tuning-dir "$APXINF_FP16_FUSED_RECIPES" \
  --prefix-tokens 16384 --input-tokens 4096 --max-new 1 \
  --mode scalar --warmups 2 --repeats 10
```

冷Prefill使用`--prefix-tokens 0 --input-tokens 8192`或`16384`，以及`--max-new 1 --warmups 0 --repeats 1`；Decode使用空prefix、对应长度输入和`--max-new 1024 --warmups 2 --repeats 10`。运行前清除本轮优化的opt-out环境变量，保留默认已接受路径。配方生成与正式计时分离，不在上述命令中加`--autotune`。

[完整配置、每轮计时与冻结配方哈希](fp16-final-matrix-20261216.json)。19项历史优化各自的原生A/B、精度及NCU/NSYS证据见本目录对应报告；本表不跨版本累加它们的百分比。
