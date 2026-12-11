# AIOS：Thor-U ApxInf 6.0 历史快照与理论参考（2026-12-10）

最新的 5.0/6.0 同机对比见[全新 11 项反序基准](AIOS6_FRESH_ABBA_THORU_20261211.md)。下表保留 12 月 10 日的原始快照与条件 Roofline 参考，版本收益以新报告为准。

实测产品源码：`a9a96786324caac4edcac07e70b526367fbb4f57`；6.0 表示本次 Final 快照。Thor-U，SM101/14SM，CUDA12.8、cuBLASLt120804，GPU固定1530MHz，CPU固定最高策略。NVFP4 MoE、静态FP8主要投影、BF16激活、动态FP8 target KV、FP8 draft KV；greedy、固定MTP depth3、CUDA Graph及full GDN。每项2轮预热＋10轮正式测量，取中位数。

2026-12-11 来源更正：原表“5.0”列的冷启动、追加Prefill及前四档Decode，共10/11项，精确对应Thor-2上Final `f5163fd5` 的0预热/1次测量；32K的97.00保留自更早的Thor-2暖测，本次零预热原值为96.49。该列实际来自SM110/20SM/CUDA13.2，不是Thor-U同机基线，列名日期也不是计算源码身份。原表与本轮的输入摘要相同，但跨板输出及MTP工作量不同。历史1.0–4.0与TRT未在本轮重测。详见[同机A/B与来源归因](AIOS6_CONTROLLED_AB_THORU_20261211.md)。原历史列与6.0的差额不代表代码收益或回退。Decode计首token后的1023个间隔；Prefill计至首token，排除权重加载和初始缓存前缀建立。固定LCG token输入沿用维护中的benchmark，seed=0x35A3BF0440960001。

## 冷启动 Prefill（ms，越低越好）

冷启动表示无KV cache、权重已加载；每次请求从零处理输入。

| 输入 | 原表5.0（Thor-2） | ApxInf6.0本次 | 理论参考：计算100% / 带宽100%¹ | 逐阶段Roofline¹ | 历史TRT | 5.0较TRT历史优势 |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 837.35 | **1,194.33** | 120.98 / 72.93 | 164.71 | 2,576.00 | 67.49% |
| 16K | 1,960.21 | **2,744.05** | 304.44 / 73.24 | 324.67 | 5,233.00 | 62.54% |

## 长上下文 Prefill（ms，越低越好）

| 初始KV | 新增输入 | Apx1.0历史 | Apx2.0历史 | Apx3.0历史 | Apx4.0历史 | 原表5.0（Thor-2） | Apx6.0本次 | 理论参考：计算100% / 带宽100%¹ | 逐阶段Roofline¹ | 历史TRT | 5.0较TRT历史优势 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K | 4K | 953.00 | 922.00 | 810.41 | 733.00 | 409.92 | **567.81** | 68.42 / 72.93 | 123.89 | 1,335.34 | 69.30% |
| 8K | 4K | 1,059.00 | 1,031.00 | 840.92 | 840.92 | 439.15 | **607.34** | 84.08 / 73.09 | 139.56 | 1,378.90 | 68.15% |
| 16K | 4K | 1,277.00 | 1,221.00 | 912.47 | 912.47 | 495.71 | **671.14** | 115.41 / 73.40 | 170.89 | 1,465.54 | 66.18% |
| 32K | 4K | 1,717.00 | 1,550.00 | 1,052.07 | 1,052.07 | 589.35 | **795.21** | 178.07 / 74.02 | 233.55 | 1,637.63 | 64.01% |

## 长上下文 Decode（token/s，越高越好）

| 初始KV | 输出 | Apx1.0历史 | Apx2.0历史 | Apx3.0历史 | Apx4.0历史 | 原表5.0（Thor-2） | Apx6.0本次 | 理论参考：计算100% / 带宽100%¹ | 逐阶段Roofline¹ | 历史TRT | 5.0较TRT历史优势 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K | 1K | 53.24 | 76.75 | 78.77 | 109.28 | 114.59 | **118.09** | 4,283–6,702 / 152–244 | 152–244 | 68.64 | 66.94% |
| 8K | 1K | 48.61 | 80.91 | 83.11 | 125.34 | 123.27 | **111.91** | 4,029–6,226 / 145–231 | 145–231 | 69.07 | 78.47% |
| 16K | 1K | 41.66 | 76.48 | 83.28 | 120.65 | 120.43 | **133.30** | 4,675–7,062 / 172–271 | 172–271 | 72.02 | 67.22% |
| 24K | 1K | 36.20 | 71.34 | 75.70 | 106.78 | 122.31 | **108.23** | 4,003–5,924 / 151–235 | 151–235 | 63.48 | 92.67% |
| 32K | 1K | 32.60 | 66.44 | 71.13 | 81.21 | 97.00 | **131.50** | 4,690–6,811 / 180–279 | 180–279 | 58.87 | 64.77% |

## 理论值的口径

¹ 理论列分开表示主要计算必需算量在100%对应精度算力下的乐观参考，以及理想一次读取权重/KV在100%物理带宽下的参考。Prefill单位ms；Decode单位token/s。它们不是测得的硬件利用率，也不是完整模型一定能达到的时延/吞吐。计算参考t=Σ(F_i/P_dtype)，带宽参考t=ΣB_i/273.024GB/s；两者分别假定另一侧无限快。逐阶段Roofline列在所建模的7类Prefill阶段分别取max(计算时间,带宽时间)后求和；当前Decode模型的各主要阶段均由带宽项决定，Roofline列因此与带宽列相同。不能把两个全局总量中较大者当作完整预测。完整执行还受GDN core、SFU/softmax、量化/解包、padding、路由workspace、其他激活搬运及提交/同步限制；这些尚未全部计入。因此不能取低值作为完整端到端目标，不能用NCU的8.10%/10.68%倒数推算空间。

硬件参考：FP4 dense701.89TFLOPS、FP8 dense350.95TFLOPS、BF16 dense175.47TFLOPS、FP32 SIMT5.48TFLOPS；LPDDR理论273.024GB/s。FMA计2次运算，GB按10^9字节。基于本机14SM/1530MHz及256-bit/4266MHz配置；未使用20SM/2070 sparse TFLOPS。LPDDR参考来自配置，不是实测持续带宽。

Prefill按40层（30GDN＋10FA）、H2048、expert I512、256专家/top8、16Q/2KV头/D256推导。FP8投影参数1279262720；每专家3HI参数；NVFP4含每16元素1字节scale，共9/16字节/参数；suffix attention算量=4×10×16×256×(MP+M(M+1)/2)。计入router/GDN a-b、MTP KV-only teacher forcing和首token head必要点积。带宽参考假设长prefill覆盖256专家；大部分激活及workspace流量未计入。

Decode使用每个case实测的MTP rounds/proposed_tokens/target_verified_rows，平均上下文近似初始长度＋511.5。不同专家并集U=8–32，draft head取shortlist131712至full248320，形成条件范围；完整逐层路由和head模式次数未导出，范围不是统计置信区间。计入主干/draft权重、FP8KV和当前FP32 GDN state/checkpoint主要流量。M1 draft head点积按实际SIMT FP32路径计，M4 target head按BF16 WMMA计；padding、解包及SFU等仍未全部计入。

推导使用此前Thor2/3的NCU路径信息和本机参数，不将其耗时或百分比直接移签为Thor-U结果。

NVIDIA硬件配置依据：[Thor-U Power Profiles](https://developer.nvidia.com/docs/drive/drive-os/7.2.5/public/drive-os-linux-sdk-ea/platform-customization/System_Software_Settings/PowerProfiles.html)。可复核全部算量、字节数、MTP工作量和条件分支见[理论明细](evidence/aios-apxinf6-thoru-theory-20261210.json)。

## Decode 的实际 MTP 工作量

| 初始KV | 验证轮数R | draft token数D | target验证行数T | 每轮输出token（1023/R） |
|---|---:|---:|---:|---:|
| 4K | 330 | 990 | 1320 | 3.100 |
| 8K | 343 | 1029 | 1372 | 2.983 |
| 16K | 283 | 849 | 1132 | 3.615 |
| 24K | 317 | 951 | 1268 | 3.227 |
| 32K | 260 | 780 | 1040 | 3.935 |

较长输入的Decode吞吐或理论参考可能更高，原因之一是该固定输入的MTP接受率变化；这不表示KV读取成本随长度下降。理论计算取每档自己的R/D/T，不跨case固定接受率。


## Final 集成与验证

本轮新性能提交：`74854280`（MoE并发调度，对应原2f8b9459）和`9f529108`（prepared remapped argmax，对应原f430a127）。packed LM-head恢复已在此前Final `baf87baf`。两项新加速的启用域仍为CUDA13.2+/SM110/20SM；Thor-U保留原路径。本次不把Thor3累计3.45%直接计为Thor-U收益。D13–D18失败方向仅保留记录，D19保持暂停、未合入。测试上传顺序修复为独立提交`8b9e2ae2`，仅改变cfg(test)；本次模型ELF与native archive保持不变，报告后续提交也仅涉及测试/文档。

数值及生命周期检查包括：prepared head各候选/Graph/资源释放、canonical weight-only合约、remapped argmax原路径及IEEE边界、head memcheck零错误；复用冻结阈值的8项FP8精度检查覆盖完整cuBLAS参考、128个F64采样点、Graph逐bit一致、只读输入及输出redzone。正式132条iteration记录均核对输入/输出数、输出摘要和MTP工作量；旧ABI9配方仅将现有layout0/1的Spec元数据迁为ABI10，struct/语义与算法选择保持不变，新增head域另行准备；正式recipe前后哈希不变，无fallback或在线调优。该检查范围不等同于新增官方整模型质量评测。

所有重任务使用统一BoardLease，进程回收后恢复频率及HugeTLB池；保存资源采样与恢复回执。源码与二进制身份见[完整紧凑证据](evidence/aios-apxinf6-thoru-20261210.json)。Thor-U墙钟落后，测试日期取客户端2026-12-10；计时使用单调时钟，未修改设备系统时间。

复现：在对应源码上使用CUDA12.8、sm_101（CUTLASS sm_101a）编译维护中的qwen35_mtp_bench/qwen35_context_bench；使用本机已验收显式recipe目录、Graph/fullGDN/fixedMTP3，按证据中每case argv执行。模型路径/opt/data/models/Qwen3.6-35B-A3B-NVFP4；原始日志/配方/ELF及运行脚本位于/opt/data/users/ChenxiHe231/work/aios-apxinf6/run-20261210，保留至2027-01-09。未运行48K整模型。
