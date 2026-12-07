# AIOS 整模型质量追踪：FP8 选择与工具注册缺口

后续五个实际缺口、真实流程与正式性能门禁结果见
[2026-12-07 验收续核](AIOS_RECIPE_GAPS_ACCEPTANCE_20261207.md)。本页保留前阶段记录。

2026-12-06 开始，2026-12-07 续核。保持原 checkpoint、采样和动态 FP8 KV 配置。

**确认了同输入下的 FP8 选择敏感性，并修复了一处独立的 demo 工具注册缺口；
尚未证明某个 GEMM 数学计算错误，也没有据此宣布 recipe 整模型精度或正式性能通过。**

工具注册修复后的完整 12 场景回归已完成：原路径 41 次、新路径 51 次模型调用，
均无 SSE 错误或未注册工具调用。新路径仍有 140 次 fallback prepare，性能门禁未通过。

紧凑数据见 [证据清单](evidence/aios-full-model-quality-20261206.json)。
原始输入、逐层张量和诊断程序在本工作树
`devlocal/recipe-coverage/full-quality-20261206/`；板上同名任务位于
`/home/wwxq/users/ChenxiHe231/work/aios-recipe-coverage/run-20261206/full-model-quality/`。
原始张量保留至 2027-01-05，紧凑证据长期保留。

## 固定输入与独立参考

本轮使用此前 106-tool demo 的请求 028：29,207 token，26,992 prefix + 2,215 append。
请求 000 只用于建立相同系统前缀。完整请求、历史、seed=0、temperature=1、
top_k=20、top_p=0.95、max_tokens=4096、NVFP4 MoE activation、动态 FP8 KV、
Graph/full GDN 和上下文复用均固定，没有以 greedy、换 seed 或答案替换求通过。

计算产物仍对应合并源码 `3f570423` 和此前 `a26f45b1` 交付；本轮没有修改 native
计算或 1989 条交付 recipe。反事实库只在诊断目录内使用，不是交付的替代配方包。

参考沿用已核对的官方 Transformers 5.17.0 源码和 NVIDIA 量化定义，显式匹配
部署的 W4A4 NVFP4、static FP8 投影与动态 FP8 KV。decode 直接消费 FP8 payload ×
FP32 scale，而不是误用 prefill 的 BF16 反量化视图。它是同一量化 checkpoint
的计算参考，不是另一份未量化模型，也不是保证业务正确的答案库。

- 官方 tokenizer 得到相同的 29,207 个 token，26,992 个公共 prefix 逐 token 相同。
- checkpoint embedding 与实际服务输入逐值相同。
- 观测程序与原始服务生成的文本、工具调用和 token 数一致。
- 固定历史程序逐位复现了新路径 47 行 logits；按 b08 实测选择构造的数值对照
  逐位复现了原路径 82 行 logits。
- 官方参考重复运行时，80 项逐层末尾 64 行以及初始 logits 逐位相同。
  固定历史仅用于比较相同条件，不计为真实生成通过。

## 首次非法工具名前缀

原始请求实际只提供了 `mcp__cloudmusic__cloud_music_search` 这一个音乐工具。
三条路径在相同输入下真实生成的结果如下，均未注入参考回复：

| 路径 | 输出 token | 音乐调用 | 是否注册 |
|---|---:|---|---|
| b08 原路径 | 82 | `cloud_music_search` | 是 |
| 新配方路径 | 47 | `cloud_music_my_playlists` | 否 |
| 官方源码计算参考 | 59 | `cloud_music_playlist_detail` | 否 |

新路径第 37 个输出 token（零基下标 36）为 `_my`，首次使函数名前缀无法匹配
任一注册工具。固定此前的 **同一段历史** 后，三者 argmax 都是 `_search`，
但尾部概率和 top-p 集合不同：

| 路径 | 全词表 P(`_my`) | 采样集合内 P(`_search`) | 采样集合内 P(`_my`) | 同一随机数下的选择 |
|---|---:|---:|---:|---|
| 原路径数值对照 | 0.0290 | 1.0000 | 0 | `_search` |
| 新路径 | 0.1027 | 0.8933 | 0.1067 | `_my` |
| 官方参考 | 0.0313 | 0.9466 | 0 | `_search` |

该步独立复现的随机数为 `0.9233253002166748`。新路径把 `_my` 纳入 top-p，
同一个随机数因此落到 `_my`；原路径和参考仍落到 `_search`。
这是可复现的整模型质量差异，不能用“单 GEMM 数值通过”忽略。

同输入的反事实检查保持其余选择不变：

- 只恢复原 BF16 选择：仍生成未注册 `cloud_music_my_playlists`，47 token。
- 只恢复原 FP8 选择：生成已注册 `cloud_music_search`，82 token。
- 全部恢复实测原选择：复现原路径，82 token；原历史下全部 82 行 logits 逐位一致。

这些只用于定位，不能靠挑选一次输出正确的 tactic 宣称精度修复或性能通过。

## 逐层状态与 Float64 核对

对照包括 prefix/append 的全部 40 层输出与 GDN 状态；在非法 token 前后，
另比较 160 项 hidden 和 240 项 GDN 状态。已检查的值均有限，不等于整模型
精度阈值已经通过。

动态 FP8 KV 另做 60 项物理状态检查，覆盖 10 层 K/V、初始 append 及错误
token 前后；只比较有效 token，按正确的 `[blocks,128,heads,dim]` 布局解释。
scale 为有限正数，原有 29,207-token prefix 的 payload/scale 未被改写。
KV 观测开启前后，46 行 decode logits 逐位相同。

第 0 层 FP8 输出投影 `(M,N,K)=(26992,2048,4096)` 的实际量化输入、权重及
alpha 两路完全相同。55,279,616 个 BF16 输出中有 505 个不同。
对这 **505 个有差异的输出** 逐一用 Float64 点积核对：445 个新路径更接近，
60 个原路径更接近，新路径的误差平方和略低。原生 FP8 fast accumulation 实际为 0。

因此，这处已核对投影的差异表现为很小的累加/舍入变化，不能称为新路径整体
误差更大；它经过后续状态、量化和 MoE 计算后，仍可能改变模型尾部概率。
这项局部核对不是全部 GEMM 或全部上下文的精度认证。

初始 logits 上，新路径对参考的 KL 为约 0.1050，原路径约 0.1400；但在错误
token 前的同一历史上，新路径约 0.1615，原路径约 0.0814。只看首步、argmax
或单个相似度都不足以作质量门禁。

## 查实并修复的 demo 输入缺口

原 system prompt 明确要求歌单/推荐使用 `cloud_music_my_playlists`、
`cloud_music_playlist_detail` 等接口；但镜像 profile 的 CloudMusic MCP
通过 `RR_ALLOW_TOOLS` 默认只暴露搜索。接口的真实 schema 和实现已经存在，
不是模型凭空发明了这些接口的全部名称。

本次修改：

- 启动脚本默认暴露 8 个已实现的只读音乐接口，覆盖状态、搜索、歌单、推荐、
  专辑、歌手和收藏读取；不启用登录、写歌单或电脑端播放。显式配置仍优先。
- fixture 检查新增 `--require-tool-name`。仅发现 `mcp__cloudmusic__` 前缀，
  不能再替代关键能力是否存在的检查；未知回复仍被拒绝，没有改 parser。

没有改采样、添加输出约束或放宽阈值。修订 fixture 只改变 tools 表：106 → 113；
消息与所有其他请求字段保持相同，输入长度变为 29,754 token。
这与原始固定输入的诊断分开记录，不会追溯地把原失败请求改成通过。

在修订请求上，新路径实际生成合法搜索调用，63 token、零 fallback。
原路径也生成注册表内调用，但其业务参数和用户目标是否正确没有据此全部认证。
隔离网络的实际 `rr_mcp → mock_mcp` RPC 检查验证了 8 项 tools/list，且歌单列表、
歌单详情调用均有真实 mock 处理结果，未通过放行未知名称解决问题。

例如，验收音乐流程时应要求具体能力：

```bash
python3 scripts/validate_aios_fixture.py /ABS/CAPTURE_DIR \
  --require-tool-name mcp__cloudmusic__cloud_music_search \
  --require-tool-name mcp__cloudmusic__cloud_music_my_playlists \
  --require-tool-name mcp__cloudmusic__cloud_music_playlist_detail
```

## 验收边界

修复后的启动脚本实际接入同一固定镜像，两侧真实模型回复驱动后续工具流程，
工具表均为 113 项；没有向流程注入参考答案。

| 检查 | 原路径 | 新路径 |
|---|---:|---:|
| 完成的用户场景 | 12 | 12 |
| 实际模型调用 | 41 | 51 |
| SSE/API 错误 | 0 | 0 |
| 未注册工具调用 | 0 | 0 |
| prompt token 范围 | 28004..37274 | 28004..39255 |

沿用原 parser 设置，注册表、回复工具名和参数 JSON 对象检查通过；不把 HTTP
流程完成算成全部业务目标成功，也不等于检查了全部参数业务含义。
这轮不构成 1..65536 任意输入的模型精度认证。

新路径剩余 fallback 均落在先前全域检查已发现的缺口中：

| M | N | K | fallback prepare 次数 |
|---:|---:|---:|---:|
| 4409 | 2048 | 4096 | 40 |
| 4462 | 2048 | 4096 | 40 |
| 4598 | 2048 | 4096 | 40 |
| 6631 | 512 | 2048 | 20 |

没有为这四个长度继续逐条补配方或把慢路径改名；交付 bank 的 1989 份记录及索引
哈希仍与原包相同。两个真实流程的后续请求、输出长度和调用数不同，不能把本轮
耗时或 fallback 数量变化换算成 TTFT、TPOT 或端到端改善比例。

工具注册修复是已验证的 demo 正确性修复，不是 FP8 数值路径修复或性能收益。
原始固定输入上的 FP8 敏感性证据仍保留，不能以修订 fixture 的结果抹掉。
完整业务成功、全部上下文模型精度与正式 TTFT/TPOT/端到端性能须分别验收。
先前查明的 899 个恢复缺口和性能慢点，也没有在本轮被宣称解决。

16 项 CPU 检查、启动脚本语法/默认只读列表/显式覆盖检查通过。临时观测源码已
恢复，GPU 进程与共享锁已清空，频率已恢复。诊断张量去重后约 7.6 GiB，未复制
checkpoint 或新建环境；原始证据的保留期限为 2027-01-05。
