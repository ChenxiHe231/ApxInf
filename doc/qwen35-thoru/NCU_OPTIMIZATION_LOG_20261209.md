# Qwen3.6 16K + 4K + 1K NCU optimization log

## Frozen scope and acceptance

This investigation starts from Final `54b586a912983efb64804e909ea79ee446612c10`,
not the older `f5163fd5` profile binary. The scenario is 16,384 cached tokens,
4,096 new input tokens and exactly 1,024 generated tokens; dynamic FP8 KV,
NVFP4 MoE, fixed MTP depth 3, full CUDA Graph. Prefix-seed construction is
excluded. End-to-end `total_ms` covers the ordinary generation API, including
prefix restore, prefill, decode and finalization; it excludes HTTP and tokenization.
The first output token belongs to TTFT, leaving 1,023 decode intervals.

Use Thor-2/3's SM110, 20-SM, CUDA 13.2 environment for model acceptance.
Thor-1's CUDA 13.0 operator probes are diagnostic and cannot establish model
performance. Models are referenced in place at
`/home/wwxq/public/models/Qwen3.6-35B-A3B-NVFP4`.

Each direction has a numerical/finite/readonly/bounds gate, a short representative
performance gate, then affected-domain Graph/resource checks. Only a positive
model gate proceeds to 2 warmups + 10 measurements per formal ABBA leg and a
paired targeted NCU. End-to-end latency decides acceptance. Model output and
MTP work must match before comparing times. No frozen numerical threshold is
relaxed. A closed direction is not retried without materially different evidence
and a newly documented hypothesis.

## Existing profile, examined in full

The `f5163fd5` profile contains 46 prefill and 72 decode launch configurations,
118 representative full-metric NCU actions, covering every observed kernel type
and launch configuration. All 118 actions were examined and cross-referenced
with the complete NSYS timeline. They describe the older revision; current
source changes must be checked before transferring a hotspot conclusion.

| Prior decode hotspot | Summed GPU ms | Sum / decode host span | Decision |
| --- | ---: | ---: | --- |
| Routed MoE FC1 / GateUp | 1,804.027 | 18.86% | Investigate residency and weight-read latency |
| Routed MoE FC2 | 775.420 | 8.11% | Investigate together with the complete FFN |
| FP8 projection `256x8` | 929.421 | 9.72% | Preserve fastest existing prepared tactics |
| Historical NVFP4 M1 GEMV | 673.997 | 7.05% | Old head layout retired; recheck current source |
| Dynamic FP8 multirow attention | 635.666 | 6.65% | Bounded split experiment D03 |
| Historical M4 WMMA head | 455.230 | 4.76% | Replaced by current unified GEMM; D01/D04 |

These are overlapping kernel sums, **not critical-path fractions**. They cannot
be added to predict end-to-end gains. Prefill FMHA has 83.80% SM throughput and
68.04% Tensor-pipe activity in its representative replay; its 98.293 ms is under
1% of the old complete request. It is therefore a lower-priority whole-request
optimization target than decode MoE.

FC1's representative uses 168 registers/thread with 384 threads, and 231,424
allocated shared-memory bytes per CTA (including driver reservation). Both
register and shared-memory limits allow only one CTA per SM; eligible warps
average just 0.09 per active cycle. This supports a residency/latency hypothesis,
not a claim of spare LPDDR bandwidth. It has SM throughput 11.21%, Tensor-pipe activity 7.62%, and
long-scoreboard stalls 35.54 per issue-active normalization. The last value is
not a percentage of elapsed time. The generic memory-throughput proxy is not
measured LPDDR utilization. Zero normalized DRAM counters and replay-warmed
99% L2 hit rates do not prove unused external bandwidth. Invalid derived warp
occupancy values above 100% are retained as raw evidence and excluded from
optimization claims.

The old decode has about 89.70% GPU-activity duty, including copies/memsets.
CPU/API durations are also overlapping; summed `cudaFree` or synchronization
durations must not be called recoverable critical-path time. Current Final
already contains scratch and LM-head management changes absent from the profile.

## D00 — retired packed M1 head

**Closed: obsolete source path; do not repeat.** Current Final replaced the old
packed-head path with canonical-NK unified GEMM in `95b90cb4` / `54b586a9`.
Extending the historical packed M1 shortlist would optimize a retired path.
There is no performance claim or product change.

## D01 — canonical-NK M4 WMMA

Hypothesis: reuse dequantized weights across four BF16 activation rows using
Tensor Cores, retaining FP32 after-dot global scaling and checkpoint precision.
Representative full vocabulary is M4/N248320/K2048, with N131072 and small K/N
boundary checks. The investigation budget was 90 minutes.

CUDA 13.0 minimum checks passed: independent small f64 oracle, finite outputs,
readonly inputs, canaries, Graph replay, output bits and row argmax. The full
vocabulary operator improved only about 1.063–1.069x; N131072 regressed to
0.956–0.969x and smaller shapes regressed.

**Closed: dominated after operator screening; do not repeat this WMMA design.**
D04 had a stronger isolated signal with less implementation complexity. D01
never reached model acceptance and is not a model speedup or product commit.

## D04 — wider K cooperation for M4 weight-only GEMM

Hypothesis: canonical-NK weight and scale reads are better coalesced using
4/8/16 cooperative K lanes, reducing shared-activation barriers. Precision,
BF16 activation, canonical weight storage and device scaling remain unchanged.
Configuration 0 stays available. Budget: 90 minutes, including board queueing.

Thor-1's CUDA 13.0 isolated full-vocabulary screen showed about 1.74x for four
lanes, 2.04x for sixteen lanes and 2.13x for eight lanes with a fixed K2048 loop.
Those probes passed their synthetic numerical and resource gates. These were
operator signals only.

Thor-2's actual CUDA 13.2 production build passed both weight-only GEMM contract
tests, including forced configurations, K boundaries, non-unit scales, changing
bindings and Graph replay. Production model autotuning measured:

| M4/N248320/K2048 configuration | Tuning CUDA-event ms |
| --- | ---: |
| Existing configuration 0 | 2.382221 |
| Four K lanes | 2.853597 |
| Sixteen K lanes | 3.071878 |
| Eight lanes, fixed loop | 2.823664 |

Autotuning retained configuration 0. The controlled recipe audit contains 74
entries, only one affected semantic domain, and **zero changed selections**;
all unaffected tactic selections were held equal across actual build keys.
The short 2-warmup/3-measure model screen had median total 10,061.428 ms versus
10,143.971 ms, but both executed the unchanged selected algorithm. The apparent
0.81% difference is not attributable to this candidate. Redundant formal
acceptance was cancelled before running its matrix; no NCU benefit claim was
made. The exact cause of the diagnostic/production discrepancy was not isolated;
this is not evidence of a CUDA compiler defect.

**Closed: no attributable production/model gain; do not repeat these M4
cooperation configurations.** The product patch was removed and preserved only
as rejected diagnostic evidence. Board pool/frequency state was unchanged.

Current Final's separate 2-warmup/5-measure native baseline was TTFT 500.527 ms,
decode 9,663.214 ms and total 10,163.380 ms; its digest was `f97f0c7098397a25`,
MTP rounds 344, accepted proposals 679. These are this revision's baseline,
not a regression comparison against a different revision on another date.

## D03 — dynamic FP8 attention split

Hypothesis: changing multirow KV split 256 to 128 or 512 trades parallelism and
shared-memory residency against partial-output/reduction traffic. Use ten
rotating KV layers to avoid trusting replay-warmed KV. Budget: 90 minutes.
Minimum checks included independent f64 at short lengths, the existing multirow
error envelope at long lengths, finite/readonly/canary checks and Graph replay.
No tolerance was changed.

Split128 regressed at representative long lengths and was closed immediately.
Split512 was mixed: nonaligned L20484 improved 1.076–1.117x, while L21000 and
L21507 regressed to about 0.97–0.99x. Longer warmup in the final operator gate
was explicitly motivated by first-trial frequency drift, not repeated until a
positive result appeared.

One complete same-ELF ABBA screen on Thor-3 compared split256 with split512,
2 warmups + 3 measurements per leg:

| Leg | Total median ms | Output digest | MTP rounds / accepted |
| --- | ---: | --- | --- |
| A1, split256 | 10,129.097 | `f97f0c7098397a25` | 344 / 679 |
| B1, split512 | 7,974.074 | `ca9ff14fcc5891af` | 259 / 765 |
| B2, split512 | 7,818.937 | `ca9ff14fcc5891af` | 259 / 765 |
| A2, split256 | 10,112.104 | `f97f0c7098397a25` | 344 / 679 |

The changed output and speculation workload invalidate treating the lower times
as equal-work performance gains. This does not by itself establish a numerical
bug or a model-quality failure. The frozen comparison cannot accept it as a
speedup, so there is no full acceptance matrix, gain NCU or product commit.

**Closed: split128 negative; split512 mixed and workload-divergent. Do not repeat
these split choices for this frozen acceptance.** Recipes, pool and frequency
limits were unchanged after the screen.

## D02 — M4 MoE residency budget

Status: bounded experiment in progress; **no model benefit accepted**.

The current FC1 persistent grid has 20 CTAs and requests 230,400 bytes shared
memory per CTA. The shared-expert branch already executes independently in
M1/M4 CUDA Graph capture, but competes for SM residency. Test reserving two or
four SMs for M4 while keeping the exact same AOT arithmetic and layouts. The
other token counts, prefill and MTP policy are unchanged in this probe.

A CPU-only analysis of all 13,760 prior M4 shared branches found median shared
span 214.784 us but only 43.136 us summed shared-kernel time. The positive
shared-end minus routed-reduction-end tails sum to 236.296 ms, or 2.4706% of old
decode time, median 18.816 us. This is an ideal tail-removal ceiling holding the
routed branch duration fixed, not a promised saving; restricting the routed grid
may increase its duration or memory contention.

```mermaid
flowchart LR
    X[BF16 input] --> R[Router and top-k]
    R --> F1[Routed FC1 and SwiGLU]
    F1 --> F2[Routed FC2 and reduction]
    X --> S[Shared gate and up]
    S --> D[Shared SwiGLU and down]
    F2 --> J[Add gated shared output]
    D --> J
```

First gate: actual checkpoint layers 0 and 27, three BF16 input patterns,
production prepared complete-FFN Graphs at budgets 20/18/16, exact output parity,
finite/readonly input and guards. Use 2 warmup batches and 3 measured rounds.
Both representative layers must improve, including every pattern. Before any
D02 timing became available, the scope was amended at about 13:40 to allow one
additional 19-SM gate if 18/16 do not yield an accepted direction: the actual
shared gate/up grids have four CTAs each and down has sixteen, so one reserved
SM may hide their work while reducing routed parallelism less. Do not repeat
negative 18/16 configurations or reset the original 90-minute budget. If no
tested budget passes, close without a model matrix. A positive gate
must then pass the existing full guarded real-FFN Graph/serial/resource test
before the same-ELF model ABBA screen.

The first CUDA 13.2 complete-FFN Graph gate passed exact output bits for all
three patterns at both checkpoint layers. The 18-SM per-pattern median speedups
were 1.031/1.102/1.042x at layer 0 and 1.040/1.038/1.038x at layer 27. The 16-SM
choice was mixed (including regressions) and is closed without a retry.
The full same-session guarded FFN test passed M1/M4 Graph/eager parity and
M2/M3 serial boundaries, route restoration, readonly weights/input, poisoned
scratch, canaries and destruction ordering. It ran for 23.35 seconds after
compilation. Compilation and lock waiting are recorded separately from timings.

A diagnostic same-ELF complete-request ABBA screen, 2 warmups + 3 measurements
per leg, retained all 74 tactic selections and exact `f97f0c7098397a25` output,
344 MTP rounds and 679 accepted proposals:

| Diagnostic leg | Total median ms |
| --- | ---: |
| A1, 20-SM budget | 10,084.004 |
| B1, 18-SM budget | 9,761.331 |
| B2, 18-SM budget | 9,921.906 |
| A2, 20-SM budget | 9,998.581 |

The pooled six-sample medians are 10,078.968 versus 9,906.256 ms, a 1.7136%
latency signal. **This is a candidate signal, not final product acceptance.**
The product uses an explicit concurrent entry point only in the existing
independent routed/shared capture fork; it has no diagnostic environment switch.
Formal product acceptance requires 2 warmups + 10 measurements for each ABBA
leg, pooled end-to-end gain above 0.5%, and positive results in both pair
directions. Only then collect paired targeted NCU and NSYS. The historical
`f5163fd5` anchor is reported separately; do not mix gains across revisions or
claim a new historical best from a current-Final-only improvement.

The first strict-recipe attempt failed before any timing. A clean git archive
used actual GEMM build ID `gemm-kb1-e3e1d37c0e4c670dac0cfbba72225143`, while
the initial Mac tar namespace differed and contained AppleDouble metadata files
inside fingerprint-scanned native trees. After checking all 1,261 unchanged
tracked native inputs (except the intended MoE runner), the same 74 choices were
restored under the actual current identity. No old build ID was spoofed and no
unaffected tactic was retuned. The original error, source audit and recipe audit
remain in the evidence capsule.

Naive M16/M32 or N64 retile is excluded: the pinned FC1 SwiGLU provider supports
M128/M256 and N128/N256; its epilogue requires paired 64-column subtiles. An
unsupported tile is not an implemented or measured negative candidate. A future
N256 AOT design is a distinct hypothesis and requires a bounded generator/domain
validation plan, rather than reviving these closed experiments.

## Evidence and retention

Task evidence is under the checkout's ignored `devlocal/qwen36-ncu-opt/`:
`experiments.json`, `experiments.log`, all-118-action metric analysis, the paired
model summaries, exact recipe audit, rejected patches, binary hashes, commands,
compiler/test logs and board resource receipts. The older full NCU/NSYS evidence
and archive remain immutable under the parent workspace's
`devlocal/qwen36-16k4k1k-profile/`.

Remote outputs are in the member-owned `work/qwen36-ncu-opt*` directories on
Thor-1/2/3. No model weights were copied. Heavy builds, tests and profiles use
canonical and legacy board leases. Other board users' jobs are not preempted.
Raw diagnostic evidence has a 30-day retention period; keep the compact log and
identity manifest after replacing expired raw captures with a capsule.
