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

Status: **accepted for the frozen case**. Current-Final and fastest-path
backport native formal comparisons, guarded FFN checks and paired NCU/NSYS
analysis passed. The independent product change only budgets the routed grid
inside the existing M4 capture fork.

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

The production concurrent entry point passed the same full guarded FFN test
(23.42 seconds): serial M4 uses20 SMs and captured M4 uses18, with exact
output/route/SF parity. M1 and serial M2/M3 boundaries passed. The single request
verifies four token positions per MTP round (M4).

Current-Final product formal ABBA is complete, with 2 warmups +10 measurements
per leg and all output/MTP identities unchanged:

| Product formal leg | Total median ms | TTFT median ms | Decode median ms |
| --- | ---: | ---: | ---: |
| product-formal-A1 | 10,075.014 | 494.116 | 9,580.977 |
| product-formal-B1 | 9,801.108 | 488.728 | 9,310.371 |
| product-formal-B2 | 9,923.628 | 494.998 | 9,426.409 |
| product-formal-A2 | 10,052.716 | 495.338 | 9,554.538 |

Pooled20-sample medians:10,057.223 ->9,907.274 ms, **1.4910% lower end-to-end
latency**. Forward and reverse pair gains were2.7187% and1.2841%, respectively.
Product ELF SHA256:
`baec07b11285fc5b0868b75e15c3055b63c526aadb100e4116150d4d3a2c7595`.

The same-board frozen historical `f5163fd5` anchor measured9,532.394 ms, which
is faster than this current-Final candidate. Under the fastest-valid-path rule,
acceptance therefore includes backporting only the identical ten MoE code-file
changes to `f5163fd5`, preserving its original fast head. Its frozen ELF and69
tactics are reused; only the candidate is built. The separate formal ABBA and
paired profiler validation passed, followed by matching resource/recipe checks.

The fastest-path backport passed the full guarded FFN test (23.30 seconds),
retaining the original fast head and exactly69 tactic choices. Its actual build
ID is `gemm-kb1-15df54cd86ce6dc7fef36a6e56ed7db6`; the namespace was rekeyed
without changing choices or retuning. Candidate ELF SHA256:
`d82058b37f20e84f19b4c9e80e3013fe57bcfe44bdba71d406cc7ee557db668b`.

| Fastest-path formal leg | Total median ms | TTFT median ms | Decode median ms |
| --- | ---: | ---: | ---: |
| product-formal-A1 | 9,471.654 | 488.445 | 8,977.988 |
| product-formal-B1 | 9,325.554 | 492.151 | 8,832.681 |
| product-formal-B2 | 9,328.580 | 491.737 | 8,839.093 |
| product-formal-A2 | 9,461.009 | 493.197 | 8,967.379 |

Pooled20-sample medians:9,461.009 ->9,325.554 ms, **1.4317% lower end-to-end
latency**. Forward and reverse gains were1.5425% and1.3997%. All48 iterations,
including warmups, retained output digest `f97f0c7098397a25`,344 MTP rounds,
1,032 proposed tokens,679 accepted proposals and1,376 verified target rows.
This is a separate comparison from current-Final's1.4910% and must not be added
to it. The current-Final candidate still has its newer head and is not the
fastest absolute historical configuration.

Fastest-path NSYS retained530,716 launches per side,13,760 target FFNs and
1,032 separate serial MTP joins. All target FC1/FC2 grids changed20 ->18.
For the13,759 paired timing-valid FFNs, positive shared tails sum to
247.815584 ->1.208544 ms and joined FFN spans sum to2,986.087520 ->2,801.313792
ms. Median joined spans are214.240 ->200.896 us. FC1/FC2 individual medians
increase128.768 ->130.816 us and53.952 ->55.904 us; the gain comes from the
complete concurrent branch schedule.

One candidate join(index13734) has a raw shared-end timestamp3.2 us after its
add-kernel start, violating the parser's existing2-us timing-order guard. The
cause is not established. The original parser error and trace are preserved;
this index was excluded from **both** sides' timing aggregates, retaining all
launch/shape/output coverage. No numerical threshold changed and no GPU run
was repeated. Including the raw index gives tails247.825856 ->1.226816 ms and
joined spans2,986.298080 ->2,801.544160 ms. The CPU-only recovery receipt records
the unchanged guard, analyzer hash, matched recipe/resource checks and original
controller failure status.

Fastest-path full-set NCU confirms the same168 registers/thread,231,424-byte
CTA and one-CTA/SM occupancy limit. Its FC1 representative has SM throughput
10.89% ->10.80%, Tensor-pipe activity7.40% ->7.34%, memory proxy26.90% ->24.37%
and eligible warps0.09 ->0.09. Replay durations219.808 ->244.448 us accompany
different measured SM clocks1.511 ->1.369 GHz and system-memory replay backups;
they do not establish an isolated kernel gain or regression. Whole-request
native ABBA, rather than these intrusive durations, establishes the1.4317% gain.

D02 was registered at13:18:30 and completed its first positive native screen at14:14:56,
within its original90-minute first-signal budget. Subsequent time through16:25
was spent on the production API's guarded/formal/profiler validation and the
extra fastest-baseline backport/cold build. The exploration budget was not
reset. The mixed16-SM direction is closed;19 SMs were not explored because18
passed acceptance. The board lease ended with the original40-GiB huge-page pool
and315–1575-MHz frequency policy unchanged; all frozen recipe hashes matched.

The current baseline NCU capture is complete: one M4 FC1 instance, full set,
41 passes, exact identity preserved. Its96-second profiled decode is intrusive
and excluded from timing scores. NCU explicitly backed device memory into
system memory during replay. An unnecessary `sudo` on NSYS then failed before
any GPU collection; its error log is preserved. Resume ordinary-user NSYS and
only missing candidate captures, reusing the completed formal A/B and baseline
NCU. Source code and numerical gates are unchanged by that collector correction.

The current-Final paired profiles passed identity and coverage checks:
530,716 kernel launches in each trace,13,760 routed FC1 andFC2 calls each,
and1,032 separate serial MTP shared joins excluded from the target-FFN analysis.
Every target FC1/FC2 grid changed from(1,1,20) to(1,1,18).

| Paired NSYS diagnostic | Baseline | Candidate |
| --- | ---: | ---: |
| FC1 launch-span median,us |127.104|129.248|
| FC2 launch-span median,us |53.664|56.032|
| Shared branch span median,us |210.688|185.696|
| Sum of shared-kernel spans per branch,median us |43.136|163.776|
| Positive shared-end minus routed-end tail,sum ms |247.594912|3.377856|
| Joined FFN span,sum ms |2,964.364032|2,785.754240|
| Joined FFN span median,us |212.416|199.840|

The shared kernels themselves have longer launch spans while running on fewer
available SMs, but their intervening residency gaps shrink enough to finish
before the routed branch in almost all instances. The joined FFN span falls
about6.03%; the formal whole-request gain is1.49%. Summing overlapping kernel
spans would miss this mechanism.

Full-set NCU(41 replay passes per representative) confirms unchanged168
registers/thread and231,424 shared-memory bytes/CTA. Representative FC1 SM
throughput is11.25% ->11.29%, Tensor-pipe activity7.66% ->7.72%, memory proxy
24.31% ->24.84%, and eligible warps0.08 ->0.09. These isolated kernel-replay
percentages omit the concurrently scheduled shared branch; they do not measure
whole-model compute or LPDDR utilization. Kernel replay backed device memory
into system memory and took96–219 seconds for the profiled decode, so its wall
times are not model scores. Exact serial/Graph parity and native formal measurements establish numerical
consistency and performance in this scope.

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

## Reproduction and artifact identity

Use the same board lease, model weights, frozen recipe pack and environment;
never nest a lease inside the active controller. On Thor-3, the current-Final
source is `~/users/ChenxiHe231/worktrees/qwen36-ncu-opt-d02` and its run root is
`~/users/ChenxiHe231/work/qwen36-ncu-opt-d02/run-20261209`. The retained source
archive and diagnostic driver record the exact input construction. A native
formal leg is:

```bash
source "$source_root/devlocal/qwen36-ncu-opt/environment.sh"
export LD_LIBRARY_PATH="$run_root/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export APXINF_NVTX=0
"$run_root/bin/product-qwen36" \
  /home/wwxq/public/models/Qwen3.6-35B-A3B-NVFP4 \
  --tuning-dir "$run_root/recipes-controlled" \
  --warmups 2 --repeats 10 --max-new 1024
```

For baseline legs use the frozen current-Final ELF under
`work/qwen36-ncu-opt-d03/run-20261209/bin/baseline-qwen36` and `recipes-base`.
The baseline SHA256 is
`c5da59e9af320c5cc493cd709928fb8a17114598684e3912218c085e6faddb9e`.
For the fastest-path comparison use the separate `qwen36-ncu-opt-fast-anchor`
source/run roots, its `devlocal/qwen36-ncu-opt-fast-anchor/environment.sh`,
`bin/baseline-qwen36` and `bin/product-qwen36`. Its frozen baseline SHA256 is
`f8091d2496f660298f7bb676a45cdc329699feeba120159b911aef1bd99e625c`.
Both formal comparisons use ABBA and strict existing recipes, with no tuning
or fallback during measurement. Full guarded FFN validation is:

```bash
APXINF_REQUIRE_RECIPES=0 \
APXINF_QWEN35_CHECKPOINT=/home/wwxq/public/models/Qwen3.6-35B-A3B-NVFP4 \
APXINF_RECIPE_CACHE_DIR="$run_root/recipes-correctness" \
cargo test --locked --release -p apxinf-model --no-default-features \
  --features qwen35-cuda --lib \
  actual_layer_same_session_default_ffn_graph_exact_guards_and_serial_boundaries \
  -- --ignored --nocapture --test-threads=1
```

The correctness-only recipe directory is separate from the frozen formal pack.
Board frequency policy remains315–1575 MHz with40 GiB huge pages; frequencies
are dynamically managed, not asserted constant. Resource snapshots and recipe
hashes must match before and after the lease. Product dispatch qualifies only
M4 Qwen geometry on20-SM SM110 with CUDA13.2+; other devices, shapes and serial
calls retain their prior grid. Performance acceptance covers this one frozen
16K+4K+1K scenario, not a general model or context-length matrix.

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

Closeout on Thor-2 retained about100 MiB of task outputs with139 GiB free;
Thor-3 retained about744 MiB with129.5 GiB free. The shared Cargo target is
reused and managed separately. No task processes remained on either board, no
partial/backup downloads remained and no task file exceeded1 GiB. Only the two
closed duplicate metric inventories were folded(86.95 MiB); subsequent scoped
deduplication reported0 B. All model weights remain in the shared store.
Thor-1 closeout SSH to the configured10.30.15.167:22 still timed out. Its earlier
operator jobs had completed and their resource receipts were already retrieved;
a fresh final disk audit there is unavailable. Formal model acceptance was
performed on Thor-3, not Thor-1.

## Continued optimization: D05 — M4 FC2 direct store

The user clarified that one accepted commit does not finish the ongoing
end-to-end optimization request. Continue from `2f8b9459`, reusing the existing
profiles and keeping closed directions closed.

D05 is registered before timing. Current candidate FC2 sums789.537484 ms across
13,760 M4 calls(median56.032 us). These are kernel-span proxies, not causal
critical-path fractions. The existing prefill store AOT avoids expanded-output
clear and private-slot reduce-add while explicitly preserving BF16 add(+0)
normalization. Investigate the same immutable AOT for the exact valid-ID M4
Qwen geometry. M1/M2/M3, other shapes, quantization, route weights and ordered
FP32 top8 reduction stay unchanged. This is not a retry of the closed head,
attention-split or SM-budget candidates.

Budget:90 minutes to first actual signal, with queue/build time recorded.
Minimum gate: actual checkpoint layers0/27,three BF16 inputs, exact bits versus
original M4 FC2, finite output, input/weight readonly and guards, Graph replay.
Then2warm/3measure complete-FFN screening must improve every pattern by0.5%
and each layer median by1%. A failed gate closes the direction without a model
matrix. Positive gates proceed to the full FFN guard test and native2warm3 ABBA,
then only demonstrated E2E gains proceed to formal2warm10,paired NCU/NSYS and an
independent commit. The next fastest-valid comparison includes D02's accepted
MoE patch, preserving the historical fast head as before.

## D06 — M4 attention QK scratch tile padding

Registered before timing, independently of D05. Keep split256, WMMA operation
order, FP32 reductions, softmax and BF16 boundaries unchanged. The source's
256-float spacing between adjacent16-column score fragments maps the two
half-warps onto the same16 shared-memory banks. Test272-float spacing only for
M4 non-unit-draft attention. It adds512 bytes to the private shared-memory
scratch; the nominal2-CTA/SM bound remains unchanged. This is distinct from
closed D03 split128/512. The raw derived conflict value377 is invalid as an
actual bank-conflict degree and is not used as evidence.

The isolated gate compares all FP32 partials and BF16 outputs bit for bit,
finite/readonly/canaries, Graph replay and the existing independent short-f64
error envelope. Test L129/257 plus20480/20484/21000/21504/21507 using ten rotating
KV layers, two warm batches and three ABBA operator trials. Thor-1 CUDA13.0 is
diagnostic; CUDA13.2 validation is required before any model claim. Budget60
minutes to first actual signal. Numerical failure or mixed/nonpositive long
shape results close this implementation without a model matrix. The entire
kernel's overlapping-sum proxy is under7% of request time; padding needs enough
operator gain to justify an end-to-end trial.

The bank mapping used for D06 follows NVIDIA's [CUDA13.2 shared-memory guide](https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/02-basics/writing-cuda-kernels.html#shared-memory-access-patterns).
The address-layout implication is our source-level hypothesis; only measurements
can show whether the changed accesses matter on this kernel.

A CPU-only follow-up of the completed D02 candidate trace merged kernels,
memcopies and memsets:9,786.263328 ms GPU activity span,8,951.983648 ms active
union and834.279680 ms idle. Correlating the next activity to its CUDA API gives
365.373704 ms before the next API was submitted, including208.023552 ms for
`cuLaunchKernelEx`. This is diagnostic attribution, not removable critical-path
time. Runtime durations were not summed. MTP draft currently reuses prepared
GEMM sessions but has uncaptured static projections around its length-dependent
attention. Inspecting possible static Graph fragments is a future candidate;
no such implementation or benefit is claimed. Source/API evidence is retained
in `host-gap-analysis.json` and `analyze-host-gaps.py`.

### D05 result: closed, no complete-FFN gain

Thor-2 CUDA13.2 completed the existing-AOT M4 comparison at17:41:01. All six
minimum gates passed exact bits, finite outputs, readonly inputs/weights,
canaries and Graph replay. Per-pattern median speedups were0.998641/1.009688/
1.000339x for layer0 and0.999066/0.987774/1.001150x for layer27. They fail the
predeclared complete-FFN gate. The M4 expanded buffer is only64 KiB versus128
MiB for4K prefill, so the prefill gain cannot be assumed to transfer; the exact
hardware reason for these mixed results is not isolated.

Close D05 without a model matrix or gain profiler. The diagnostic product patch
was removed; raw source/binary/recipe identities and results are retained. Both
recipe hashes and resource policy remained unchanged. About17 minutes were
spent waiting for the board; build and operator execution took about63 seconds.
Do not repeat this M4 direct-store selection without materially different evidence.

### D06 result: closed, mixed production operator results

Thor-2 CUDA13.2 obtained a window first and completed the isolated probe at
17:44:45. All21 records passed bitexact FP32 partials/BF16 output, finite,
readonly/canary, Graph and unchanged short-f64 gates. Median speedups by L:
129:1.001107x, 257:1.025352x, 20480:0.993494x, 20484:1.006012x, 21000:1.003316x, 21504:0.999031x, 21507:0.991052x.
The long shapes have no stable positive signal. Close this scratch-padding
direction without a model matrix or gain NCU. The source bank-map hypothesis
was insufficient to predict whole-kernel improvement; its exact hardware
limitation was not isolated. Do not retest this padding. No product patch was
introduced. Resource snapshots matched. Thor-1's unstarted CUDA13.0 diagnostic
was cancelled as a verified childless lease waiter after the production probe
ran first; no running GPU task was stopped.

## D07 — static MTP draft prefix Graph

Registered before timing after D05/D06 closed. Preserve the fastest existing
prepared eager tail and all arithmetic. Capture only embedding/norm/join/fc and
Q/K/V projections, leaving length-dependent attention and transactional KV
handling outside the graph. Two prefix profiles distinguish first-step staged
target hidden from continuation-step final hidden. Stage the changing target
row into a fixed4-KiB input once per chain; do not capture a transient row view.

Track the eight prefix-weight bindings and invalidate captured phases on
replacement. Live contents at stable addresses must remain observable. Keep
separate retained4-MiB prefix sessions and reset the existing six draft tapes
when changing graph/eager prefix mode; no sequence checks are bypassed. Preserve
existing full-head/shortlist tapes and LM-head replacement behavior. Qualify only
fixed3-step text on the existing Thor profile; image/other-depth paths retain
prior scheduling. Graphs must drain/drop before external scratch buffers.

Budget90 minutes to first signal. Minimum real-checkpoint gates cover exact
prefix outputs, finite/readonly/canaries, changing tokens/hidden/weight bindings
and Graph lifecycle. Compare complete prefix event spans against prepared eager
execution with2warm/3measure, not a slow resource-preparing baseline. Only a
positive signal proceeds to native2warm3 ABBA and identical output/MTP work;
formal2warm10 and paired profiles follow only native E2E benefit.


### D07 result: closed, mixed prefix spans

The production CUDA13.2 minimum test completed on2026-12-10 at10:46:24.
Exact outputs, finite/readonly/canaries, live weight updates, rebinding, mode
transitions and the compiled Graph lifecycle checks passed. Median event-span
speedups were0.997991x for the first prefix and1.014558x for continuation;
the first profile failed the predeclared positive gate. Close this direction
without a model matrix or gain profiler. The later explicit weight-retention
wrapper was not compiled/run and is not accepted. Preserve both source versions;
remove the candidate. Recipes and resource snapshots matched. The overnight
interruption is recorded separately from active experiment time.

### Reused accepted baseline,2026-12-10

Cherry-picked independently accepted packed-head restoration as b795e2d0,
after D02. This is reused prior work, not a new optimization gain from this
investigation. Freeze a combined artifact and run only2warm/1measure for the
original16K+4K→1K identity: output f97f0c7098397a25,344MTP rounds and679accepted
are unchanged. All77 frozen recipe choices and resource policies match.
The single measured timing is not a formal speedup result. New candidates
must compare against this restored fastest valid path.

## D08 — FC1 N256 AOT feasibility

Registered before export. FC1 remains the largest MoE hotspot. Its paired NCU
shows168registers/thread,384threads and231424B shared memory, one CTA/SM and
about0.09eligible warps/cycle. The old intrusive full-decode1804.027ms kernel sum
is not a critical-path fraction. The numeric Amdahl ceiling remains unknown;
FC1 elimination is bounded by the enclosing FFN stage, and E2E decides benefit.

Generate one upstream-supported M128/N256 SwiGLU variant, retain the accepted
18-SM concurrent budget, all quantization and arithmetic. N1024 has four rather
than eight N tiles. The accumulator-stage default changes from two to one;
this does not establish two-CTA occupancy because register and shared-memory
limits remain. Pin TensorRT-Edge-LLM1231d6415ce38d0b2f20b3308ac24e58ec4100a8
and CuTeDSL4.7.0 CUDA12. Storage-free AOT placeholders need neither Torch nor
GPU allocations. Preserve all upstream licenses and the original AOT archive.

Budget30minutes for export feasibility and90minutes to first productionCUDA13.2
signal. First require exact FC1 packed output/scales, finite/readonly/canaries
and Graph; then actual checkpoint layers0/27, three patterns and complete FFN
spans. Require each representative median>1.01x before native model screening.
No mixed/negative variant proceeds to a model matrix. A repeatable native
benefit with identical output/MTP work proceeds to2warm10ABBA, paired NCU/NSYS
and an independent product commit. Planned board write6GB; raw evidence expires
2027-01-09. Shared venv and canonical/legacy locks are required.


### D08 result: closed, all six complete-FFN groups regressed

Export succeeded onThor-3 in113seconds using storage-free CuTeDSL4.7cu12.
The production build+probe completed in54seconds at11:09:46. All six direct
FC1 gates passed exact packed FP4/scales and routed output with workspace
canaries; all six checkpoint FFN gates passed exact finite outputs, readonly
input/weights, input canaries and Graph replay. Complete FFN median speedups:
layer0:0.995056/0.998839/0.998913x; layer27:0.998459/0.958813/0.996069x.
All groups fail the predeclared1.01x gate. Close this N256 direction; no model
matrix, gain NCU or product commit. Reduced tile count did not improve the
complete path. The precise contribution of changed accumulator/AB stages and
resource use is not isolated; do not claim a measured hardware root cause.
Recipes and resource snapshots remained unchanged. Original AOT is unchanged;
new standalone artifact/header and full producer provenance remain in D08 evidence.


## D09 — prefetch raw per-expert FC1 epilogue scales

Registered before export after the N256 negative result. Reusing the accepted
FC1 source view gives2206 attributed long-scoreboard samples:644 at the
epilogue wait branch after a down-scale load and267 at gather SELECT. These
are PC associations, not exclusive global-memory root cause or critical-path
fractions. Test whether moving raw alpha/input/down-scale loads earlier into
the existing two-stage tile-info pipeline hides dependent scalar latency.
Keep N128 and the18-SM concurrent budget. The epilogue copies three raw floats
to registers before releasing its shared slot, then performs the original FP32
multiply and approximate reciprocal. No host precomputation or math change.
This may delay the scheduling warp instead and must be measured.

Budget60minutes to first production signal; reuse the pinned shared compiler.
Require exact packed FP4/scales and full FFN output, finite/readonly/canaries
and Graph. All six FFN medians must exceed1.01x before native E2E. Positive
candidates additionally require live-weight/lifecycle contracts, formal ABBA
and paired profiles. Mixed/negative closes this prefetch implementation.


### D09 result: closed, mixed complete-FFN spans

Production12minimum gates passed exact FC1packed/scales and complete FFN,
finite/readonly/canaries and Graph. Six speedups:0.997202/1.016061/0.995688/
0.995639/1.011264/0.995334x. Two groups improved, four regressed. Close this
prefetch implementation without model matrix or gain NCU; the scheduler versus
epilogue tradeoff is not isolated. An initial controller path error occurred
before any GPU gate; the correction reused the same hash-verified exported
artifact. No retune and no resource-policy change.

## D10 — suppress padding-row FC1 epilogue arithmetic

Registered before timing. M4 has32routes, but each active expert uses a128-row
MMA tile. The observed16106127360FP4 tensor operations correspond to30such
expert tiles under the two-ops-per-FMA convention; this is an inference from
known M128/N1024/K2048 geometry. Only32/(30*128)=0.8333% of rows are live in
that representative call. This does not mean99% of kernel time is removable.
The existing epilogue applies SwiGLU and quantization to every padded row.

Keep N128,18-SM scheduling, MMA and collective TMEM loads. Derive the thread's
row from the T2R identity partition; consume the existing mn_limit metadata.
Skip activation/quant arithmetic on invalid rows and explicitly store zero FP4
and scales. Keep all barriers and shared/TMA stores outside the predicate.
Require exact packed output/scales, valid output, readonly/canaries/Graph,
then all six FFN medians>1.01x. Positive candidates require collision/live-weight
and lifecycle contracts before native screening. Budget60minutes to first
signal, with no model matrix for mixed/negative results. This changes the
padding-work hypothesis rather than repeating the tile/scalar-prefetch tests.


### D10 result: closed, no stable complete-FFN gain

The exported T2R identity partition has64fragment elements with only N-stride,
confirming one M-row per epilogue thread. All12minimum gates passed exact FC1
packed FP4/scales, complete FFN bits, finite/readonly/canaries and Graph.
Six median speedups:0.998567/1.003092/0.999970/1.000204/1.010652/1.000826x.
Only one exceeds1.01x; close without model matrix, gain NCU or product commit.
Suppressing padding arithmetic did not produce a stable complete-path benefit;
the precise limiting hardware path is not isolated. An initial Float4 scalar
fill frontend error was fixed using the existing vector conversion path before
GPU execution; original source/error and the unchanged60minute budget remain.

## D11 — compact attention key scales into existing shared padding

Registered before timing. Switch away from the three closed FC1 experiments.
The M4 split256 attention kernel uses80registers/thread,256threads and78464B
allocated shared memory, limiting residency to two blocks/SM. Its Q and KV
shared tiles each have32rows with eight unused BF16 padding columns:128FP32
slots per tile. Move256key scales into these existing padding slots and remove
the separate1024B key-scale allocation. Leave value scales contiguous; all
WMMA, score strides, split size, softmax and reduction order remain unchanged.
KV stores touch only the logical256columns. Key scales are dead before the
KV region is reused for final PV output. No lower-precision storage is used.

The intended gain is crossing to three blocks/SM; runtime occupancy and register
counts must verify it. Extra address arithmetic can offset any gain. Reuse the
production CUDA13.2 isolated probe with exact FP32partials/BF16outputs,
finite/readonly/canaries/Graph and short-case f64 checks. Sample ten rotating
KV layers at L129/257/20480/20484/21000/21504/21507,2warm3measureABBA.
Require three-block residency and every long-size median>1.03x before native
screening. Budget60minutes to first signal; no layout sweep or repeated closed
split/score-padding configurations. The old kernel-sum proxy is below7% of the
request and is not a critical-path fraction; only E2E can accept a gain.


### D11 result: operator gain, no accepted E2E gain

The first isolated probe incorrectly reused --use_fast_math, absent from the
production command. It used86registers and two blocks/SM on both variants;
retain it as unqualified evidence. The corrected production flags gave80regs
on both, dynamic shared77440→76416B and two→three blocks/SM. Long-case median
speedups were1.090510/1.086244/1.106169/1.102723/1.106640x. Nineteen additional
lengths passed exact FP32partials/BF16output, finite/readonly/canaries/Graph;
16K/32K/64K anchors improved1.093942/1.097431/1.095799x. Eight native tests
passed after migrating one stale output-gate test call. No threshold was changed.

Native2warm3ABBA failed:9142.076251→9192.166440ms pooled medians,
0.5479% regression. Forward gain−1.331353%, reverse+0.203578%. Every iteration
kept f97f0c7098397a25,344rounds/1032proposals/679accepted/1376verified.
Baseline leg medians drifted9095.687705→9202.809598ms; a partial clock monitor
reported SM/memory clocks unavailable. No causal clock explanation is claimed.
The operator speedup did not establish repeatable E2E benefit. Close D11;
no formal model matrix, gain NCU or product commit. The default-enabled proposal
was prepared locally but not run/accepted and is removed. Keep source/artifacts.

Correction: the earlier D06 probe also used fast-math and therefore did not
validate production math flags. Its old negative result is limited to that probe;
D06 remains closed and was not repeated. A transcribed FC1 label also joined
"FC1" and "1804.027ms" into11804ms; corrected above using the original tables.

## D12 — parallel remapped argmax preserving legacy selection semantics

Registered before timing. The old decode trace has1014single-CTA remapped
argmax calls totaling102.186912ms, approximately1.0684%phase wall; representative
SM/generic memory throughput0.29%/0.14%. The actual shortlist has131712BF16
logits. Test8192-column chunks in parallel, followed by a second merge.

Preserve the legacy algorithm exactly: each of256logical lanes retains its
first maximum by strict greater-than while scanning a strided subsequence;
merge chunk winners in ascending order for that same logical lane, then apply
the original ordered-float/index packed maximum across lane winners and remap.
This is not a global highest-index tie policy. Preserve NaNs, infinities and
signed-zero effects. Two-stage scratch is chunks*256*8B, intended only inside
an existing prepared session; short/eager calls retain the legacy path.

Budget60minutes to first signal. Check exact legacy outputs for random/tied/
NaN/Inf/zero/chunk-tail cases, readonly/canaries and Graph. Time actual eager
launch spans against preallocated baseline:2warm3measure,>1.5x at131712 and
248320 and positive across large sizes. Only then implement prepared-resource
ownership and native2warm5ABBA with clock observability; formal2warm10 and paired
profiles require E2E benefit. The ideal selection-elimination proxy is1.07%,
not an expected gain or a percentage to add across versions.


### D12 result: accepted E2E gain, exact serving output

The production-flags standalone gate passed20lengths*9patterns, readonly,
canaries and Graph. At131712 the eager launch span improved~21.57x. Native
prepared-session tests covered exact legacy ties/IEEE cases, live input mutation,
rebinding and graph ownership after session/input-owner drop. Nine native tests
passed; compute-sanitizer memcheck reported0errors. Private scratch is outside
the activation arena, allocated only during preparation; OOM records the legacy
choice. Native L1 qualification is CUDA>=13.2, SM110/20SM and65536<=N<=262144.
Other domains/eager/unprepared calls retain the original path.

Formal default-enabled product vs frozen fastest accepted combined baseline
(D02 plus independently accepted packed LM-head restoration),2warm10ABBA:

| Metric | Frozen baseline | D12 product |
| --- | ---: | ---: |
| Median request total_ms |9236.739543|9095.316812|
| Median TTFT_ms |495.542226|491.018911|
| Median decode_ms |8745.381067|8603.035059|
| Measured samples |20|20|

Request latency decreases1.531089%; forward/reverse gains1.569353%/1.587730%,
bootstrap95%gain interval[0.674260%,2.692964%]. Every48iteration retained digest
f97f0c7098397a25,344rounds/1032proposals/679accepted/1376verified/depth344each.
Both77-choice recipe sets, hugepage count and frequency policy remained unchanged.
Initial cached-prefix construction is excluded; total_ms is the generation API
request, including prefix restoration/new4096-token prefill/1024-token generation
and finalization. It is not an HTTP/tokenizer measurement. First token is TTFT;
1023subsequent intervals form Decode. No percentages are added across versions.

Paired decode NSYS confirms1014old remapped-selection calls become1014partial+
1014finish calls; all other kernel launch counts are unchanged. BF16[131712]
→uint2[17,256] private partials→I32[1] remapped token. Original singleCTA median
100.736us; two-stage joined median4.864us, including the inter-stage gap.
Cumulative selection span102.268192→5.171328ms (−97.096864ms). Activity intervals
are merged across streams and memcpy/memset: span9126.066→8982.149ms, union
8287.983→8205.925ms, uncovered gaps838.083→776.223ms. This one diagnostic pair
supports the mechanism; do not attribute the entire native141.423ms difference
solely to the selection kernels or claim a proven cause for the remaining time.

Full representative NCU covers the old kernel and both new stages:

| Kernel | Grid | SM throughput% | Generic memory throughput% |
| --- | --- | ---: | ---: |
| Original remap |1CTA|0.29|0.13|
| Chunk partial |17CTAs|7.54|4.33|
| Final merge |1CTA|0.40|0.43|

Percentages use the kernel's elapsed-time device-wide peak denominator. Tiny
final reductions have little parallel work; low percentages do not prove unused
LPDDR bandwidth can speed them up. Generic memory throughput is not LPDDR
utilization. Replay observed clocks differ(~431/480/396MHz), so replay durations
are excluded from acceptance. Occupancy-derived invalid counters are not used.

Product SHA256:c853ba6a9aeb3b0dbdb27d859131e4dc924b6c14bcc0a9489fa15e15372e2cac;
baseline:a2631b18475a47e42e775b7048c885e52b109f1a58a28a7693644c300c663ff1.
All9built source/test/doc hashes match the submitted candidate. Frozen recipe
choices74+3head choices are re-keyed only to the actual build identity; no tuning.

Reproduce on Thor-3 under the canonical BoardLease using the preserved controller
and scripts in `/home/wwxq/users/ChenxiHe231/work/qwen36-ncu-opt-d12/run-20261210`:
`run-d12-product.sh SOURCE NEW_RUN` performs native tests/memcheck,2warm10ABBA,
identity/recipe gates, full NCU for all changed kernel types, and decode NSYS.
Do not rerun into an existing run. The generation command uses the shared
`/home/wwxq/public/models/Qwen3.6-35B-A3B-NVFP4`, explicit frozen tuning directory,
`--warmups 2 --repeats 10 --max-new 1024`; the retained driver fixes16384cached+
4096new input, dynamic FP8 KV, MTP3, EOSoff and CUDA Graphs. Operator contracts:
`cargo test --locked --release -p apxinf-cuda-new --test argmax_remap_prepared --test qwen35_dynamic_attention -- --nocapture --test-threads=1`.

Raw full NCU/NSYS, SQLite, native logs, source audit, compiler/build identities,
clock samples and hashes are kept under that run and local
`devlocal/qwen36-ncu-opt/evidence/thor3-d12/product` until2027-01-09. The compact
committed evidence is `optimization-history/evidence/20261210-d12-summary.json`.
This accepts the requested16384+4096→1024case; other serving distributions have
not received model-level performance acceptance. Continue with independent D14.


## D13 — reduce route sorting synchronization (closed negative)

Registered before timing in D13_PLAN.json. Original route_topk has13760calls,
121.06ms kernel-sum proxy (~1.27%old decode wall, not a measured critical fraction).
Test BF16 E256/top8 M1/M4 with original FP32 expert-order max, exponential,
denominator sum and selected-weight sum. Use vector shared loads for the serial
loops, warp shuffles for30bitonic stages and shared ping-pong for6cross-warp
stages, replacing36whole-block sort barriers. Budget60–90minutes to first signal.

Twenty-four pattern/shape combinations with renormalization both on/off passed
exact IDs/FP32weight bits, readonly/canaries and Graph. Short2warm3ABBA median
speedups were0.807271x(M1),0.807515x(M4): both regress. Close immediately, no model
matrix or product code. One targeted full NCU pair is retained. Shared-load
instructions4900→996, stores4248→488, total warp instructions35272→32915;
registers35→40, allocated shared4104→6152B, barrier-stall ratio2.93→4.86.
Replay clocks differ(~283vs263MHz), so do not use replay durations as a fair
benchmark or claim one isolated root cause. Reducing shared traffic/barrier count
did not establish lower latency; the serial arithmetic dependency remains.

## D14 — parallel ordinary argmax with exact lowest-index ties

Registered before timing in D14_PLAN.json. Original full-vocabulary ordinary
argmax has1394calls/73.073ms, one1024threadCTA scanning248320BF16 logits.
Test8192-column chunks with256threads, per-block value/index reduction and a
second merge; unlike remapped legacy selection, ordinary selection permits a
standard lowest-index maximum. Ignore NaNs and preserve sentinel0 behavior.
Private prepared scratch is8B/chunk (<=256B). Eager/unsupported scopes retain
the old path. Reuse the accepted D12 binary as the next model baseline if D12
passes. Budget60minutes to first signal; operator gate2warm3ABBA requires>1.5x
at131712/248320 and no long-size regression before native work. Exact selection,
readonly/canaries/Graph precede model screening, formal2warm10 and paired profiles.

The standalone minimum passed20lengths*9patterns. At248320, measured eager-event
span~52us→4.8us (~10.83x median). These spans include launch supply and are not
model gain. Native ownership/lifecycle and E2E acceptance remain pending.


### D14 integration correction — initial model screen did not cover verifier path

Initial native3tests/memcheck passed. The first2warm5ABBA produced only0.298116%
pooled difference (below the frozen0.3%gate),95%interval crossed zero; no formal
or gain claim. Source audit then found target-verifier selection is outside an
ExecutionSession. One NSYS confirms1376legacy ordinary argmax calls and only18
new partial/finish pairs: the intended dominant path was not exercised. This is
an invalid coverage screen, not evidence of a negative active implementation.
Retain every log; do not relax the gate or reset the original60minute budget.

Complete the same candidate through safe L3: each fixed verifier profile prepares
an ordinary selection session once, then executes the existing row selection in
that session. No GPU/provider decision enters model code. Shared row validation
and arithmetic stay identical; both old and new primitive paths are already
contract-tested. Require actual NSYS coverage1394new pairs before corrected A/B.
The frozen accepted D12 baseline remains unchanged. Reuse its existing decode
NSYS if binary/input/recipe/frequency policy identities match; paired full NCU
and formal2warm10 remain conditional on valid native E2E benefit.

## D15 — cache repeated exact GDN decay exponentials (closed negative)

Registered before timing in D15_PLAN.json. Fresh D12 candidate trace has10320
recurrent_verify<true,true> calls/280.288ms. Per-lane expf recomputes the same
per-token/head decay across eight warps/CTA and128value rows. ForT4, V/Kheads32/16,
V/Kdim128, cache four exact FP32 expf values perCTA with one initial barrier;
leave all state/output/checkpoint arithmetic, layout and FP32precision intact.
The entire-stage sum is a~3.12%old phase upper proxy, not a critical fraction.
Budget60minutes to first signal,3%operator gate before any model test.

All30minimum token/stride/pattern cases passed exact FP32state/checkpoints,
BF16output, finite/readonly/canaries/Graph. Three2warm3ABBA medians with10rotating
input/state sets:0.992867/0.990973/0.984602x. Close without model matrix or product
code. One full targeted NCU pair is retained: warp instructions2285568→2081792,
registers40both, barrier-stall ratio0→0.70, short-scoreboard3.71→5.39. Replay
clocks~816/838MHz differ; replay durations are not benchmark scores. Fewer
instructions did not overcome added synchronization/shared dependency in this
screen. No isolated single-cause claim; do not repeat this cache design.


## D16 — FC1 two-CTA staging proposal (source feasibility only)

The fresh FC1 sum remains~1798ms, so inspect resource constraints before another
micro-tuning sweep. Current AOT uses168registers/thread*384threads and231424B
shared/CTA. Reducing A/B stages alone cannot fit twoCTAs: registers also exceed
the per-SM65536 32-bit register budget for two blocks, and the producer heuristic fills
remaining memory with C stages. In addition, an18CTA persistent grid does not
create36resident CTAs; increasing its grid changes the accepted shared-expert
balance. A valid design must address registers, shared allocation and concurrent
scheduling together. Cull the simple staging-only proposal without implementation
or GPU benchmark; this is source feasibility work, with no measured gain.


### D14 result: active implementation failed repeatable formal E2E acceptance

Corrected NSYS confirmed0legacy ordinary argmax calls and1394newpartial+finish
pairs; all output/MTP identities match. A valid2warm5ABBA screen gave1.240246%
pooled difference, with both pairs positive, allowing formal2warm10ABBA.
Formal pooled9183.118710→9142.247153ms (0.445073%), forward0.004574% and
reverse0.965677%; bootstrap95%interval[-0.346851%,1.143788%] crosses zero.
Reject under the frozen gate; no gain NCU/product commit or further retry.

The diagnostic candidate trace has partial+finish sums4.850976+2.262528ms;
the matching accepted D12 baseline ordinary argmax sum was72.929376ms. The
local selection improvement is exercised but did not establish repeatable
request gain. Remaining timing variability/critical-path interaction is not
causally isolated; do not label the entire gap as CPU or clock overhead.
Every native/formal identity, recipe and resource-policy check passed. Native
and two safe model-caller files are restored to accepted f430a127; frozen
candidate ELF/source/coverage logs remain as diagnostic evidence. Total elapsed
including the invalid coverage screen is retained in the original budget.

## D17 — exact residual addition plus zero-centered RMSNorm

Registered before timing in D17_PLAN.json. Current trace has33525RMSNormcalls/
113.946ms;13760M4 mixer residuals feed postattention norms. Reuse the proven
prefill fusion's128physical lanes reconstructing the legacy1024logical-lane
reduction. Preserve BF16 residual writeback and FP32(1+weight) affine exactly.
One kernel replaces add plus norm. Candidate acceptance requires all relevant
operator medians>1.2x, then native semantics/lifecycle checks and model2warm5ABBA;
only repeatable formal2warm10 plus paired profiles can produce a performance
commit. Budget60–90minutes to first signal. No prior failed direction is reopened.

Standalone96minimum checks (M1/2/3/4, six patterns, two alias modes/two epsilons)
passed exact hidden/normalized bits, finite/readonly/canaries/Graph. Twenty-four
short ABBA groups are positive; M4 ~1.88x out-of-place and~1.60x in-place with the
same reset copy in both variants. Steady saved span~1.45us suggests~20ms for the
selected13760pairs; this is an extrapolation, not E2E gain. Early M1 groups had
clock ramping and are not used to inflate this estimate. Native investment is
bounded: extend existing Norm Flexible fused weight-offset contract, preserve
StablePlanning's256-lane arithmetic, select the compact implementation only for
qualified aligned2048-column short rows, and compose old exact operators for
other valid layouts. The model will call only existing safe fused_add_norm.


### D17 validation/baseline corrections (original budget retained)

A stale example name stopped the first controller before compilation; source
staging was audited and reused. A test-only non-exported ops::add name then
failed Rust compilation. Neither produced GPU performance evidence. Model ELF
was reused after test-only corrections. Native minimum and memcheck later found
a pre-existing reference bug: unchanged pointwise::add_kernel reads16-byte
vectors from2-byte-aligned AddInto input. The raw sanitizer backtrace and exact
pointwise source hash are retained. This was not the new fused Norm path.
The reference now copies the same BF16 values to aligned storage; candidate
inputs/weights/outputs still exercise2-byte alignment and its scalar fallback.
No unrelated Pointwise product code was changed.

Native84shape/pattern/alignment/alias cases, graph live-input updates, the
independent f64 bound, the old StablePlanning regression and memcheck0errors
passed. New model NSYS confirms13760fused calls and19765remaining legacy norms,
with f97/MTP344/1032/679/1376 unchanged.

The initial standalone performance comparison used the portable scalar add,
while actual model AddInto uses its existing vector kernel. Its timing is
therefore disqualified; its numerical checks remain valid. A corrected short
probe uses the exact production PointwiseAddInto kernel, original RMSNorm,
same candidate, and the same in-place reset copy on both sides. All12groups
pass>1.2x; M4 is~1.63x. Queue time and every correction remain in the original
60–90minute budget. Native E2E screening remains the decision gate.

Additional D14 observation: request-window GPC samples were1575MHz in allfour
formal legs. Do not claim core-frequency drift caused its failed confidence
interval. Its diagnostic selection span was73.074752→18.078144ms (including
inter-stage launch supply), while uncovered activity gaps776.223480→905.404128ms.
This one timeline pair explains why local kernel savings cannot establish
request gain; it does not isolate a causal source for the native variability.

### D17 closed — no repeatable end-to-end gain

Valid native2warm5ABBA:9168.725829→9177.294847ms (+0.093459% latency),
forward−0.294008% gain/reverse+0.392530%; bootstrap95%gain[−0.970326%,+0.718977%].
Exact f97/MTP work,77recipes/resource policy unchanged. All9native/L3/test/model
files restored to accepted f430a127 locally and onThor3; restore receipt retained.
No formal run, gain NCU or performance commit. Production vector-add baseline
passed12operator groups; isolated operator saving did not establish request gain.
No same-hypothesis retry. Final tested source, failed reference memcheck and
corrected receipts retained with frozen ELF. Pre-existing unaligned AddInto
reference issue is not labeled as new Norm error or silently fixed here.

## D18 — FC1 persistent work raster, closed after short operator gate

Registered before timing in D18_PLAN.json. Change N-first tile ordering only,
preserve18SM reservation/math/tile/stages, skip invalidM instead of terminating
before later validN tiles. Pinned Edge1231d6415c/CuTe4.7 and shared venv reused;
original production AOT archive unchanged.12minimum checks (layers0/27,3patterns,
exact FC1 packed/scales and fullFFN,finite/read-only/canaries/Graph) passed.
Six completeFFN speedup medians:0.998983,1.023019,0.998455,0.999063,0.998650,
0.988247. Mixed/no repeatable gain; closed immediately, no model matrix/gain NCU.
Diagnostic runner.cu/build.rs restored to f430 under BoardLease; receipts and
exported objects retained. No same-hypothesis retry without materially new evidence.

## Direct cumulative accepted-stack end-to-end acceptance

Thor3,2026-12-10: original fastest f5163fd5 ELF versus accepted f430a127 stack,
frozen binaries/recipes; no compilation, autotune or additive percentage math.
2warm10ABBA (20measured samples per variant):9529.672153→9201.326348ms,
latency−3.445510%; forward3.519554%/reverse3.255877%; bootstrap95%gain
[2.738468%,3.712459%]. TTFT493.271198→497.550098ms; Decode9036.345081→
8704.720469ms; decode113.209501→117.522441token/s. Prefill alone did not improve.
48rows independently verified outputf97f0c7098397a25 and unchangedMTP344/1032/
679/1376/depth[344,344,344]. Original69/current77recipes and resource policies
unchanged. Harness audited:callbacktiming source identical. Generation API E2E
includes cached-prefix restore,newprefill,decode,finalization; excludes prefix
construction,HTTP/tokenizer. Includes independently accepted packed-head
restoration; not all3.45% is credited to newly authored changes. This cumulative
comparison is separate from each accepted candidate's A/B. Reproduce using
archived run-accepted-stack.sh/decision script and binary receipt in remote run.
Compact evidence:optimization-history/evidence/20261210-accepted-stack-summary.json.
Raw /home/wwxq/users/ChenxiHe231/work/qwen36-ncu-opt-accepted-stack/run-20261210,
keep until2027-01-09. No product-code changes in this evidence commit.

## D19 — fixed verifier full-attention projection Graph, paused

Source investigation14:37, registered14:58. Existing prepared execution retains
native GEMM resources but submits quantization/QKV/O eagerly. Capture pure
projection phases for persistent verifierM4, honoring global Graph policy;
KV/RoPE/variableprefix stay dynamic. Existing safe PreparedPhase owns native
resources and retained IO/scalars; address/hostparameter changes synchronize
and replace one bounded phase. Caller-owned sessions remain owners. No precision,
kernels or recipe-choice changes. Target0.3–1%E2E; no claimed critical fraction
from summed launch gaps. Original60–90min budget includes source/contract work;
source feasibility exceeded30min to resolve fixed-op IO ownership/public lifecycle
API. Next decision:exact lifecycle/memcheck and realcheckpoint full-attention short
ABBA before model screening. Diagnostic flag remains off by default.

## 2026-12-10 release scope and SM101 validation

D19 remains paused at the user request. Its unaccepted implementation is
excluded from Final. The AIOS6 task publishes only previously accepted changes
and retests11cases on Thor-U; it does not resume candidate exploration.

Final a9a96786 contains independent performance commits74854280 and9f529108,
with the runtime tree equal to accepted f430a127. These two dispatch domains
require CUDA13.2+/SM110/20SM. Thor-U SM101/14SM/CUDA12.8 retains its prior path;
Thor3's cumulative3.445510% is not asserted as Thor-U gain.

The SM101 canonical weight-only contract test exposed an upload-order race
in its fixture: pageable default-stream H2D need not finish DMA before a
nonblocking-stream Graph replay. Live weight/scale uploads now use that
Graph's stream. All existing inputs, assertions and thresholds are unchanged.
The corrected canonical9shape contract, prepared-head candidate/Graph/lifetime
contract, remapped-argmax fallback contract and head memcheck0errors pass.
Model ELF and native archive hashes remain unchanged; this is a test fix,
not a model performance improvement. The old supplementary FP8 C++ fixture
also required its Spec metadata updated from ABI9 to current ABI10; its
initial invalid-Spec rejection occurred before numerical execution.

### AIOS6 fresh Thor-U matrix completed

Runtime Final a9a96786, SM10114SM/CUDA12.8, GPU1530MHz, NVFP4 MoE, static
FP8 major projections, dynamicFP8 target KV/FP8 draft KV, fixedMTP3/greedy,
Graph/fullGDN.11cases each2warm+10scored, median;132rows with repeat-stable
outputs/MTP work, frozen recipes, no fallback/autotune.

- cold-8k: 1194.333166 ms.
- cold-16k: 2744.050120 ms.
- append-4k: 567.805198 ms.
- append-8k: 607.336380 ms.
- append-16k: 671.138176 ms.
- append-32k: 795.205319 ms.
- decode-4k: 118.092269 token/s.
- decode-8k: 111.905303 token/s.
- decode-16k: 133.296901 token/s.
- decode-24k: 108.231636 token/s.
- decode-32k: 131.504744 token/s.

Historical provenance was corrected on2026-12-11:10/11 supplied5.0values
match the Thor-2 f5163fd5 zero-warm receipt, while32K97.00retains an older
Thor-2 warm result. All11inputdigests match, but cross-board outputs/MTP work
differ. See the controlled A/B report below;1.0–4.0/TRT remain unverified.
The new snapshot is not uniformly faster; no paired code gain is inferred from
those historical differences. The two recently accepted SM110 optimizations
retain their original qualification domain. This matrix is release/integration
validation, not a new Thor-U performance optimization.

The supplementary FP8 fixture passes all8cases after correcting ABI metadata
and migrating only compatible layout0/1 recipe keys9→10, without changing
choices or accuracy thresholds. Prepared-head/Graph/lifetime and canonical
contracts pass; head memcheck reports0errors. Model ELFs/native archive are
hash-identical before/after. GPU/CPU clock policy and initial7380HugeTLBpages
restored, no own remaining CUDA process or staging files. Raw run463MiB before
content deduplication, retained through2027-01-09.

Maintained result: [AIOS6 Thor-U matrix and conditional roofline](AIOS_APXINF6_THORU_20261210.md).
Theoretical numbers cover declared necessary work/ideal once-read traffic;
omitted GDN-prefill core/SFU/padding/temporary traffic prevent interpreting
them as a complete achievable end-to-end ceiling. D19 remains paused.

## 2026-12-11 — Thor-U controlled A/B, source correction and scratch diagnosis

The supplied5.0 column was traced to actual receipts:10/11values match
Thor-2 f5163fd5 zero-warm/single-measurement results;32K97.00retains an older
Thor-2 warm pooled result. Thor-2SM110/20SM/CUDA13.2 differs from
Thor-USM101/14SM/CUDA12.8. All11inputdigests match, but cross-board outputs and
MTP work differ. The apparent35–43%Prefill regression is a mixed-domain comparison.

Exact historical compute source f5163fd5 was measured on Thor-U against frozen
6.0a9a96786, same checkpoint/inputs,1530MHz,NVFP4MoE/staticFP8majorprojections/
dynamicFP8KV/FP8draftKV/fixedMTP3/Graph/fullGDN.11pairs,2warm10each,
264rows/220scored.8freshB arms reused within this task with unchanged identity;
3remainingB arms measured anew. Paired outputs and fullMTPstats match.
Prefill point changes−0.574%to+0.231%;DecodeTPS+0.226%to+0.803%,generateE2E
latency−0.250%to−0.593%. Small point estimates are not promoted as new release gains.

Cold8K source chronology was corrected:reusedB preceded actualf516A; the second
B→A group was not a reverse-order proof. FreshA→B1190.153162→1198.808782ms
confirms+0.727269%latency; independentB→A1186.597088→1199.632694ms gives+1.09857%.
All48additional native rows have the same output. No ABBA claim is made.

### Confirmed diagnostic mechanism:prefill provider scratch rebinding

Frozen3f88c6d6 introduced sharedProviderWorkspace for largeprefill. NativeGEMM
prepare allocates private scratch;Rustprovider_scratch then rebinds it;
framework/Scratch::bind calls blockingcudaFree during the asynchronous traversal.
M8192N32K2048BF16 usescuBLAS+4MiBworkspace, whereas M4096/M16384N32 useLt.
Each30GDNlayers has separatea/b GEMMs:60calls perprefill,720prepare logs over12
iterations.30is the number of releases exceeding1ms,not the totalfree/GEMMcount.

Paired2warm1NSYS:1428kernels and51name/grid/block/count signatures identical.
A/B kernelsum1099.338592→1092.393280ms,allGPUuncovered101.510944→112.237600ms.
B has30longcudaFree waits totaling821.156789ms while stream-sync wait shifts
1026.812865→216.000937ms. The821ms overlapsGPU execution/replacesother waits;
it is not an821ms E2E regression. Extra submission gaps are the relevant cost.

A registered20min causal diagnostic changed only one private recipe:
M8192N32K2048,1/1/1/0cuBLAS→2/1/1/1Lt,workspace0. No source/native/modelELF or
precision change.2warm10private then2warm10stock,24validrows,allinput/output
hashes stable,bank hashes unchanged,no fallback/autotune. NativegenerateE2E
1197.984319→1181.636954ms,−1.364573%. This exceeds the initial1.2%estimate,
which counted only uncoveredGPUtime and omitted allocation/preparation costs.

StockNSYS reused; one fresh private2warm1trace verifies longfrees30→0,
malloc/free115→54,uncoveredGPU112.237600→96.034400ms,kernelcount1428unchanged.
Only the60-callN32vendor kernel changes,its8.566272→8.683296ms is slightly slower;
allotherkernelname/grid/block/counts match. E2E improvement comes from resource
preparation/release/submission,not a fasterN32mathkernel. This is a one-recipe
counterfactual,not a directshared-pool-toggle build. Native12private rows were
reused after correcting a log-count parser; no GPU rerun for that correction.

Classification:positive diagnostic / pending acceptance candidate. Original6.0
recipe bank remains unchanged. No product fix or accepted-performance commit:
only one synthetic-input,one-output-token scenario plus priorconstant-input
operator checks; fullnumerical/modelquality/supported-domain acceptance is not
claimed. Futurefix should bind external scratch before providerallocation or
otherwise avoid allocate-then-free during traversal. No newNCU hardware
throughput claim is inferred from this host-side synchronization diagnosis.

### Decode workload and independent recipe checks

110sharedphysicalGEMMcontracts have identical choices;41common small-M contracts
are identical across5Decode lengths. NativeFP8 only,no formalbankmutation,
fallback oronlineautotune. A archived adapter permitsrange reuse(REQUIRE0),
Bstrict1; actual validchoices audited. DynamicFP8attention uses fixedsplit
heuristics. CurrentpairedR330/343/283/317/260; oldThor2R362/328/328/306/375.
The32K375→260round reduction explains apparent36%gain despite slowerThor-Urounds.
Firstcross-board numerical divergence and officialmodelquality remain unaccepted.

11actualGEMMsizes×8Lt heuristicranks,hot/64MiBevictionproxy,10samples each:
4M4FP8families retain besttestedhotGraph choices; coldGraph localdifferences
~0.34–2.45%. OtherBF16 localmaximum7.72% onM2047N512K2048cold-eager.
These CUDA-event operator intervals are not E2E gains or globaloptimality proof.
5realcheckpointhead domains retune5/5samechoices; independent finite/Graphbit
identity/inputreadonly checks pass. No productionrecipe changes from these probes.
The same5head retune and4hotFP8Graph rank-search hypotheses are closed for this
frozenhardware/library/contract domain; do not repeat without new evidence.

All8acquiredleases restored clocks and initial7380HugeTLBpages; the separate
selftestqueue timeout acquired nolease/changed nopolicy. Nsight's daemonized
collector is identified byexactsession+SDKexe+UID+creationtime; unrelatedowners
remain fatal. Incomplete initialcaptures are excluded. Rawtraces/SQLite/logs,
privatecandidate and pinnedELFs retainedto2027-01-10. Rootprocesscwd/exe/maps/fds
checked beforededup; finalSaved0,~366MiBkept,datafree~20.40GB/root~8.48GB.
The earlierb08control was supersededafter7completepairs; no unfinishedAleg is
mixedinto mainresults. D19 remains paused. Documentation/diagnosis evidence only.
Full report:[controlled A/B](AIOS6_CONTROLLED_AB_THORU_20261211.md).

## 2026-12-11 — Fully fresh Thor-U 5.0/6.0 counterordered benchmark

At the user's request, remeasured all 11 cases with no timing reuse:
44 new native processes, alternating ABBA/BAAB by case, each 2 warmups and
10 scored iterations (528 native rows, 440 scored; 20/version/case).
A=f5163fd5, B=official frozen 6.0 a9a96786, original stock recipe banks,
same Thor-U, inputs, 1530MHz, NVFP4 MoE/static FP8 projections/dynamic FP8 KV,
fixed MTP depth3 and Graph/full GDN. Private scratch-bypass recipe excluded.

Prefill point estimates: -0.705% to +0.282%; cold8K regresses 0.705%, other
five cases remain within -0.269% to +0.282%. Decode TPS improves
0.452%–0.683%; generate-entry-to-return latency including input prefill drops
0.284%–0.503%. All opposite-order contrasts agree in direction, with only
two independent process blocks/version; no narrow within-process bootstrap CI
or universal gain claim. Output digests and full MTP work match all four
processes/case. No profiler, online autotune, fallback or recipe mutation.
The archived A range-recipe policy bit differs from B strict mode as documented.

Independently reread/hash-checked all native stdout/stderr and callback equations,
44 distinct fresh PIDs/start times, all scored samples, process medians and
opposite-order contrasts. Physical clock sampling covers 44/44 processes.
Queued ~40.6min preserving the foreign capture; matrix ~103.0min. Restored clocks
and initial 7380 HugeTLB pages, no own process/lock leak. Root process cwd/exe/
maps/fds protection precedes dedup, final Saved0; fresh raw48MiB, feature371MiB,
datafree20.38GB/root8.13GB. Retain raw to2027-01-10.

Classification: benchmark/documentation only; no new optimization or production
recipe change. D19 stays paused; no 48K whole-model run.
Full table, end-to-end metrics, process blocks and compact evidence:
[fresh counterordered benchmark](AIOS6_FRESH_ABBA_THORU_20261211.md).
