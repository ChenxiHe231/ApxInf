# Thor-U FP16 verifier Q/K/V projection grid — 2026-12-14

The persistent four-row FP16 text verifier now executes its Q/K/V projections
in one grid. Against `af0208c2`, native 16K existing KV + 4K append + 1024-output
Decode improves **0.61%**, paired Prefill+Decode **0.57%**, with identical token
IDs and MTP work.

## Native result

Same Thor-U SM101/14 SM, CUDA/driver 12.8, cuBLASLt 120804, GPU 1530 MHz,
CPU minimum clocks pinned to maxima, EMC unpinned, 40 GiB pool. Dense
activation, target/draft KV and convolution state remain FP16; recurrence
remains FP32; FP8/NVFP4 checkpoint weights/scales remain unchanged. Native
prepared Graph, fixed MTP3, 225 frozen recipes, zero autotuning/fallback,
2 warmups/5 measurements.

| Median metric | C10 `af0208c2` | Triple Q/K/V | Latency change |
| --- | ---: | ---: | ---: |
| Prefill including first token (ms) | 659.222 | 659.124 | -0.01% |
| Decode, remaining 1023 intervals (ms) | 9802.134 | 9742.536 | -0.61% |
| Paired Prefill+Decode (ms) | 10458.877 | 10399.023 | -0.57% |
| TPOT (ms) | 9.581754 | 9.523496 | -0.61% |
| Decode tokens/s | 104.365 | 105.003 | — |

The fresh accepted C10 baseline is reused. All five new paired intervals,
10397.115–10422.950 ms, lie below all five baseline intervals,
10457.792–10470.646 ms. Decode ranges are 9738.835–9762.369 versus
9799.655–9810.975 ms. Prefill ranges overlap; no Prefill speedup is claimed.
These are native host stage intervals, with paired sums computed per
iteration. Loading, existing-prefix construction and serving overhead are
excluded. This is not pure kernel time or a sum of independent medians.

Against the original `74a922dd` fresh formal reference, cumulative paired
latency reduction is **13.71%**, TPOT reduction **14.36%**, from absolute
latencies. Acceptance covers this Thor-U case, not a full matrix, merge or
model-quality evaluation.

## Dataflow and scope

The preceding route already quantized the input once. This change preserves
that same E4M3 `[4,2048]` tensor and three independent alpha factors; it removes
two projection launches rather than another quantization. E4M3 weights
`[8192,2048]`, `[512,2048]`, `[512,2048]` produce FP16 `[4,8192]`, `[4,512]`,
`[4,512]`. Every result retains the scalar FP32 FMA sequence, warp reduction
and final FP16 rounding. Query/gate splitting, Q/K normalization, rotary
embedding, KV layout, attention and output projection retain their math.

The model selects this fusion only for FP16 four-row persistent text bindings.
BF16, scalar/other row counts, temporary prefix bindings and image-prefill
keep their route. Existing scratch tensors retain all bindings; no weights
are packed or copied, no workspace is added, and no recipe changes. A safe
fixed L3 triple projection validates shapes/dtypes, alignment, independent
finite alphas and all writable overlaps before enqueue.

Production and prototype have identical 960-instruction bodies and 72
registers, without stack/local allocation. The preceding GDN pair's entire
936-instruction body is also unchanged. New API output/alpha ordering is
covered explicitly by independent positive/negative factors and dissimilar
Q/K/V weights.

## Validation and profiler

The actual L3 triple matches three separate projections bit-for-bit, with
CPU scalar-FMA/warp-tree samples, changed-input Graph replays, finite outputs,
guarded bindings and read-only sources. Wrong shape/dtype, misalignment,
writable overlap and nonfinite alphas reject without writes. The existing
paired and scalar-order projection suites also pass (three GPU tests total).
A CPU model-selection test covers unsupported profiles. The real FP16
raw-bank protocol passes all three MTP depths, nine target and nine draft
commit cases, snapshots, rollback and bank-role swaps. Seven formal
1024-token arrays and every speculation field match; both recipe banks
remain unchanged. No numerical threshold is widened.

Standalone prepared-Graph screening improves 93.270 → 84.456 µs hot (9.45%)
and 120.584 → 112.632 µs after eviction (6.59%). The baseline already uses
the accepted R4/128 projections and one shared quantization.

DRIVE NCU 2025.1.1 app-range compares complete 16-step sequences:

| Representative range metric | Separate Q/K/V | Triple grid |
| --- | ---: | ---: |
| Executed instructions | 99714048 | 96175104 |
| SM throughput (% sustained peak) | 55.64 | 63.61 |
| Active-warp occupancy (%) | 35.61 | 53.17 |
| Eligible warps / active cycle | 2.68 | 4.00 |
| Issue active (%) | 82.69 | 86.00 |
| Compute-memory throughput (%) | 30.80 | 36.51 |
| MCC GPU-read throughput (%) | 3.31 | 3.69 |
| MCC GPU-write throughput (%) | 0.02 | 0.02 |

Fewer instructions and more eligible warps support the register-density/grid
scheduling explanation. The repeated range permits cache reuse; low MCC is
not evidence that cold-memory bandwidth is unimportant. These are profiled
range ratios, not FLOPS efficiency or native model latency; MCC ratios are
not added.

The additional native model-level NSYS B capture is **pending**. Its last
readable state was waiting for another task's canonical/legacy board lease;
new SSH connections subsequently timed out during banner exchange. No new
model launch counts or profiled-duration changes are asserted. Acceptance
above uses the completed native formal run, numerical/state checks, paired
NCU and production/prototype proof. The frozen C10 model trace remains a
baseline; a verified new trace will be recorded separately.

The first NCU attempt was stopped by an ownership-monitor snapshot race:
a newly spawned replay child was absent from the earlier ancestry snapshot.
The task controller now observes owners before a privileged ancestry/live-PID
snapshot. Deterministic CPU checks preserve detection of live foreign owners,
including root processes, and ignore exited owners. Both complete NCU ranges
then pass. This is an infrastructure correction, not a model gain; partial
captures are excluded. Clocks, memory thresholds and unified locks remain.

## Reproduction and evidence

Use the [FP16 path flags](../README.md#experimental-fp16-storage), prefix=16384,
input=4096, max-new=1024, capacity=21507, fixed MTP3, native Graph and strict
frozen recipes, warmups=2/repeats=5. The [structured receipt](fp16-verifier-qkv-grid-20261214.json) records source,
ELF, driver/recipe identities and every formal measurement. The benchmark's
static revision field denotes its original base; sidecar code/ELF identities
identify this implementation.

Raw evidence is under `devlocal/fp16-thoru-opt/evidence/`: `c11-screen-1796263746`,
`c11-ncu-1796264311`, `c11-build-1796264392`, `c11-formal-1796264945`,
`c11-assembly-1796264818` with the additional model-level NSYS capture pending. Scripts and cumulative
exploration logs sit beside it. Raw retention is through 2027-01-13. The
original 7380-page pool, clocks and unchanged lock inodes were restored
after completed jobs; the queued capture state is not asserted as idle. Superseded C05/C08 ELFs were checksum-verified in the client archive
before reclaiming their board copies; original/latest binaries and all
models, recipes, raw evidence and active caches remain protected.
