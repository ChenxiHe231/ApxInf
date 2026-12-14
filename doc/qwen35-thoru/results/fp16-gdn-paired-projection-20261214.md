# Thor-U FP16 paired GDN projections — 2026-12-14

The four-row serial FP16 GDN path now quantizes its common input once and
runs QKV/z projections in one grid. Against `8c2ec838`, the native
16K existing KV + 4K append + 1024-output request reduces Decode **0.59%**
and paired Prefill+Decode **0.57%**, with identical token IDs and MTP work.

## Native timing

Same Thor-U SM101/14 SM, CUDA/driver 12.8, cuBLASLt 120804, GPU 1530 MHz,
CPU minimum clocks pinned to maxima, EMC unpinned, 40 GiB pool. Dense
activation, target/draft KV and convolution state remain FP16; recurrence
remains FP32; checkpoint FP8/NVFP4 weights/scales remain unchanged. Native
prepared Graph, fixed MTP3, 225 frozen recipes, no autotuning/fallback,
2 warmups/5 measurements.

| Median metric | C08 `8c2ec838` | Paired projection | Latency change |
| --- | ---: | ---: | ---: |
| Prefill including first token (ms) | 659.851 | 659.222 | -0.10% |
| Decode, remaining 1023 intervals (ms) | 9859.958 | 9802.134 | -0.59% |
| Paired Prefill+Decode (ms) | 10518.530 | 10458.877 | -0.57% |
| TPOT (ms) | 9.638278 | 9.581754 | -0.59% |
| Decode tokens/s | 103.753 | 104.365 | — |

The fresh accepted C08 native baseline is reused unchanged. All five
candidate paired intervals, 10457.792–10470.646 ms, are below all five baseline
intervals, 10511.645–10537.390 ms. Decode ranges are 9799.655–9810.975 versus
9851.794–9877.322 ms. Prefill ranges overlap; no Prefill speedup is claimed.
These are per-iteration host stage intervals, not pure kernel time or sums of
independent medians. Prefix creation, loading and serving overhead are excluded.

Against the original `74a922dd` fresh formal reference, cumulative request-stage
latency reduction is **13.21%**, TPOT reduction **13.84%**, from absolute
latencies. This accepts the affected Thor-U case, not a full matrix, merge or
model-quality evaluation.

## Selection and arithmetic

Only serial FP16 GDN projections with four rows, hidden width 2048, and
bit-identical positive finite QKV/z input scales select this route. All 30
actual checkpoint pairs have equal F32 scale bytes within each layer; scales
differ between layers. Unequal or invalid scales, other shapes and BF16
retain their routes. Independently enqueued QKV/ZAB stream methods keep their
own quantization buffers and dependencies.

The existing FP16 normalized activation `[4,2048]` is quantized into its
existing E4M3 scratch buffer. The fixed backend pair consumes E4M3 weights
`[8192,2048]` and `[4096,2048]`, writes FP16 `[4,8192]` and `[4,4096]`, and
retains two independent alpha factors. It allocates no workspace, copies no
weights and changes no recipe or KV format. Each warp retains the scalar
FP32 FMA order and warp reduction before FP16 output rounding. The a/b
projections and subsequent GDN computation retain their arithmetic.

The combined 768-CTA grid reuses the accepted four-output register mapping.
Its fixed geometry also permits a smaller compiled register footprint.
Production and both qualified prototypes have identical 936-instruction
bodies, 72 registers and no stack/local allocation. Register limits permit
seven 128-thread CTAs/SM versus five for the 86-register separate kernel;
this is a resource limit, not a standalone throughput guarantee.

## Validation and profiler

The actual safe L3 pair matches separate projections bit-for-bit, including
independent positive/negative alphas, CPU scalar-FMA/warp-tree samples,
changed-input Graph replays, finite outputs, guarded bindings and read-only
sources. Misalignment, writable overlap, wrong shape/dtype and nonfinite
alpha reject without writes. The existing 2/3/4-row projection scalar-order
suite also passes across its original dimensions and fallback boundaries.
A model predicate test verifies exact scale comparison and rejection cases.
The FP16 raw-bank protocol passes all three MTP depths, nine target and nine
draft commit cases, snapshots, rollback and Graph checks. All seven formal
1024-token arrays and every speculation field match; both recipe banks
remain unchanged. No numerical threshold is relaxed.

Three short screenings retain roughly **8.7–9.4%** hot and **5.4–5.6%** evicted
Graph-sequence latency reductions. The baseline already uses the accepted
R4/128 projection, a prepared Graph and the original two quantizations;
it is not the slower pre-C03 kernel. Isolating compile-time K or removing
column-tail checks alone did not retain the combined benefit.

DRIVE NCU 2025.1.1 app-range compares the complete 16-step sequences:

| Representative range metric | Separate | Paired |
| --- | ---: | ---: |
| Executed instructions | 132974592 | 126993408 |
| SM throughput (% sustained peak) | 62.67 | 66.80 |
| Active-warp occupancy (%) | 37.74 | 53.51 |
| Eligible warps / active cycle | 2.77 | 4.03 |
| Issue active (%) | 84.45 | 85.96 |
| Compute-memory throughput (%) | 34.70 | 38.69 |
| MCC GPU-read throughput (%) | 17.05 | 19.03 |
| MCC GPU-write throughput (%) | 0.02 | 0.26 |

Fewer instructions and more eligible warps support the improved scheduling
and register-density explanation. These are profiled range ratios, not FLOPS
efficiency or native model timing; MCC fractions are not added. These repeated Graph ranges allow cache reuse; low MCC therefore does not
establish that the projection is inexpensive or measure cold-DRAM efficiency.

Native Graph-level NSYS reuses frozen C08 as A and captures C10 as B. Eager
CUDA kernel launches remain 80840; Graph launches remain 13612 API / 13607 GPU
records. The unchanged eager R4 class remains 13280 calls / about 462 ms.
The optimization therefore affects the captured GDN portion. Total profiled
Graph GPU intervals decrease 5350.932 → 5239.529 ms; this supports GPU-side
benefit but is not substituted for the formal 57.82 ms Decode improvement.
Internal Graph nodes are not expanded or replayed.

## Reproduction and evidence

Use the [FP16 path flags](../README.md#experimental-fp16-storage), prefix=16384,
input=4096, max-new=1024, capacity=21507, fixed MTP3, native Graph and strict
frozen recipes, zero autotuning, warmups=2/repeats=5. The
[structured receipt](fp16-gdn-paired-projection-20261214.json) records the exact
source patch, ELF, driver and recipe identities plus all formal measurements.
The benchmark's static revision field denotes its original base; sidecar
code/ELF identities identify the implementation.

Raw evidence is under `devlocal/fp16-thoru-opt/evidence/`, including
`c10-control-screen-1796262712`, `c10-ncu-1796262983`, `c10-build-1796263162`,
`c10-formal-1796263300`, `c10-assembly-1796263252`, and `c10-nsys-1796263568`.
Scripts and cumulative exploration logs sit beside it. Raw retention is through
2027-01-13. Leases serialize jobs and restore clocks, the original 7380-page
pool and unchanged locks. Superseded C03/C04 ELF files are checksum-verified
in the client archive before reclaiming their board copies; original and
current baselines, recipes, models and raw evidence remain protected.
