# Thor-U FP16 lm_head packed dequantization — 2026-12-14

The four-row FP16 NVFP4 lm_head now keeps decoded weight pairs in half2
through block scaling and the shared-memory store. Against `db769176`, native
Decode latency falls **1.16%** and paired Prefill+Decode
falls **1.11%**, with identical token IDs and MTP work.

## Native result

Fresh baseline and candidate, each 2 warmups/5 measurements, in one lease on
the same recovered Thor-U boot `970811a6-d1c5-47ca-aee2-327a8f950ec2`. SM101/14 SM,
CUDA/driver 12.8, cuBLASLt 120804, GPU 1530 MHz, CPU minimum clocks pinned to
maxima, EMC unpinned, 40 GiB pool. FP16 activations, target/draft KV and
convolution state; FP32 recurrence; unchanged FP8/NVFP4 checkpoint payloads.
Prepared Graph, fixed MTP3, strict recipes, no tuning/fallback.

| Native median | C11 baseline | Packed dequant |
| --- | ---: | ---: |
| Prefill including first token (ms) | 659.327 | 652.692 |
| Decode, remaining 1023 intervals (ms) | 9675.671 | 9563.023 |
| Per-iteration Prefill+Decode (ms) | 10333.851 | 10218.948 |
| TPOT (ms) | 9.458134 | 9.348018 |

All five candidate paired intervals, 10213.406–10220.394 ms, are below the
baseline 10328.663–10352.007 ms range. Decode ranges are 9560.950–9567.702 ms
versus 9674.478–9693.540 ms. Prefill's observed change is reported without
attributing it to this Decode kernel. These are native host stage intervals;
loading, prefix construction and serving overhead are excluded. The paired
median uses per-iteration sums, not a sum of independent medians.

## Scope and arithmetic

A `[4,2048]` FP16 activation and packed E2M1 weights, E4M3 block scales and
one FP32 global scale produce `[4,248320]` FP16 logits. Previously the loader
decoded a half2 pair, widened both lanes to FP32, scaled them, rounded each
to FP16 and issued two half stores. The FP16 branch now uses one half2
multiply/store. Every finite E2M1×E4M3 product is exactly representable in
FP16: at most six significant binary bits, nonzero magnitude 2^-10..2688.
The WMMA tiles, FP32 dot accumulation and final FP32 global-scale operation
retain their order. There is no activation quantization or new workspace.
BF16 and other dispatch paths keep their arithmetic.

## Validation and profiler

All 65024 finite packed-code/scale combinations match the former GPU path
and an independent CPU reference, including signed zero in dequantization.
Full projections at N=8192/248320 pass changed-input Graph, output, finite,
guard and read-only checks. The maintained public-operator test covers the
full vocabulary with independent one-nonzero-K CPU products for both FP16
and BF16, all finite signed E4M3 scales and E2M1 codes, changed-input Graph
replays and guarded output. The recovered artifact's 28 affected NVFP4 GPU
functions have the same instruction/control words as that validated version;
only the FP16 M4 WMMA function differs from the accepted baseline.

The actual 18-case target/draft raw-state protocol passes snapshots, rollback,
commit and bank swaps. All 14 formal iteration token arrays (1024 IDs each)
and every speculation field match: 332 rounds, 996 proposals, 1328 verified
rows, 692 committed accepted tokens. No numerical threshold changed. This
is the frozen synthetic scene, not a task-quality evaluation.

Prepared-Graph operator screening at the real vocabulary shape, 2 warmups/3 measurements,
records 2120.344→1640.784 µs hot and 2127.728→1650.096 µs after eviction
(22.62%/22.45%). SM101a baseline instructions match production; the candidate
instructions/control words match the actual model artifact. Representative
DRIVE NCU 2025.1.1 reads:

| Representative metric | Baseline | Packed dequant |
| --- | ---: | ---: |
| Dynamic instructions | 94392640 | 62126560 |
| Registers/thread | 71 | 56 |
| Active-warp occupancy (%) | 49.62 | 65.67 |
| SM throughput (% sustained peak) | 52.68 | 44.58 |
| Tensor pipe active (% elapsed) | 17.74 | 22.81 |
| MCC GPU-read throughput (% sustained peak) | 50.14 | 64.77 |
| MCC GPU-write throughput (%) | 0.12 | 0.16 |
| L1TEX throughput (%) | 64.76 | 83.49 |

The instruction count falls 34.18%; lower SM throughput accompanies less
instruction work and a faster kernel. It is not FLOP utilization. MCC read
and write percentages are distinct channel ratios and are not added. NCU
instrumented durations do not establish native model gains.

The complete native Decode NSYS confirms 332 lm_head calls, registers 71→56,
static shared memory 28928 bytes unchanged. All 86938 visible eager kernel
instances across 48 launch configurations retain names, full XYZ grid/block, static/dynamic shared
memory and counts. CUDA launch API 74200, Graph API 13612 and memcpy API 31124
counts match C11. Completed GPU Graph events are 13607/13609; the source of
that two-event difference is not established, so no graph-node equivalence
claim is made. Graph-level capture does not expose internal node kernels.
Only counts/resources are compared across boots; the fresh native A/B above
provides the performance result. Raw NSYS/SQLite/NCU files were transferred
and SHA256 verified.

## Recipe and recovery identity

The changed native header naturally updates GEMM's namespace to
`gemm-kb1-75baa00a288980c143dc1d2443bd30dd`. The original 225-file directory
contains 91 current GEMM recipes, 94 obsolete GEMM recipes and 40 attention
files across historical/current attention namespaces. Candidate preparation
uses only the 91 GEMM choices from the effective C11 namespace, validates each
under the actual current backend (public Spec/bindings checks, provider/config
support, independent full-output CPU oracle, Graph and guards), then lets
that backend write its own current key. All selected configurations match
C11; this is fixed-configuration qualification, not exhaustive autotuning or
blind namespace retagging. Attention files are copied byte-for-byte. The
model/protocol banks contain 131/74 files (91/56 qualified GEMMs). Original
225/168-file banks and all new files remain frozen through measurements.

An unexpected board reset interrupted the first whole-model recipe preparation.
The user confirmed no active operation; logs/pstore did not establish a cause.
Cached rebuilding, single strict missing-key diagnosis and isolated GEMM
qualification completed after recovery; the previous interrupted preparation
is excluded. The actual recovered ELF and cache were archived on the client
before model runs. Its driver prints a historical `source_revision`; use the
actual source/artifact identities in the JSON receipt.

## Reproduction and evidence

Run under the shared board lease and the recorded clock/memory policy. The
preserved native profiler driver has SHA256
`46b7ec05221d5fe1a319ce1fcb56928d6f8ba7824005b7302638274219f00d42`.
Use the baseline/candidate binary and bank pairs in the JSON receipt; for the
candidate the exact command is:

```bash
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export LD_LIBRARY_PATH=/opt/data/users/ChenxiHe231/work/qwen36-fp16-16k4k1k-profile/run-20261211/lib:/usr/local/cuda/lib64
export APXINF_QWEN35_CUDA_GRAPHS=1 APXINF_QWEN35_VERIFY_GRAPHS=0
export APXINF_QWEN35_MTP_FIXED_DEPTH=3 APXINF_REQUIRE_RECIPES=1 APXINF_NVTX=0
export APXINF_FP16_FUSED_PREPARE=0
export APXINF_FP16_FUSED_RECIPES=/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/recipes-c17-fixed-model
/opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/ram-build/bin/qwen36_fp16_profile_c17_recovered \
  /opt/data/models/Qwen3.6-35B-A3B-NVFP4 \
  --qwen35-activation-storage fp16 --qwen35-kv-cache fp16 \
  --qwen35-draft-kv-cache fp16 --qwen35-moe-activation nvfp4 \
  --tuning-dir "$APXINF_FP16_FUSED_RECIPES" \
  --prefix-tokens 16384 --input-tokens 4096 --max-new 1024 \
  --kv-capacity 21507 --mode mtp --warmups 2 --repeats 5 \
  --profile-phase none --tokens-output /absolute/task-owned/tokens.json
```

The maintained operator regression is
`cargo test --release -p apxinf-cuda-new --test fp16_fused_attention fp16_lm_head_packed_dequant_reference_and_graph -- --ignored --nocapture --test-threads=1`
under a build/test lease. Prepare recipes separately for any genuinely new
build identity. Do not copy namespaced files to a different backend.

[Structured receipts, iterations, hashes and raw-report identities](fp16-lm-head-packed-dequant-20261214.json)
include `c17-formal-1796282819`, `c17-qualify-banks-1796282573`,
`c17-final-precision-1796279518`, `c17-recovered-audit-1796281787`,
`c17-ncu-1796278661` and `c17-nsys-1796283138` in the task evidence directory.
Acceptance covers this affected model case; full matrix/merge validation and
model quality remain separate.
