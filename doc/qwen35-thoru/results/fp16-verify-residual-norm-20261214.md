# Thor-U FP16 verifier residual + RMSNorm — 2026-12-14

Prepared FP16 verification now combines the mixer residual writeback and
post-attention zero-centered RMSNorm. Against `430709dd`, the native
16K existing KV + 4K append + 1024-output request reduces Decode **1.03%**
and paired Prefill+Decode **0.96%**. All output token IDs and MTP work match.

## Native timing

Same Thor-U SM101/14 SM, CUDA/driver 12.8, cuBLASLt 120804, GPU 1530 MHz,
CPU minimum clocks pinned to maxima, EMC unpinned, 40 GiB pool. Activation,
target/draft KV and convolution state remain FP16; recurrent state remains
FP32; checkpoint FP8/NVFP4 weights/scales remain unchanged. Native prepared
Graph, fixed MTP3, 225 frozen recipes, no autotuning/fallback, 2 warmups/5 measures.

| Median metric | C05 `430709dd` | Fused verifier | Latency change |
| --- | ---: | ---: | ---: |
| Prefill including first token (ms) | 657.323 | 659.851 | +0.38% |
| Decode, remaining 1023 intervals (ms) | 9962.801 | 9859.958 | -1.03% |
| Paired Prefill+Decode (ms) | 10620.089 | 10518.530 | -0.96% |
| TPOT (ms) | 9.738809 | 9.638278 | -1.03% |
| Decode tokens/s | 102.682 | 103.753 | — |

The fresh C05 baseline is reused with unchanged configuration and recipe
identity. All five candidate paired intervals, 10511.645–10537.390 ms, lie
below all five C05 intervals, 10602.942–10628.646 ms. Decode ranges are
9851.794–9877.322 versus 9945.619–9969.026 ms. Prefill ranges overlap;
this change claims no Prefill speedup. Paired sums are per-iteration host
stage intervals, not sums of independent medians or pure kernel time.
Loading, existing-prefix construction and serving/network overhead are excluded.

Against the original `74a922dd` fresh formal reference, paired request-stage
latency is **12.71%** lower and TPOT **13.33%** lower, from absolute latencies.
This is affected-case acceptance, not full-matrix, merge or task-quality acceptance.

## Implementation and correctness

The model selects fusion only for prepared FP16 verification with 1–4 rows
and width 2048. GDN retains its mixer output in persistent scratch until the
MoE tail. Full attention retains its persistent mixer output outside that
tail's Graph, which now captures the residual add together with RMSNorm.
Preparation and replay use the same dataflow in both committed/shadow banks.
Other shapes, precisions, scalar Decode and large Prefill retain their routes.

The safe L3 `add_rms_norm_prefill` operation gains small FP16 rows; the old
4096-row C ABI remains unchanged. A private row-count ABI launches the existing
128-thread residual/norm kernel. No device arithmetic, workspace or recipe
selection is added. Residual addition rounds to FP16 before normalization;
the virtual 1024-thread FP32 tree and staged FP16 normalized/gain/output
rounding remain unchanged. Production and NCU prototype have identical
408-instruction bodies.

Actual L3 GPU tests compare residual and normalized bits against the fastest
unfused path for rows 1/2/3/4/4096 and epsilons 1e-6/1e-3, including zero rows
from cancellation, three Graph replays, read-only sources, guarded offset
bindings, misalignment, overlap and invalid inputs. CPU scalar-tree samples
retain the predeclared two-half-ULP exp/rsqrt bound; no threshold is widened.
The full FP16 state protocol passes depths 1/2/3, nine target and nine draft
commit cases, snapshots, rollback, physical-bank and Graph checks. Its 168
frozen recipes remain unchanged. Seven formal generations match all 1024
IDs and every speculation field: 332 rounds, 996 proposals, 1328 verified
rows and 692 committed accepted tokens. Formal recipes remain unchanged.

## Paired profiler evidence

The standalone baseline is C05's vector add plus virtual RMSNorm, both in a
prepared Graph. Two warmups/three samples give:

| M4 × 2048 Graph interval per step (µs) | Unfused | Fused |
| --- | ---: | ---: |
| Hot, 64 steps per Graph | 2.660 | 1.768 |
| Evicted, one step per Graph | 6.645 | 5.961 |

DRIVE NCU 2025.1.1 app-range captures the same 64-step sequences. Executed
instructions fall 382208 → 352256 (7.84%); SM throughput is 0.52 → 0.60%,
memory throughput 0.65 → 0.75%, and MCC read/write about 0.03/0.08 →
0.03/0.07%. These are whole-device, tiny-range ratios with profiler overhead,
not FLOPS efficiency or proof of bandwidth saturation. Profiled range duration
1015.648 → 721.120 µs is not the native timing above. Low utilization does
not contradict a gain from fewer launches and memory round trips.

Paired native model NSYS uses continuous Graph-level Decode capture, with no
eager verifier replacement. Both runs retain the same output/MTP work.
`cudaLaunchKernel` calls fall 84160 → 80840; independently visible FP16
`add_kernel` calls fall 5636 → 2316, both exactly 3320 fewer. Graph launch
counts remain 13612 CUDA API / 13607 GPU trace records. Internal Graph nodes
are not expanded. This confirms the attention residual moves into the fused
tail; the source also removes one internal node per GDN verify layer.
It supports reduced orchestration and memory traffic, but does not attribute
the entire 102.84 ms native Decode gain to a sum of profiled API/kernel times.

## Reproduction and evidence

Use the same flags as [the FP16 path guide](../README.md#experimental-fp16-storage),
with prefix=16384, input=4096, max-new=1024, capacity=21507, fixed MTP3,
Graph enabled, strict frozen recipes, zero autotuning, warmups=2/repeats=5.
The [structured receipt](fp16-verify-residual-norm-20261214.json) records the
exact patch, ELF, driver, recipe identities, all measurements and profiler
counts. The benchmark's static revision field denotes its original base;
sidecar code/ELF identities identify this implementation.

Raw evidence is under `devlocal/fp16-thoru-opt/evidence/`: `c08-screen-1796260979`,
`c08-ncu-1796261105`, `c08-build-1796261334`, `c08-formal-1796261463`,
`c08-assembly-1796261592`, and `c08-nsys-1796261771`. Scripts and exploration
logs sit beside it. Raw retention is through 2027-01-13. GPU jobs serialize
under the board lease; clocks, the original 7380-page pool and locks are
restored. No weights or foreign jobs are moved.
