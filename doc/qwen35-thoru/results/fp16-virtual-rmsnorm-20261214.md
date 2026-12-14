# Thor-U FP16 virtual-tree RMSNorm — 2026-12-14

FP16 zero-centered RMSNorm now reuses the existing fused residual kernel's
vector/virtual reduction for selected 2048-column shapes. The formal 16K
existing KV + 4K append + 1024-output request reduces Prefill **3.11%**, Decode
**0.23%**, and paired Prefill+Decode **0.38%** relative to `c0f9ca97`, preserving
all token IDs, MTP work and precision boundaries.

## Native result

Same Thor-U SM101/14 SM, CUDA/driver 12.8, cuBLASLt 120804, GPU 1530 MHz, CPU
minimum clocks pinned to maxima, EMC unpinned, 40 GiB pool. Dense activation,
target/draft KV and convolution state remain FP16; recurrence remains FP32;
checkpoint FP8/NVFP4 payloads/scales are unchanged. Native prepared Graph,
fixed MTP3, 225 frozen recipes, no autotuning or fallback, 2 warmups / 5 measures.

| Median metric | C04 `c0f9ca97` | Virtual RMSNorm | Latency change |
| --- | ---: | ---: | ---: |
| Prefill including first token (ms) | 678.403 | 657.323 | -3.11% |
| Decode, remaining 1023 intervals (ms) | 9985.615 | 9962.801 | -0.23% |
| Paired Prefill+Decode (ms) | 10660.845 | 10620.089 | -0.38% |
| TPOT (ms) | 9.761109 | 9.738809 | -0.23% |
| Decode tokens/s | 102.447 | 102.682 | — |

The fresh accepted C04 baseline is reused; configuration, timing and recipe
identity remain unchanged. All five new request-stage intervals
10602.942–10628.646 ms lie below all five baseline intervals
10655.189–10677.029 ms. Prefill ranges are 656.112–662.463 versus
675.039–679.547 ms; Decode ranges 9945.619–9969.026 versus
9979.195–9998.626 ms. This is a modest but separated affected-case gain, not
full-matrix or merge acceptance. Loading, existing-prefix construction and
serving/network overhead are excluded; paired sums use per-iteration host
stage intervals, not pure kernel time or sums of independent medians.

Against the original `74a922dd` formal reference, request-stage latency is
11.87% lower and TPOT 12.43% lower, computed from absolute latencies.

## Arithmetic and scope

The original plain kernel used one 1024-thread CTA per 2048-column row. Each
logical thread sums two FP16 squares in FP32, then 32 warp partials feed the
final warp reduction. The new kernel carries those same 1024 logical threads
in 128 physical threads, with aligned 16-byte input/weight/output transfers.
It preserves each two-square FMA, both levels of reduction and every FP16
rounding boundary. The row scale is computed once and shared. The existing
residual update implementation is unchanged.

Only FP16 width=2048, rows=1/4/4096, epsilon=1e-6, and 16-byte-aligned bindings
select this path. Other row counts, widths, epsilons, alignments and BF16 keep
the original route. No workspace, preparation, cache or Graph ownership is added.
The model API and checkpoint interpretation `(1 + weight)` remain unchanged.

The original native diagnostic records 41 large calls / 24.629 ms and many
small calls. These are kernel-time sums, not causal critical-path fractions.
The large standalone screening case improves 5.12x after eviction
(690.340 → 134.704 µs); tiny shapes improve more modestly. Native model timing,
not the standalone ratio, establishes the reported request gain.

## Paired NCU

Installed DRIVE NCU 2025.1.1, M4096/N2048; core and MCC collected separately:

| Representative metric | Original | Vector/virtual tree |
| --- | ---: | ---: |
| Core capture GPU duration (µs) | 685.024 | 102.784 |
| Executed instructions | 18198528 | 4280320 |
| SM throughput (% sustained peak) | 31.20 | 50.48 |
| Active-warp occupancy (%) | 65.48 | 97.28 |
| Eligible warps / active cycle | 0.87 | 1.43 |
| Issue active (%) | 33.33 | 51.78 |
| Registers/thread | 16 | 32 |
| MCC GPU-read throughput (% sustained peak) | 9.02 | 60.67 |
| MCC GPU-write throughput (% sustained peak) | 4.83 | 27.94 |

Fewer instructions and more eligible warps support the vectorization/CTA
packing explanation. Barrier-stall fractions change little (13.28 → 12.81%);
long-scoreboard fraction rises despite much shorter execution. Those fractions
must not be interpreted as elapsed stall time. MCC read/write fractions are
not added, and SM throughput is not FLOPS efficiency. Profiling cache/replay
conditions differ from unprofiled Graph measurements.

Small-case occupancy reads exceed 100% (114–117%) and are explicitly rejected,
not clamped. Their ratio columns are not used as physical utilization evidence.
Unprofiled screening and native model timing qualify the small dispatches.
Production and both prototypes have identical 328-instruction kernel bodies.

## Validation and reproduction

The actual L3 GPU test compares each optimized shape to the original kernel
through an M+1-row call, checking all output bits, finite values, read-only
bindings, three Graph replays and independently misaligned input/weight/output
fallbacks with guards. It also checks the original FP32 logical tree and staged
FP16 output against a CPU reference with a fixed two-ULP rsqrt approximation
bound; GPU-to-GPU equality stays strict. Random finite-F16 prototype checks
also pass with CPU sample maximum zero ULP. No threshold was relaxed.

All seven new complete model generations exactly match the baseline's
1024-token array/digest `13994932f092040a` and every speculation field
(332 rounds, 996 proposals, 1328 verified rows, 692 accepted proposals).
All 225 recipe hashes remain unchanged. Clocks and the original 7380-page pool
restore with no remaining owned GPU process.

The [structured receipt](fp16-virtual-rmsnorm-20261214.json) records source/ELF
identities, all measurements, counter quality and raw evidence locations.
The retained controller runs candidate 2 warmups / 5 measures against frozen C04:

```bash
ssh thor-u 'python3 -u /opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/run-c05-formal.py c05-formal'
```

Per-exploration logs and raw evidence remain in the optimization worktree's
`devlocal/fp16-thoru-opt/`, retained through 2027-01-13.
