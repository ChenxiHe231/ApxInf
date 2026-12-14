# Thor-U FP16 projection register reuse — 2026-12-14

Four output channels now share each decoded FP8 activation pair in registers.
The qualified 16K existing KV + 4K append + 1024-output request reduces measured
prefill-plus-decode latency **8.93%** and TPOT **9.47%**, with exact output tokens
and unchanged MTP work. Dense activation, KV and convolution storage remain
FP16; recurrence remains FP32; checkpoint FP8/NVFP4 weights/scales are unchanged.

## Native model result

Thor-U SM101 / 14 SM, CUDA/driver 12.8, cuBLASLt 120804; GPU 1530 MHz, CPU
minimum clocks pinned to configured maxima, EMC unpinned. Each variant uses
2 warmups and 5 measurements in an independent process, native prepared Graph
execution, 225 frozen recipes, no autotuning or fallback, and the same 40 GiB
HugeTLB pool. The shared board lease covers clocks, memory and process cleanup.

| Median metric | Baseline | Register reuse | Latency change |
| --- | ---: | ---: | ---: |
| Prefill including first token (ms) | 675.827 | 677.534 | +0.25% |
| Decode, remaining 1023 intervals (ms) | 11376.637 | 10299.498 | -9.47% |
| Prefill + decode, paired per iteration (ms) | 12050.701 | 10974.154 | -8.93% |
| TPOT (ms) | 11.120857 | 10.067935 | -9.47% |
| Decode tokens/s | 89.921 | 99.325 | — |

The combined metric excludes construction of the already-existing 16K prefix,
weight loading and serving/network overhead; it is the sum of two model-stage
host intervals, not pure kernel time. Decode measured ranges are
11367.927–11380.843 ms versus 10291.171–10305.001 ms. The improvement is in
Decode; this experiment establishes no Prefill speedup. It is one affected
configuration, not acceptance of a full model/hardware matrix or merge matrix.

All 15 complete generations (one candidate gate and seven iterations per
variant) match the same 1024-token canonical array/digest `13994932f092040a`.
Every generation retains 332 MTP rounds, 996 proposals, 1328 verified rows and
692 accepted proposal tokens. The scalar-order projection test also passes
CPU-reference, Graph replay, read-only and dispatch-tail checks. Random finite
E4M3 probes check full output bits, guards and input padding. No tolerance was
relaxed. Clocks and the original 7380-page pool are restored after the formal
lease, with no remaining owned GPU processes.

## Changed implementation and bottleneck

Only FP16 `scaled_gemv`, M=4 / K=2048 / 512≤N≤8192 selects the new kernel:
128 threads, four output channels per warp. Other dimensions retain the old
path. A/W remain E4M3, per-output products/accumulation/reduction remain FP32
in the original scalar order, and output rounds to FP16 at the same boundary.
No shared workspace, allocation, preparation or Graph-lifetime change is added.

The accepted native diagnostic report allocates 30.308% of Decode to the
original multirow FP8 projection. Its representative SM throughput is 81.98%
versus MCC GPU-read throughput 43.03%. These are per-instance counters and
an overlap-apportioned diagnostic share, not a measured causal critical-path
fraction or a phase-wide utilization average. The K=2048 geometries contribute
about 74.7% of this class's kernel-time sum; the K=4096 geometry remains unchanged.

Paired NCU, M4/N8192/K2048, installed DRIVE NCU 2025.1.1:

| Representative metric | Original | Register reuse |
| --- | ---: | ---: |
| GPU duration, core capture (µs) | 143.520 | 84.192 |
| Executed instructions | 10100736 | 5537792 |
| SM throughput (% sustained peak) | 84.25 | 79.71 |
| Active-warp occupancy (%) | 91.61 | 37.68 |
| Registers/thread | 40 | 86 |
| MIO throttle (% active warp) | 0.13 | 0.02 |
| MCC GPU-read throughput (% sustained peak) | 43.24 | 72.38 |

Core metrics use 11 kernel-replay passes; MCC uses a separate one-pass capture
(142.688 versus 85.280 µs). They are not one counter sample. Production and
prototype register-reuse instructions match, including the SM101 versus
SM101a target check. Standalone counters explain the kernel; native Graph
measurements establish the model benefit. A lower SM/occupancy percentage is
compatible with a faster kernel here because repeated activation loads and
conversions were removed while weight bytes and output arithmetic were kept.

The exploration log retains two rejected shared-activation designs. Scalar
shared loads regressed all real sizes; paired shared transactions delivered
only 1.87% hot-cache improvement at the largest size and essentially zero
after eviction, below the frozen 3% advancement gate. NCU showed approximately
23–25% MIO throttle. Neither was advanced to the model or committed as a gain.

## Artifact identity and reproduction

Baseline source: `74a922dded69624cfae41070abfdcca2f6e078a2`.
Baseline ELF SHA256:
`eb3f62f839960d0e1f65c8d3a5baf7dd510680397894529ffbeb82299982e948`.
Qualified candidate ELF SHA256:
`c61b42889a7b2259187aeb8dd973102cd437773bed2cc972f3e1673a43176680`.
The [structured receipt](fp16-projection-register-reuse-20261214.json) records
all measurements, the code-patch hash, configuration and profiler identities.

The clean Git export initially produced a different recipe namespace because
the frozen baseline's Mac export contains AppleDouble sidecars scanned by the
existing fingerprint code. The initial strict gate refused it before generation.
Restoring those exact metadata inputs reproduced the real original namespace;
no build-ID override, recipe edits or retagging was used. All 1086 device-function
instruction/resource multisets match between clean-export C03 and namespace-
restored C03, and the MLP object is byte-identical, allowing its precision check
to be reused. This equivalence is between two C03 builds, not the unoptimized
baseline. Sidecar restoration and board/client mtime correction are recorded
as infrastructure work, not performance improvements.

On the retained Thor-U artifacts, the actual guarded reproduction is:

```bash
ssh thor-u 'python3 -u /opt/data/users/ChenxiHe231/work/fp16-thoru-opt/run-20261214/run-c03-formal.py c03-formal'
```

The controller acquires the unified lease and uses the recorded ELF, checkpoint,
recipe bank and fixed-MTP3 arguments. Source/config logs and raw paired NCU
reports are retained under `devlocal/fp16-thoru-opt/` in the optimization
worktree; raw retention is through 2027-01-13. A fresh clean build must prepare
recipes for its actual source/toolchain namespace in a separate process before
strict timing; exported recipes are not portable merely because shapes match.
